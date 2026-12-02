#!/usr/bin/env python3
"""E7 seven-class CheMeleon full fine-tuning, matching revised KEGG methodology.

Uses native pretrained Chemprop CheMeleon BondMessagePassing, mean aggregation,
seven-logit linear head, balanced multiclass cross entropy, validation-only
checkpoint selection and meaningful-gain early stopping. No Chemprop CLI
val_loss checkpoint selection, and no five-epoch head LR of 2e-5.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from npclass_ft_common import (
    VERSION, LABELS, add_data_args, add_stopping_args, check_args,
    seed_all, load_task, get_split, smoke_indices, balanced_weights, scores,
    per_class_scores, is_better, MeaningfulEarlyStopper,
    run_path, run_config, check_run, save_run, summarize,
)


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    add_data_args(p);add_stopping_args(p)
    p.add_argument('--checkpoint',default=str(Path.home()/'.chemprop/chemeleon_mp.pt'))
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--eval-batch-size',type=int,default=64)
    p.add_argument('--encoder-lr',type=float,default=2e-5)
    p.add_argument('--head-lr',type=float,default=1e-3)
    p.add_argument('--weight-decay',type=float,default=0.)
    p.add_argument('--max-grad-norm',type=float,default=1.)
    p.add_argument('--num-workers',type=int,default=2)
    return p.parse_args()


class OnTheFlyChempropDataset(Dataset):
    """Avoid holding all graphs in memory, same method as E7 NP-likeness."""
    def __init__(self, smiles, y, ix):
        from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
        self.smiles,self.y=smiles,y
        self.ix=np.asarray(ix,dtype=np.int64)
        self.featurizer=SimpleMoleculeMolGraphFeaturizer()

    def __len__(self):
        return len(self.ix)

    def __getitem__(self,k):
        from rdkit import Chem
        from chemprop.data.datasets import Datum
        i=int(self.ix[k])
        mol=Chem.MolFromSmiles(str(self.smiles[i]))
        if mol is None:
            raise ValueError(f'Invalid Chemprop molecule at task row {i}: {self.smiles[i]!r}')
        graph=self.featurizer(mol)
        return Datum(graph,None,None,np.array([float(self.y[i])],dtype=np.float32),1.,None,None)


class CheMeleonMulticlass(nn.Module):
    def __init__(self,checkpoint):
        super().__init__()
        from chemprop import nn as chemnn
        path=Path(checkpoint).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'Missing CheMeleon pretrained checkpoint {path}')
        payload=torch.load(path,map_location='cpu',weights_only=True)
        if not isinstance(payload,dict) or not {'hyper_parameters','state_dict'} <= set(payload):
            raise ValueError('Expected Chemprop CheMeleon BondMessagePassing checkpoint payload')
        self.encoder=chemnn.BondMessagePassing(**payload['hyper_parameters'])
        self.encoder.load_state_dict(payload['state_dict'],strict=True)
        if int(self.encoder.output_dim)!=2048:
            raise ValueError(f'Expected CheMeleon dimension=2048, found {self.encoder.output_dim}')
        self.aggregation=chemnn.MeanAggregation()
        self.head=nn.Linear(2048,7)

    def forward(self,bmg):
        node=self.encoder(bmg)
        pooled=self.aggregation(node,bmg.batch)
        if pooled.ndim!=2 or pooled.shape[1]!=2048:
            raise ValueError(f'Invalid CheMeleon pooled output {tuple(pooled.shape)}')
        return self.head(pooled)


@torch.no_grad()
def eval_once(model, loader, device):
    model.eval()
    ys, probs=[],[]
    count=0;loss_sum=0.
    for bmg,v_d,x_d,target,*_ in loader:
        bmg.to(device)
        yy=target.to(device).long().view(-1)
        logits=model(bmg).float()
        if logits.shape!=(len(yy),7):
            raise ValueError(f'CheMeleon invalid logits {tuple(logits.shape)}')
        loss_sum+=nn.functional.cross_entropy(logits,yy,reduction='sum').item()
        count+=len(yy)
        ys.append(yy.cpu().numpy())
        probs.append(logits.softmax(-1).cpu().numpy())
    y=np.concatenate(ys);p=np.concatenate(probs)
    out=scores(y,p);out['unweighted_ce']=float(loss_sum/count)
    return out,y,p


def train_one(args,task,y,task_hash,mode,seed,ix,column):
    from chemprop.data.collate import collate_batch
    seed_all(seed)
    device=torch.device('cuda')
    out=run_path(args,'chemeleon','full',mode,seed)
    config=run_config(args,task_hash)
    if check_run(out,args,config):
        return
    smiles=task.canonical_smiles.astype(str).to_numpy()
    def loader(part):
        return DataLoader(OnTheFlyChempropDataset(smiles,y,ix[part]),
            batch_size=args.batch_size if part=='train' else args.eval_batch_size,
            shuffle=part=='train',num_workers=args.num_workers,collate_fn=collate_batch,
            persistent_workers=args.num_workers>0,
            generator=torch.Generator().manual_seed(seed) if part=='train' else None)
    dls={part:loader(part) for part in ('train','validation','test')}
    model=CheMeleonMulticlass(args.checkpoint).to(device)
    encoder_params=list(model.encoder.parameters())
    if not encoder_params or not any(p.requires_grad for p in encoder_params):
        raise RuntimeError('Pretrained CheMeleon encoder is unexpectedly frozen')
    optimizer=torch.optim.AdamW([
        {'params':encoder_params,'lr':args.encoder_lr},
        {'params':list(model.head.parameters()),'lr':args.head_lr}],
        weight_decay=args.weight_decay)
    weights=balanced_weights(y[ix['train']])
    criterion=nn.CrossEntropyLoss(weight=torch.tensor(weights,device=device))
    total=sum(p.numel() for p in model.parameters())
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    stopper=MeaningfulEarlyStopper(args.early_stopping_patience,args.min_delta,args.min_epochs)
    best_auc=-np.inf;best_pr=-np.inf;best_epoch=0;best_state=None;history=[]
    started=time.monotonic();torch.cuda.reset_peak_memory_stats(device)
    print('START chemeleon full',mode,seed,'n_train',len(ix['train']),
          'class_weights',weights.tolist(),'trainable',trainable,flush=True)
    for epoch in range(1,args.epochs+1):
        t0=time.monotonic();model.train();running=0.;n=0
        for step,(bmg,v_d,x_d,target,*_) in enumerate(dls['train']):
            bmg.to(device)
            yy=target.to(device).long().view(-1)
            optimizer.zero_grad(set_to_none=True)
            logits=model(bmg).float()
            loss=criterion(logits,yy)
            loss.backward()
            if epoch==1 and step==0:
                grads=[p.grad for p in encoder_params if p.grad is not None]
                if not grads or sum(float(g.detach().abs().sum()) for g in grads)<=0:
                    raise RuntimeError('CheMeleon pretrained encoder gradient test FAILED')
                print('ENCODER-GRADIENT PASS',flush=True)
            nn.utils.clip_grad_norm_(model.parameters(),args.max_grad_norm)
            optimizer.step()
            running+=float(loss.item())*len(yy);n+=len(yy)
        val,_,_=eval_once(model,dls['validation'],device)
        if is_better(val['auroc'],val['auprc'],best_auc,best_pr):
            best_auc=val['auroc'];best_pr=val['auprc'];best_epoch=epoch
            best_state={name:p.detach().cpu().clone() for name,p in model.state_dict().items()}
        stop,meaningful=stopper.step(epoch,val['auroc'])
        history.append({'epoch':epoch,'train_balanced_loss':running/n,
              'validation_unweighted_ce':val['unweighted_ce'],
              'validation_macro_auroc':val['auroc'],
              'validation_macro_auprc':val['auprc'],
              'validation_macro_f1':val['macro_f1'],
              'early_stop_stale_epochs':stopper.stale_epochs,
              'meaningful_auroc_improvement':meaningful,
              'seconds':time.monotonic()-t0})
        print('chemeleon full',mode,seed,'epoch',epoch,
              'val_auc',round(val['auroc'],6),
              'val_auprc',round(val['auprc'],6),
              'stale',stopper.stale_epochs,flush=True)
        if stop:
            print('EARLY STOP chemeleon full',mode,seed,'epoch',epoch,
                  'best_epoch',best_epoch,flush=True)
            break
    assert best_state is not None
    model.load_state_dict(best_state,strict=True)
    val,vy,vp=eval_once(model,dls['validation'],device)
    if abs(val['auroc'] - best_auc) > 1e-6 or abs(val['auprc'] - best_pr) > 1e-6:
        raise RuntimeError('Restored checkpoint does not reproduce selected validation metrics')
    test,ty,tp=eval_once(model,dls['test'],device)
    elapsed=time.monotonic()-started
    meta={'script_version':VERSION,'task':'np_classification_7class',
          'feature':'chemeleon','adaptation_mode':'full',
          'split_mode':mode,'split_seed':seed,'split_column':column,
          'selected_epoch':best_epoch,'epochs_requested':args.epochs,
          'epochs_trained':len(history),'stopped_early':stopper.stopped,
          'early_stopping_patience':args.early_stopping_patience,
          'early_stopping_min_delta':args.min_delta,'early_stopping_min_epochs':args.min_epochs,
          'checkpoint_selection_metric':'validation_macro_auroc_then_macro_auprc',
          'training_loss':'balanced_seven_class_cross_entropy',
          'train_class_counts':np.bincount(y[ix['train']],minlength=7).tolist(),
          'class_weights':weights.tolist(),'label_columns':list(LABELS),
          'n_train':len(ix['train']),'n_validation':len(ix['validation']),'n_test':len(ix['test']),
          'validation_macro_auroc':val['auroc'],'validation_macro_auprc':val['auprc'],
          'test_macro_auroc':test['auroc'],'test_macro_auprc':test['auprc'],
          'test_macro_f1':test['macro_f1'],'test_balanced_accuracy':test['balanced_accuracy'],
          'trainable_parameters':trainable,'total_parameters':total,
          'training_seconds':elapsed,'peak_allocated_gpu_memory_bytes':torch.cuda.max_memory_allocated(device),
          'args':vars(args)}
    save_run(out,config,meta,history,vy,vp,ty,tp,best_state)
    print('TEST',json.dumps({k:meta[k] for k in (
        'feature','split_mode','split_seed','selected_epoch',
        'test_macro_auroc','test_macro_auprc','epochs_trained','training_seconds')}),flush=True)
    del model,optimizer,dls,best_state
    torch.cuda.empty_cache()


def main():
    args=parse_args();check_args(args)
    if args.batch_size<1 or args.eval_batch_size<1 or args.num_workers<0:
        raise ValueError('Invalid batch/worker settings')
    task,y,ids,task_hash=load_task(args)
    combos=[(mode,seed) for mode in (['random','scaffold'] if args.split_mode=='both' else [args.split_mode])
            for seed in args.split_seeds]
    splits={(mode,seed):get_split(task,y,mode,seed) for mode,seed in combos}
    if args.data_check_only:
        print('PASS original NP-classification task and split assignments; no model loaded',flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required')
    if not Path(args.checkpoint).expanduser().is_file():
        raise FileNotFoundError(args.checkpoint)
    for mode,seed in combos:
        ix,column=splits[(mode,seed)]
        ix=smoke_indices(ix,y,args.smoke_limit,seed)
        train_one(args,task,y,task_hash,mode,seed,ix,column)
        summarize(args,'chemeleon')
    print('PASS NP-classification CheMeleon runs complete',flush=True)


if __name__=='__main__':main()
