#!/usr/bin/env python3
"""E7 NP-classification MolCLR-GIN full fine-tuning; matched KEGG stopping.

Native 7-class CE (not multilabel BCE), original GIN encoder, exclusion of
contrastive projection, original seed/split assignments, no test peeking.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset
from torch_geometric.loader import DataLoader
from models.ginet_molclr import GINet
from src.modeling.extract_molclr_embeddings import smiles_to_data
from npclass_ft_common import (
    VERSION, LABELS, add_data_args, add_stopping_args, check_args,
    seed_all, load_task, get_split, smoke_indices, balanced_weights, scores,
    per_class_scores, is_better, MeaningfulEarlyStopper,
    run_path, run_config, check_run, save_run, summarize,
)


class GraphDataset(Dataset):
    def __init__(self, smiles, y, ids):
        self.smiles, self.y = smiles, y
        self.ids = np.asarray(ids, dtype=np.int64)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        i = int(self.ids[index])
        graph = smiles_to_data(str(self.smiles[i]))
        if graph is None:
            raise ValueError(f'MolCLR featurization failed at task row {i}: {self.smiles[i]!r}')
        graph.y = torch.tensor([int(self.y[i])], dtype=torch.long)
        return graph


class MolCLRMulticlass(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.encoder = GINet(num_layer=5, emb_dim=300, feat_dim=512, drop_ratio=0., pool='mean')
        self.encoder.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        for p in self.encoder.out_lin.parameters():
            p.requires_grad_(False)
        self.head = nn.Linear(512, 7)

    def forward(self, graphs):
        emb, _ = self.encoder(graphs)
        if emb.ndim != 2 or emb.shape[1] != 512:
            raise RuntimeError(f'MolCLR embedding shape {tuple(emb.shape)}')
        return self.head(emb)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_data_args(p); add_stopping_args(p)
    p.add_argument('--checkpoint', default='/private/vina/model_repos/MolCLR/ckpt/pretrained_gin/checkpoints/model.pth')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--eval-batch-size', type=int, default=128)
    p.add_argument('--encoder-lr', type=float, default=2e-5)
    p.add_argument('--head-lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=.01)
    p.add_argument('--max-grad-norm', type=float, default=1.)
    p.add_argument('--num-workers', type=int, default=2)
    return p.parse_args()


@torch.no_grad()
def eval_once(model, loader, device):
    model.eval()
    ys, probs = [], []
    loss_sum = 0.; count = 0
    for batch in loader:
        batch = batch.to(device)
        yy = batch.y.long().view(-1)
        logits = model(batch).float()
        if logits.shape != (len(yy),7):
            raise ValueError(f'Invalid MolCLR logits shape {tuple(logits.shape)}')
        loss_sum += nn.functional.cross_entropy(logits, yy, reduction='sum').item()
        count += len(yy)
        ys.append(yy.cpu().numpy())
        probs.append(logits.softmax(-1).cpu().numpy())
    y = np.concatenate(ys); p = np.concatenate(probs)
    metrics = scores(y,p)
    metrics['unweighted_ce'] = float(loss_sum/count)
    return metrics,y,p


def train_one(args, task, y, task_hash, mode, seed, ix, split_column):
    seed_all(seed)
    device = torch.device('cuda')
    out = run_path(args, 'molclr_gin', 'full', mode, seed)
    config = run_config(args, task_hash)
    if check_run(out,args,config):
        return
    smiles = task.canonical_smiles.astype(str).to_numpy()
    def dataloader(part):
        return DataLoader(GraphDataset(smiles,y,ix[part]),
            batch_size=args.batch_size if part=='train' else args.eval_batch_size,
            shuffle=part=='train',num_workers=args.num_workers,pin_memory=True,
            persistent_workers=args.num_workers>0,
            generator=torch.Generator().manual_seed(seed) if part=='train' else None)
    dls = {part:dataloader(part) for part in ('train','validation','test')}
    model = MolCLRMulticlass(args.checkpoint).to(device)
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    if not encoder_params:
        raise RuntimeError('Pretrained MolCLR encoder unexpectedly frozen')
    optimizer = torch.optim.AdamW([
        {'params':encoder_params,'lr':args.encoder_lr},
        {'params':list(model.head.parameters()),'lr':args.head_lr}],weight_decay=args.weight_decay)
    weights = balanced_weights(y[ix['train']])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights,device=device))
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    stopper = MeaningfulEarlyStopper(args.early_stopping_patience,args.min_delta,args.min_epochs)
    best_auc=-np.inf;best_pr=-np.inf;best_epoch=0;best_state=None;history=[]
    started=time.monotonic();torch.cuda.reset_peak_memory_stats(device)
    print('START molclr_gin full',mode,seed,'n_train',len(ix['train']),
          'class_weights',weights.tolist(),'trainable',trainable,flush=True)
    for epoch in range(1,args.epochs+1):
        t0=time.monotonic();model.train();running=0.;n=0
        for step,batch in enumerate(dls['train']):
            batch=batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            yy=batch.y.long().view(-1)
            logits=model(batch).float()
            loss=criterion(logits,yy)
            loss.backward()
            if epoch==1 and step==0:
                grad=model.encoder.feat_lin.weight.grad
                if grad is None or float(grad.detach().abs().sum())<=0:
                    raise RuntimeError('MolCLR encoder gradient test FAILED')
                print('ENCODER-GRADIENT PASS',flush=True)
            nn.utils.clip_grad_norm_(encoder_params+list(model.head.parameters()),args.max_grad_norm)
            optimizer.step()
            n+=len(yy);running+=float(loss.item())*len(yy)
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
        print('molclr_gin full',mode,seed,'epoch',epoch,'val_auc',round(val['auroc'],6),
              'val_auprc',round(val['auprc'],6),'stale',stopper.stale_epochs,flush=True)
        if stop:
            print('EARLY STOP molclr_gin full',mode,seed,'epoch',epoch,'best_epoch',best_epoch,flush=True)
            break
    assert best_state is not None
    model.load_state_dict(best_state,strict=True)
    val,vy,vp=eval_once(model,dls['validation'],device)
    if abs(val['auroc'] - best_auc) > 1e-6 or abs(val['auprc'] - best_pr) > 1e-6:
        raise RuntimeError('Restored checkpoint does not reproduce selected validation metrics')
    test,ty,tp=eval_once(model,dls['test'],device)
    elapsed=time.monotonic()-started
    meta={'script_version':VERSION,'task':'np_classification_7class',
          'feature':'molclr_gin','adaptation_mode':'full',
          'split_mode':mode,'split_seed':seed,'split_column':split_column,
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
        'feature','split_mode','split_seed','selected_epoch','test_macro_auroc',
        'test_macro_auprc','epochs_trained','training_seconds')}),flush=True)
    del model,optimizer,dls,best_state
    torch.cuda.empty_cache()


def main():
    args=parse_args();check_args(args)
    if args.batch_size < 1 or args.eval_batch_size < 1 or args.num_workers < 0:
        raise ValueError('Invalid batch size / num workers')
    task,y,ids,task_hash=load_task(args)
    combos=[(mode,seed) for mode in (['random','scaffold'] if args.split_mode=='both' else [args.split_mode])
            for seed in args.split_seeds]
    splits={(mode,seed):get_split(task,y,mode,seed) for mode,seed in combos}
    if args.data_check_only:
        print('PASS original NP-classification task and split assignments; no model loaded',flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required')
    from pathlib import Path
    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError(args.checkpoint)
    for mode,seed in combos:
        ix,column=splits[(mode,seed)]
        ix=smoke_indices(ix,y,args.smoke_limit,seed)
        train_one(args,task,y,task_hash,mode,seed,ix,column)
        summarize(args,'molclr_gin')
    print('PASS NP-classification MolCLR-GIN runs complete',flush=True)


if __name__=='__main__':main()
