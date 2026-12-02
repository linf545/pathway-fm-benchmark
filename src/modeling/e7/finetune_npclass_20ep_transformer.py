#!/usr/bin/env python3
"""E7 seven-class NP classification: ChemBERTa / MolFormer full FT and LoRA.

Reuses the original NP-classification pretrained model, PEFT, tokenization,
mean pooling and seven-class label/split loader. Revises stopping and
checkpointing to match E7 KEGG and NP-likeness, without touching prior runs.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

import finetune_np_classification as old
from npclass_ft_common import (
    VERSION, LABELS, add_data_args, add_stopping_args, check_args, seed_all,
    load_task, get_split, smoke_indices, sha256, balanced_weights, scores,
    per_class_scores, is_better, MeaningfulEarlyStopper, run_path, run_config,
    check_run, save_run, summarize,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_data_args(p)
    add_stopping_args(p)
    p.add_argument('--model-name-or-path', required=True)
    p.add_argument('--feature-name', choices=['chemberta_77m_mlm', 'molformer_c3_1_1b'], required=True)
    p.add_argument('--adaptation-modes', choices=['full', 'lora'], nargs='+', default=['full','lora'])
    p.add_argument('--train-batch-size', type=int, default=16)
    p.add_argument('--eval-batch-size', type=int, default=64)
    p.add_argument('--gradient-accumulation-steps', type=int, default=4)
    p.add_argument('--full-learning-rate', type=float, default=2e-5)
    p.add_argument('--lora-learning-rate', type=float, default=1e-4)
    p.add_argument('--head-learning-rate', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--warmup-ratio', type=float, default=0.06)
    p.add_argument('--max-grad-norm', type=float, default=1.0)
    p.add_argument('--max-length', type=int, default=256)
    p.add_argument('--head-dropout', type=float, default=0.0)
    p.add_argument('--lora-r', type=int, default=8)
    p.add_argument('--lora-alpha', type=int, default=16)
    p.add_argument('--lora-dropout', type=float, default=.1)
    p.add_argument('--lora-target-modules', nargs='+', default=['query','value'])
    p.add_argument('--precision', choices=['bf16','fp16','fp32'], default='bf16')
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--gradient-checkpointing', action='store_true')
    p.add_argument('--trust-remote-code', action='store_true')
    p.add_argument('--local-files-only', action='store_true')
    return p.parse_args()


def create_loader(dataset, collator, batch, shuffle, seed, workers):
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, collate_fn=collator,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
        num_workers=workers, pin_memory=True, persistent_workers=workers > 0)


def eval_once(model, loader, device, precision):
    y, prob, ids, loss = old.predict(model, loader, device, precision)
    result = scores(y, prob)
    result['unweighted_ce'] = float(loss)
    return result, y, prob, ids


def train_one(args, task, y, ids, task_hash, mode, seed, ix, split_column, tokenizer, adaptation):
    seed_all(seed)
    out = run_path(args, args.feature_name, adaptation, mode, seed)
    config = run_config(args, task_hash)
    if check_run(out, args, config):
        return
    device = torch.device('cuda')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if args.precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 unsupported by current GPU')

    encoder, hidden, matched = old.configure_encoder(args.model_name_or_path, adaptation, args)
    model = old.MeanPooledMulticlassClassifier(
        encoder=encoder, hidden_size=hidden, n_classes=7, head_dropout=args.head_dropout).to(device)
    total_params, trainable = old.count_parameters(model)
    if not any(p.requires_grad for p in model.encoder.parameters()):
        raise RuntimeError('Pretrained encoder is not trainable')

    datasets = {}
    for part, indices in ix.items():
        subset = task.iloc[indices]
        datasets[part] = old.SmilesDataset(
            compound_ids=ids[indices],
            smiles=subset.canonical_smiles.astype(str).to_numpy(), labels=y[indices])
    collator = old.SmilesBatchCollator(
        tokenizer=tokenizer, max_length=args.max_length,
        pad_to_multiple_of=8 if args.precision != 'fp32' else None)
    loaders = {part: create_loader(datasets[part], collator,
        args.train_batch_size if part == 'train' else args.eval_batch_size,
        part == 'train', seed, args.num_workers) for part in datasets}
    weights = balanced_weights(y[ix['train']])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    # The previous transformer code normalized these weights by their mean,
    # which has no effect with PyTorch CrossEntropyLoss(reduction='mean').
    groups = [
        {'params': [p for p in model.encoder.parameters() if p.requires_grad],
         'lr': args.full_learning_rate if adaptation == 'full' else args.lora_learning_rate,
         'weight_decay': args.weight_decay if adaptation == 'full' else 0.},
        {'params': list(model.classifier.parameters()),
         'lr': args.head_learning_rate, 'weight_decay': args.weight_decay},
    ]
    optimizer = torch.optim.AdamW(groups)
    accum = args.gradient_accumulation_steps
    nupdates = math.ceil(len(loaders['train'])/accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer,
        num_warmup_steps=round(nupdates * args.warmup_ratio), num_training_steps=nupdates)
    scaler = torch.amp.GradScaler('cuda', enabled=args.precision == 'fp16')
    stopper = MeaningfulEarlyStopper(args.early_stopping_patience, args.min_delta, args.min_epochs)
    best_auc = -np.inf; best_pr = -np.inf; best_epoch = 0; best_state = None; history = []
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    print('START', args.feature_name, adaptation, mode, seed, 'n_train',len(ix['train']),
          'class_counts',np.bincount(y[ix['train']],minlength=7).tolist(),
          'weights',weights.tolist(), 'trainable_params',trainable,flush=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        n = 0; running = 0.
        for step,batch in enumerate(loaders['train'], 1):
            yy = batch['labels'].to(device, non_blocking=True).long()
            inputs = old.move_batch_to_device(batch, device)
            with old.autocast_context(args.precision):
                logits = model(**inputs)
                loss = criterion(logits.float(), yy)
            # Correct final incomplete gradient accumulation group, as in KEGG.
            first_step = ((step-1)//accum)*accum
            group_size = min(accum, len(loaders['train'])-first_step)
            if scaler.is_enabled():
                scaler.scale(loss/group_size).backward()
            else:
                (loss/group_size).backward()
            if step % accum == 0 or step == len(loaders['train']):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.max_grad_norm)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            n += len(yy)
            running += float(loss.detach().item()) * len(yy)
        val, _, _, _ = eval_once(model, loaders['validation'], device, args.precision)
        if is_better(val['auroc'], val['auprc'], best_auc, best_pr):
            best_auc = val['auroc']; best_pr = val['auprc']; best_epoch = epoch
            # Capture all persistent encoder state, including non-trainable buffers.
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
        stop, meaningful = stopper.step(epoch, val['auroc'])
        history.append({
            'epoch': epoch, 'train_balanced_loss': running/n,
            'validation_macro_auroc': val['auroc'], 'validation_macro_auprc': val['auprc'],
            'validation_macro_f1': val['macro_f1'], 'validation_unweighted_ce': val['unweighted_ce'],
            'early_stop_stale_epochs': stopper.stale_epochs,
            'meaningful_auroc_improvement': meaningful, 'seconds': time.monotonic()-t0,
        })
        print(args.feature_name, adaptation, mode, seed, 'epoch', epoch,
            'val_auc',round(val['auroc'],6), 'val_auprc',round(val['auprc'],6),
            'stale',stopper.stale_epochs, flush=True)
        if stop:
            print('EARLY STOP',args.feature_name,adaptation,mode,seed,'epoch',epoch,
                  'best_epoch',best_epoch,flush=True)
            break

    assert best_state is not None and best_epoch > 0
    model.load_state_dict(best_state, strict=True)
    validation, vy, vp, vid = eval_once(model, loaders['validation'], device, args.precision)
    auc_delta = abs(float(validation['auroc']) - float(best_auc))
    pr_delta = abs(float(validation['auprc']) - float(best_pr))
    print('CHECKPOINT_VERIFY', args.feature_name, adaptation, mode, seed,
          'best_epoch', best_epoch,
          'recorded_auc', best_auc, 'restored_auc', validation['auroc'],
          'delta_auc', auc_delta,
          'recorded_auprc', best_pr, 'restored_auprc', validation['auprc'],
          'delta_auprc', pr_delta, flush=True)
    if auc_delta > 1e-6 or pr_delta > 1e-6:
        raise RuntimeError('Full-state checkpoint still fails validation reproduction; '
                           'retain this run as failed and inspect CHECKPOINT_VERIFY output')
    test, ty, tp, tid = eval_once(model, loaders['test'], device, args.precision)
    elapsed = time.monotonic()-start
    meta = {
        'script_version': VERSION, 'task': 'np_classification_7class',
        'feature': args.feature_name, 'adaptation_mode': adaptation,
        'split_mode': mode, 'split_seed': seed, 'split_column': split_column,
        'selected_epoch': best_epoch, 'epochs_requested':args.epochs,
        'epochs_trained':len(history), 'stopped_early':stopper.stopped,
        'early_stopping_patience':args.early_stopping_patience,
        'early_stopping_min_delta':args.min_delta,'early_stopping_min_epochs':args.min_epochs,
        'checkpoint_selection_metric':'validation_macro_auroc_then_macro_auprc',
        'checkpoint_state_format':'complete_state_dict_including_buffers',
        'training_loss':'balanced_seven_class_cross_entropy',
        'train_class_counts':np.bincount(y[ix['train']],minlength=7).tolist(),
        'class_weights':weights.tolist(), 'label_columns':list(LABELS),
        'n_train':len(ix['train']), 'n_validation':len(ix['validation']), 'n_test':len(ix['test']),
        'validation_macro_auroc':validation['auroc'], 'validation_macro_auprc':validation['auprc'],
        'test_macro_auroc':test['auroc'],'test_macro_auprc':test['auprc'],
        'test_macro_f1':test['macro_f1'],'test_balanced_accuracy':test['balanced_accuracy'],
        'trainable_parameters':trainable,'total_parameters':total_params,
        'matched_lora_modules':matched,
        'training_seconds':elapsed,'peak_allocated_gpu_memory_bytes':torch.cuda.max_memory_allocated(device),
        'args':vars(args),
    }
    # Retain IDs to permit alignment with the original frozen-model test set.
    save_run(out, config, meta, history, vy, vp, ty, tp, best_state,
             validation_ids=vid, test_ids=tid)
    print('TEST', json.dumps({k:meta[k] for k in (
        'feature','adaptation_mode','split_mode','split_seed','selected_epoch',
        'test_macro_auroc','test_macro_auprc','epochs_trained','training_seconds')}),flush=True)
    del model,encoder,optimizer,scheduler,best_state,loaders
    torch.cuda.empty_cache()


def main():
    args = parse_args(); check_args(args)
    if args.train_batch_size < 1 or args.eval_batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError('Invalid batch size / accumulation')
    if args.num_workers < 0:
        raise ValueError('Negative num_workers')
    task, y, ids, task_hash = load_task(args)
    experiments = [(mode,seed) for mode in (['random','scaffold'] if args.split_mode == 'both' else [args.split_mode])
                   for seed in args.split_seeds]
    splits = {(mode,seed):get_split(task,y,mode,seed) for mode,seed in experiments}
    if args.data_check_only:
        print('PASS original NP-classification task + saved splits; model not loaded', flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path,
             trust_remote_code=args.trust_remote_code, local_files_only=args.local_files_only)
    if tokenizer.pad_token is None:
        token = tokenizer.eos_token or tokenizer.sep_token or tokenizer.cls_token
        if token is None:
            raise RuntimeError('Tokenizer lacks a usable padding token')
        tokenizer.pad_token = token
    for mode, seed in experiments:
        full_ix, column = splits[(mode,seed)]
        ix = smoke_indices(full_ix,y,args.smoke_limit,seed)
        for adaptation in args.adaptation_modes:
            train_one(args,task,y,ids,task_hash,mode,seed,ix,column,tokenizer,adaptation)
            summarize(args,args.feature_name)
    print('PASS E7 NP-classification transformer queue complete',flush=True)


if __name__ == '__main__':
    main()
