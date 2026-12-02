#!/usr/bin/env python3
"""Shared E7 seven-class NP-classification protocol, 20-epoch upper bound.

The binary NP-likeness and KEGG multilabel tasks use different losses;
this task is mutually exclusive multiclass and requires balanced CE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score

VERSION = 'e7_npclass_20ep_auc_earlystop_v1'
SEEDS = (2026, 2027, 2028, 2029, 2030)
LABELS = tuple(f'label_{i}' for i in range(1, 8))
NP_CLASS_NAMES = {
    1:'Alkaloids', 2:'Amino acids and peptides', 3:'Carbohydrates',
    4:'Fatty acids', 5:'Polyketides',
    6:'Shikimates and phenylpropanoids', 7:'Terpenoids',
}


def add_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--task-file', default='data/tasks/np_classification/npclassifier_label_task.tsv')
    parser.add_argument('--expected-compounds', type=int, default=78331)
    parser.add_argument('--split-mode', choices=['both', 'random', 'scaffold'], default='both')
    parser.add_argument('--split-seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--output-root', default='results/e7/np_classification_20ep')
    parser.add_argument('--smoke-limit', type=int, default=0, help='Per-class cap for each partition; separate smoke output only')
    parser.add_argument('--data-check-only', action='store_true')
    parser.add_argument('--resume', action='store_true')


def add_stopping_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--min-epochs', type=int, default=5)
    parser.add_argument('--early-stopping-patience', type=int, default=3)
    parser.add_argument('--min-delta', type=float, default=0.001)


def check_args(args: argparse.Namespace) -> None:
    if args.epochs < 1 or not 1 <= args.min_epochs <= args.epochs:
        raise ValueError('Expected 1 <= min_epochs <= epochs')
    if args.early_stopping_patience < 1 or not 0 <= args.min_delta < 1:
        raise ValueError('Expected patience >= 1 and 0 <= min_delta < 1')
    if len(set(args.split_seeds)) != len(args.split_seeds):
        raise ValueError('Duplicate seeds')
    if args.smoke_limit and args.smoke_limit < 2:
        raise ValueError('Smoke limit must be at least 2 per class')
    if args.smoke_limit and 'smoke' not in str(Path(args.output_root)):
        raise ValueError('Smoke data must use a dedicated output path containing smoke')


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_task(args):
    path = Path(args.task_file)
    task = pd.read_csv(path, sep='\t', low_memory=False)
    if len(task) != args.expected_compounds:
        raise ValueError(f'Expected {args.expected_compounds} compounds, found {len(task)}')
    required = set(LABELS) | {'canonical_smiles', 'inchikey'}
    if missing := required - set(task.columns):
        raise ValueError(f'Missing NP-classification columns: {sorted(missing)}')
    if task.canonical_smiles.isna().any() or task.inchikey.isna().any():
        raise ValueError('Null SMILES/InChIKey')
    if not task.inchikey.is_unique:
        raise ValueError('Duplicate task InChIKey')
    label = task[list(LABELS)].to_numpy(dtype=np.int8)
    if not np.isin(label, [0, 1]).all() or not (label.sum(axis=1) == 1).all():
        raise ValueError('NP-classification must have exactly one of seven labels per molecule')
    y = label.argmax(axis=1).astype(np.int64)
    if not np.array_equal(np.unique(y), np.arange(7)):
        raise ValueError('All seven classes required')
    for candidate in ('np_task_id', 'compound_id', 'inchikey'):
        if candidate in task.columns:
            ids = task[candidate].astype(str).to_numpy()
            if len(np.unique(ids)) != len(task):
                raise ValueError(f'Nonunique task IDs: {candidate}')
            break
    else:
        raise ValueError('Missing NP-classification identifier')
    print('DATA PASS', len(task), 'class_counts=', np.bincount(y, minlength=7).tolist(), flush=True)
    return task, y, ids, sha256(path)


def get_split(task, y, mode, seed):
    column = f'{mode}_split_{seed}'
    expected = {'random': {'train': 'train', 'validation': 'val', 'test': 'test'},
                'scaffold': {'train': 'scaffold_train', 'validation': 'scaffold_val', 'test': 'scaffold_test'}}
    if column not in task:
        raise ValueError(f'Missing original split column {column}')
    values = task[column].astype(str)
    if set(values.unique()) != set(expected[mode].values()):
        raise ValueError(f'{column} has missing/unexpected partition values')
    ix = {name: np.flatnonzero(values.eq(tag).to_numpy()) for name, tag in expected[mode].items()}
    together = np.concatenate(list(ix.values()))
    if len(together) != len(task) or len(np.unique(together)) != len(task):
        raise ValueError('Split partition is not exhaustive and disjoint')
    for name, ids in ix.items():
        if np.any(np.bincount(y[ids], minlength=7) == 0):
            raise ValueError(f'{column}: {name} missing class')
    if mode == 'scaffold' and 'murcko_scaffold' in task:
        groups = {name: set(task.iloc[ii].murcko_scaffold.fillna('').astype(str)) - {''}
                  for name, ii in ix.items()}
        for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
            if groups[a] & groups[b]:
                raise ValueError(f'{column}: {a}/{b} share scaffolds')
    print('SPLIT-QC PASS', mode, seed,
          {k: (len(v), np.bincount(y[v], minlength=7).tolist()) for k, v in ix.items()}, flush=True)
    return ix, column


def smoke_indices(ix, y, limit, seed):
    if not limit:
        return ix
    result = {}
    for split, indices in ix.items():
        rng = np.random.default_rng(int(seed) + {'train': 0, 'validation': 1, 'test': 2}[split])
        choices = []
        for cls in range(7):
            candidates = indices[y[indices] == cls]
            chosen = rng.choice(candidates, size=min(len(candidates), limit), replace=False)
            choices.extend(chosen.tolist())
        result[split] = np.asarray(sorted(choices), dtype=np.int64)
    return result


def balanced_weights(y_train):
    counts = np.bincount(y_train, minlength=7)
    if np.any(counts == 0):
        raise ValueError('Missing class in training partition')
    return np.asarray(len(y_train) / (7.0 * counts), dtype=np.float32)


def scores(y, p):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (len(y), 7) or not np.isfinite(p).all():
        raise ValueError(f'Invalid multiclass prediction shape/finite values: {p.shape}')
    if not np.allclose(p.sum(axis=1), 1., atol=1e-4):
        raise ValueError('Seven-class probabilities do not sum to one')
    binary = (y[:, None] == np.arange(7)[None, :]).astype(np.int8)
    pred = p.argmax(axis=1)
    return {
        'auroc': float(roc_auc_score(y, p, labels=np.arange(7), multi_class='ovr', average='macro')),
        'auprc': float(np.clip(average_precision_score(binary, p, average='macro'), 0.0, 1.0)),
        'macro_f1': float(f1_score(y, pred, average='macro', zero_division=0)),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
    }


def per_class_scores(y, p, label_ids=range(1, 8)):
    pred = np.asarray(p).argmax(axis=1)
    rows = []
    for k, label_id in enumerate(label_ids):
        truth = (np.asarray(y) == k).astype(np.int8)
        rows.append({'class_index': k, 'label_id': label_id, 'class_name': NP_CLASS_NAMES[label_id],
                     'n_positive': int(truth.sum()),
                     'auroc': float(roc_auc_score(truth, p[:, k])),
                     'auprc': float(np.clip(average_precision_score(truth, p[:, k]), 0.0, 1.0)),
                     'f1': float(f1_score(truth, (pred == k).astype(int), zero_division=0))})
    return rows


def is_better(auc, pr, best_auc, best_pr):
    return auc > best_auc or (auc == best_auc and pr > best_pr)


class MeaningfulEarlyStopper:
    """Match KEGG: early stop against last meaningful AUROC reference.

    Independently preserve the raw highest AUROC checkpoint, including
    improvements smaller than min_delta.
    """
    def __init__(self, patience=3, min_delta=.001, min_epochs=5):
        if patience < 1 or min_delta < 0 or min_epochs < 1:
            raise ValueError('Invalid early stop settings')
        self.patience, self.min_delta, self.min_epochs = int(patience), float(min_delta), int(min_epochs)
        self.reference_auc = -np.inf
        self.stale_epochs = 0
        self.stopped = False

    def step(self, epoch, auc):
        if not np.isfinite(auc) or self.stopped:
            raise ValueError('Invalid AUROC or stopper reused after stopping')
        meaningful = not np.isfinite(self.reference_auc) or auc >= self.reference_auc + self.min_delta - 1e-12
        if meaningful:
            self.reference_auc = float(auc)
            self.stale_epochs = 0
        else:
            self.stale_epochs += 1
        self.stopped = epoch >= self.min_epochs and self.stale_epochs >= self.patience
        return self.stopped, bool(meaningful)


def run_path(args, feature, adaptation, mode, seed):
    return Path(args.output_root) / feature / adaptation / mode / f'seed{seed}'


def run_config(args, task_hash):
    excluded = {'resume', 'data_check_only', 'split_seeds', 'split_mode', 'output_root'}
    config = {k: v for k, v in vars(args).items() if k not in excluded}
    return {**config, 'script_version': VERSION, 'task_sha256': task_hash}


def check_run(out, args, config):
    meta_file = out / 'run_metadata.json'
    if not out.exists():
        return False
    if not meta_file.is_file():
        raise FileExistsError(f'Existing incomplete run: {out}; inspect or move it before retrying')
    if not args.resume:
        raise FileExistsError(f'Existing run: {out}. Use --resume')
    meta = json.loads(meta_file.read_text())
    if meta.get('run_config') != config or meta.get('script_version') != VERSION:
        raise ValueError(f'Resume config mismatch: {out}')
    for name in ('epoch_history.tsv', 'predictions.npz', 'best.pt', 'per_class.tsv'):
        if not (out / name).is_file():
            raise FileNotFoundError(f'Incomplete run {out}: {name}')
    print('RESUME SKIP', out, flush=True)
    return True


def save_run(out, config, metadata, history, vy, vp, ty, tp, best_state, validation_ids=None, test_ids=None):
    out.mkdir(parents=True, exist_ok=True)
    hist = pd.DataFrame(history)
    chosen = hist.sort_values(['validation_macro_auroc', 'validation_macro_auprc', 'epoch'],
                              ascending=[False, False, True]).iloc[0]
    if int(chosen.epoch) != int(metadata['selected_epoch']):
        raise ValueError('Internal error: selected checkpoint does not match validation metric maximum')
    hist.to_csv(out / 'epoch_history.tsv', sep='\t', index=False)
    payload = {'validation_y':vy, 'validation_probability':vp, 'test_y':ty, 'test_probability':tp}
    if validation_ids is not None and test_ids is not None:
        payload.update(validation_ids=np.asarray(validation_ids, dtype=str), test_ids=np.asarray(test_ids, dtype=str))
    np.savez_compressed(out / 'predictions.npz', **payload)
    pd.DataFrame([{**row, 'split':'validation'} for row in per_class_scores(vy,vp)] +
                 [{**row, 'split':'test'} for row in per_class_scores(ty,tp)]).to_csv(
                 out / 'per_class.tsv', sep='\t', index=False)
    torch.save(best_state, out / 'best.pt')
    (out / 'run_metadata.json').write_text(json.dumps({**metadata, 'run_config': config}, indent=2, default=str) + '\n')


def summarize(args, feature):
    root = Path(args.output_root) / feature
    records = []
    for f in root.glob('**/run_metadata.json'):
        try:
            data = json.loads(f.read_text())
            if data.get('script_version') == VERSION:
                records.append({'feature': feature, 'adaptation_mode': data['adaptation_mode'],
                                'split_mode': data['split_mode'], 'split_seed': int(data['split_seed']),
                                'selected_epoch': int(data['selected_epoch']), 'epochs_trained': int(data['epochs_trained']),
                                'test_macro_auroc': float(data['test_macro_auroc']),
                                'test_macro_auprc': float(data['test_macro_auprc']),
                                'test_macro_f1': float(data['test_macro_f1']),
                                'validation_macro_auroc': float(data['validation_macro_auroc']),
                                'training_seconds': float(data['training_seconds'])})
        except (KeyError, ValueError, TypeError) as exc:
            raise RuntimeError(f'Invalid result summary {f}: {exc}') from exc
    if not records:
        return
    frame = pd.DataFrame(records).sort_values(['adaptation_mode', 'split_mode', 'split_seed'])
    if frame.duplicated(['adaptation_mode','split_mode','split_seed']).any():
        raise ValueError('Duplicate configurations in summary')
    root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(root / 'e7_np_classification_runs.tsv', sep='\t', index=False)
    grouped = frame.groupby(['feature','adaptation_mode','split_mode'], as_index=False).agg(
        mean_test_auroc=('test_macro_auroc', 'mean'), sd_test_auroc=('test_macro_auroc','std'),
        mean_test_auprc=('test_macro_auprc','mean'), n_seeds=('split_seed','nunique'))
    grouped.to_csv(root / 'e7_np_classification_summary.tsv', sep='\t', index=False)
    print('RESULTS', root / 'e7_np_classification_summary.tsv', flush=True)
    print(grouped.to_string(index=False), flush=True)
