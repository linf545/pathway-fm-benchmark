#!/usr/bin/env python3
"""Build the descriptive cross-task summary from the audited E6 summaries.

No model fitting, hypothesis tests, or selective pairwise comparisons.
The sample-efficiency indicator follows manuscript Table cross_task_summary:
True if an FM exceeds the stronger Morgan baseline at any evaluated size.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

FEATURES = {
    'morgan_r2_2048', 'morgan_r3_2048', 'chemberta_77m_mlm',
    'chemberta_100m_mlm', 'molformer_c3_1_1b', 'nafm_graph_mean',
    'molclr_gcn', 'molclr_gin', 'graphmvp_gin', 'molebert_gin',
    'chemeleon', 'moljepa_cls',
}
MORGAN = ['morgan_r2_2048', 'morgan_r3_2048']
ALIASES = {'pmn': 'pmn_secondary_pathway', 'kegg': 'kegg_pathway',
           'plantcyc': 'plantcyc_reaction_neighbor'}
SIZES = {
    'np_likeness': [3, 10, 30, 100, 300, 1000, 3000, 10000, 30000, 100000],
    'np_classification': [10, 30, 100, 300, 1000, 10000],
    'pmn_secondary_pathway': [1, 2, 4],
    'kegg_pathway': [4, 8, 16, 24, 32, 64],
    'plantcyc_reaction_neighbor': [10, 30, 100, 300, 1000, 3000],
}
GROUPS = [(task, split, variant) for task in SIZES
          for split in ('random', 'scaffold_pair' if task == 'plantcyc_reaction_neighbor' else 'scaffold')
          for variant in (('easy', 'mixed', 'hard') if task == 'plantcyc_reaction_neighbor' else ('all',))]
KEY = ['task', 'split', 'condition', 'feature']


def load(path, efficiency=False):
    d = pd.read_csv(path, sep='\t')
    keys = KEY + (['requested_n'] if efficiency else [])
    count = 'n_units' if efficiency else 'n_seeds'
    required = set(keys + [count, 'auroc_mean', 'auprc_mean'])
    if not required.issubset(d.columns):
        raise ValueError(f'{path}: missing columns {sorted(required-set(d.columns))}')
    d['task'] = d.task.replace(ALIASES)
    if efficiency:
        d['requested_n'] = pd.to_numeric(d.requested_n, errors='raise')
    if d.duplicated(keys).any():
        raise ValueError(f'{path}: duplicate keys')
    expected = {(task, split, variant, f, n)
                for task, split, variant in GROUPS for f in FEATURES for n in SIZES[task]} if efficiency else {
                    (task, split, variant, f) for task, split, variant in GROUPS for f in FEATURES}
    actual = set(d[keys].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError(f'{path}: incomplete/unexpected coverage; missing={sorted(expected-actual)[:10]}, extra={sorted(actual-expected)[:10]}')
    if not pd.to_numeric(d[count], errors='raise').eq(5).all():
        raise ValueError(f'{path}: expected five units per model/condition')
    for metric in ['auroc_mean', 'auprc_mean']:
        d[metric] = pd.to_numeric(d[metric], errors='raise')
        if not d[metric].between(0, 1).all():
            raise ValueError(f'{path}: invalid {metric}')
    if efficiency and 'n_convergence_warnings' in d and not d.n_convergence_warnings.eq(0).all():
        raise ValueError(f'{path}: convergence warnings present')
    return d


def summarize(full, eff):
    rows = []
    for task, split, condition in GROUPS:
        a = full[(full.task == task) & (full.split == split) & (full.condition == condition)]
        b = eff[(eff.task == task) & (eff.split == split) & (eff.condition == condition)]
        means = a.set_index('feature').auroc_mean.sort_index()
        best_fm = means.drop(MORGAN).idxmax()
        best_morgan = means[MORGAN].idxmax()
        best = means.idxmax()
        curves = b.pivot(index='requested_n', columns='feature', values='auroc_mean').sort_index()
        gains = curves.drop(columns=MORGAN).sub(curves[MORGAN].max(axis=1), axis=0)
        n = gains.max(axis=1).idxmax()
        model = gains.loc[n].idxmax()
        gain = float(gains.loc[n, model])
        rows.append(dict(task=task, split=split, condition=condition,
                         best_overall=best, best_overall_auroc=means[best],
                         best_fm=best_fm, best_fm_auroc=means[best_fm],
                         best_morgan=best_morgan, best_morgan_auroc=means[best_morgan],
                         fm_minus_best_morgan_full=means[best_fm]-means[best_morgan],
                         fm_sample_efficiency_advantage=bool(gain > 0),
                         max_sample_efficiency_gain=gain, gain_training_size=int(n),
                         gain_feature=model, n_training_sizes=len(curves)))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    root = p.parse_args().project_root.resolve()
    base = root / 'results/e6/consolidated'
    full = load(base / 'e6_all_models_summary.tsv')
    eff = load(root / 'results/e6/sample_efficiency_consolidated/e6_efficiency_learning_curves.tsv', True)
    result = summarize(full, eff)
    out = base / 'e6_cross_task_summary.tsv'
    tmp = out.with_suffix('.tsv.tmp')
    result.to_csv(tmp, sep='\t', index=False)
    tmp.replace(out)
    print(result.to_string(index=False))
    print(f'Wrote {out} ({len(result)} conditions; no hypothesis tests)')


if __name__ == '__main__':
    main()
