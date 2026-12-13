#!/usr/bin/env python3
"""E7: separate main full fine-tuning and supplementary LoRA figures."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator
from scipy.stats import t

TASKS = ['np_likeness', 'np_classification', 'kegg_pathway']
TASK_LABELS = ['NP-likeness', 'NP chemical-class prediction', 'KEGG pathway prediction']
MODELS = ['morgan_r2_2048', 'chemberta_77m_mlm', 'molformer_c3_1_1b', 'chemeleon', 'molclr_gin', 'nafm_graph_mean']
MODEL_LABELS = ['Morgan r2', 'ChemBERTa-77M', 'MolFormer', 'CheMeleon', 'MolCLR-GIN', 'NaFM']
SPLITS = ['random', 'scaffold']
SEEDS = list(range(2026, 2031))
KEY = ['task', 'feature', 'split', 'split_seed', 'adaptation']
MODES = ['Frozen', 'LoRA', 'Full fine-tuning']


def load_runs(root):
    f = pd.read_csv(root / 'results/e6/consolidated/e6_all_models_per_seed.tsv', sep='\t')
    f = f.loc[f.task.isin(TASKS) & f.feature.isin(MODELS) & f['split'].isin(SPLITS) & f.condition.eq('all')].copy()
    f['adaptation'] = np.where(f.feature.eq(MODELS[0]), 'Morgan baseline', 'Frozen')
    frames = [f[KEY + ['auroc']]]
    for task in TASKS:
        for model in MODELS[1:]:
            transformer = model in MODELS[1:3]
            if task == 'kegg_pathway':
                name = 'e7_kegg_' + ('transformer' if transformer else 'full') + '_repeated_runs.tsv'
            elif task == 'np_classification':
                name = 'e7_np_classification_runs.tsv'
            else:
                name = 'e7_np_likeness_repeated_runs.tsv'
            p = root / 'results/e7' / (task + '_20ep') / model / name
            d = pd.read_csv(p, sep='\t')
            expected_modes = {'full', 'lora'} if transformer else {'full'}
            if set(d.feature) != {model} or set(d.adaptation_mode) != expected_modes:
                raise ValueError(f'Unexpected model/adaptation in {p}')
            d['task'] = task
            d['adaptation'] = d.adaptation_mode.map({'full': 'Full fine-tuning', 'lora': 'LoRA'})
            d = d.rename(columns={'split_mode': 'split', 'test_auroc' if task == 'np_likeness' else 'test_macro_auroc': 'auroc'})
            frames.append(d[KEY + ['auroc']])
    return pd.concat(frames, ignore_index=True)


def validate(d):
    expected = set()
    for task in TASKS:
        for split in SPLITS:
            for feature in MODELS:
                modes = ['Morgan baseline'] if feature == MODELS[0] else ['Frozen', 'Full fine-tuning'] + (['LoRA'] if feature in MODELS[1:3] else [])
                expected.update((task, feature, split, seed, mode) for seed in SEEDS for mode in modes)
    observed = set(d[KEY].itertuples(index=False, name=None))
    if len(d) != len(expected) or observed != expected or d.duplicated(KEY).any():
        raise ValueError(f'Unexpected or duplicate run keys: missing={expected-observed}, extra={observed-expected}')
    if not np.isfinite(d.auroc).all() or not d.auroc.between(0, 1).all():
        raise ValueError('Invalid AUROC')
    print(f'QC passed: {len(d)} runs including 210 E7 and 180 frozen/baseline runs')


def summarize(d, keys, metric):
    s = d.groupby(keys, sort=False)[metric].agg(n='size', mean='mean', sd='std').reset_index()
    s['ci_half_width'] = t.ppf(.975, s.n-1)*s.sd/np.sqrt(s.n)
    s['ci_low'] = s['mean']-s.ci_half_width
    s['ci_high'] = s['mean']+s.ci_half_width
    return s


def make_figures(d, main_output, supplementary_output, source, dpi=600):
    validate(d)
    source.mkdir(parents=True, exist_ok=True)
    summary = summarize(d, ['task','feature','split','adaptation'], 'auroc')
    frozen = d.loc[d.adaptation.eq('Frozen'), KEY[:-1]+['auroc']].rename(columns={'auroc':'frozen_auroc'})
    base = d.loc[d.adaptation.eq('Morgan baseline'), ['task','split','split_seed','auroc']].rename(columns={'auroc':'morgan_auroc'})
    paired = d.loc[d.adaptation.isin(MODES[1:])].merge(frozen, on=KEY[:-1], validate='many_to_one').merge(base, on=['task','split','split_seed'], validate='many_to_one')
    paired['delta_vs_frozen'] = paired.auroc-paired.frozen_auroc
    paired['delta_vs_morgan'] = paired.auroc-paired.morgan_auroc
    d.to_csv(source/'e7_finetuning_by_seed.tsv',sep='\t',index=False)
    summary.to_csv(source/'e7_finetuning_summary.tsv',sep='\t',index=False)
    paired.to_csv(source/'e7_finetuning_paired_differences.tsv',sep='\t',index=False)
    delta = pd.concat([summarize(paired, ['task','feature','split','adaptation'], metric).assign(comparison=metric) for metric in ['delta_vs_frozen','delta_vs_morgan']], ignore_index=True)
    delta.to_csv(source/'e7_finetuning_paired_summary.tsv',sep='\t',index=False)
    for mode, models, output, stem in [
        ('Full fine-tuning', MODELS, main_output, 'e7_full_finetuning_comparison'),
        ('LoRA', MODELS[:3], supplementary_output, 'e7_lora_comparison'),
    ]:
        subset = d[d.feature.isin(models) & d.adaptation.isin(['Morgan baseline', 'Frozen', mode] + (['Full fine-tuning'] if mode == 'LoRA' else []))].copy()
        plot_summary = summarize(subset, ['task','feature','split','adaptation'], 'auroc')
        subset.to_csv(source/f'{stem}_by_seed.tsv',sep='\t',index=False)
        plot_summary.to_csv(source/f'{stem}_summary.tsv',sep='\t',index=False)
        plot_comparison(subset, plot_summary, models, mode, output, stem, dpi)
    print('Generated both E7 figures and source data.')


def plot_comparison(d, summary, models, mode, output, stem, dpi):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42})
    fig, axes = plt.subplots(3, 2, figsize=(7.6, 7.5), sharey='row', layout='constrained')
    if mode == 'LoRA':
        style = {'Morgan baseline': ('#222222','D',0),
                 'Frozen': ('#777777','o',-.22),
                 'LoRA': ('#D88719','s',0),
                 'Full fine-tuning': ('#2468A2','^',.22)}
    else:
        style = {'Morgan baseline': ('#222222','D',0),
                 'Frozen': ('#777777','o',-.15),
                 'Full fine-tuning': ('#2468A2','^',.15)}
    for i, task in enumerate(TASKS):
        task_data = d[d.task.eq(task)]
        task_sum = summary[summary.task.eq(task)]
        low = min(task_data.auroc.min(),task_sum.ci_low.min())
        high = max(task_data.auroc.max(),task_sum.ci_high.max())
        pad = (high-low)*.09
        for j, split in enumerate(SPLITS):
            ax = axes[i,j]
            for k, model in enumerate(models):
                for method,(color,marker,offset) in style.items():
                    values = task_data.loc[task_data.feature.eq(model)&task_data['split'].eq(split)&task_data.adaptation.eq(method)].sort_values('split_seed').auroc.to_numpy()
                    if not len(values): continue
                    center=k+offset
                    ci=t.ppf(.975,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values))
                    ax.scatter(center+np.linspace(-.042,.042,len(values)),values,marker=marker,facecolors='none',edgecolors=color,s=13,linewidths=.65,alpha=.65,zorder=3)
                    ax.errorbar(center,values.mean(),yerr=ci,fmt=marker,color=color,markersize=4.8,markeredgecolor='white',markeredgewidth=.45,capsize=2.3,linewidth=1.1,zorder=4)
            mean=task_data.loc[task_data['split'].eq(split)&task_data.feature.eq(MODELS[0]),'auroc'].mean()
            ax.axhline(mean,color='#222222',linestyle='--',linewidth=.8,alpha=.60,zorder=1)
            ax.set_ylim(low-pad,min(1.0006,high+pad))
            ax.set_xlim(-.43,len(models)-.57)
            ax.set_xticks(range(len(models)),[MODEL_LABELS[MODELS.index(m)] for m in models],rotation=25,ha='right')
            ax.set_title(f'{TASK_LABELS[i]} — {split.capitalize()} split',pad=6)
            ax.text(-.13,1.07,chr(65+i*2+j),transform=ax.transAxes,fontweight='bold',fontsize=10,va='top')
            if j==0: ax.set_ylabel('AUROC' if i==0 else 'Macro-AUROC')
            if ax.get_ylim()[1] - ax.get_ylim()[0] < 0.05:
                ax.yaxis.set_major_locator(MultipleLocator(0.01))
            else:
                ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
            ax.grid(axis='y',color='#e6e6e6',lw=.65)
            ax.set_axisbelow(True)
            ax.spines[['top','right']].set_visible(False)
    handles = [Line2D([0],[0],color=c,marker=m,linestyle='none',label='Frozen representations' if mode == 'Frozen' else mode,markersize=5) for mode,(c,m,_) in style.items()]
    fig.legend(handles=handles,loc='outside lower center',ncol=len(style),frameon=False)
    for ext in ['png','pdf']:
        fig.savefig(output/f'{stem}.{ext}',dpi=dpi,bbox_inches='tight')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path.cwd())
    p.add_argument('--output-dir',type=Path,default=None,help='Figure root containing main/, supplementary/, and source_data/')
    p.add_argument('--dpi',type=int,default=600)
    args=p.parse_args()
    root=args.project_root.resolve()
    output=args.output_dir or root/'results/figures'
    make_figures(load_runs(root),output/'main',output/'supplementary',output/'source_data',args.dpi)

if __name__=='__main__': main()
