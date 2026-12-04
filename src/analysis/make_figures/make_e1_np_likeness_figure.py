#!/usr/bin/env python3
"""E1 supplementary figure; reads existing descriptors and test statistics only."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import t

STAT = 'np_likeness_full_ensemble_main_statistics.tsv'
MODELS = {
    'morgan_r2_2048': 'Morgan r2', 'morgan_r3_2048': 'Morgan r3',
    'chemberta_77m_mlm': 'ChemBERTa-77M', 'chemberta_100m_mlm': 'ChemBERTa-100M',
    'molformer_c3_1_1b': 'MolFormer', 'molclr_gcn': 'MolCLR-GCN',
    'molclr_gin': 'MolCLR-GIN', 'graphmvp_gin': 'GraphMVP-GIN',
    'molebert_gin': 'Mole-BERT', 'nafm_graph_mean': 'NaFM',
    'chemeleon': 'CheMeleon', 'moljepa_cls': 'Mol-JEPA',
    'mw_logp_rings': 'MW + logP + rings',
}
PROPS = ['molecular_weight', 'logp', 'ring_count']
PROP_LABELS = ['Molecular weight (Da)', 'logP', 'Ring count']
COLORS = ['#0072B2', '#D55E00']

def read_stats(path):
    d = pd.read_csv(path, sep='\t')
    d = d.loc[d.eval_set.eq('test') & d.feature.isin(MODELS),
              ['feature','split_mode','n_split_replicates','auroc_mean','auroc_se']].copy()
    assert not d.duplicated(['feature','split_mode']).any(), path
    assert d.n_split_replicates.eq(5).all(), path
    assert np.isfinite(d[['auroc_mean','auroc_se']]).all().all(), path
    d['ci95'] = t.ppf(.975, d.n_split_replicates-1) * d.auroc_se
    return d

def descriptor_data(root, task):
    base = root / 'data/features' / task
    vals = np.load(base / 'mw_logp_rings.embeddings.npy')
    meta = pd.read_csv(base / 'mw_logp_rings.metadata.tsv', sep='\t',
                       dtype={'compound_id':str,'inchikey':str})
    labels = pd.read_csv(root/'data/tasks'/task/'np_likeness_task.tsv', sep='\t',
                         usecols=['compound_id','inchikey','is_np'],
                         dtype={'compound_id':str,'inchikey':str})
    assert vals.shape == (len(meta), 3) and np.isfinite(vals).all()
    for j,p in enumerate(PROPS):
        meta[p] = vals[:,j]
    d = meta.merge(labels,on=['compound_id','inchikey'],how='inner',validate='one_to_one')
    assert len(d)==len(meta)==len(labels)
    assert set(d.is_np)=={0,1}
    return d

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root',type=Path,default=Path('.'))
    ap.add_argument('--output-dir',type=Path,default=Path('results/figures/supplementary'))
    args=ap.parse_args(); root=args.project_root.resolve()
    out=args.output_dir if args.output_dir.is_absolute() else root/args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    base=root/'results/np_likeness'
    original=read_stats(base/'full'/STAT)
    desc=read_stats(base/'original_descriptors'/STAT)
    original=pd.concat([original.loc[original.feature.ne('mw_logp_rings')],
                        desc.loc[desc.feature.eq('mw_logp_rings')]],ignore_index=True)
    new={'chemeleon','moljepa_cls'}
    original_e6=read_stats(root/'results/e6/np_likeness/full'/STAT)
    matched_e6=read_stats(root/'results/e6/np_likeness/matched/full'/STAT)
    original=pd.concat([original, original_e6.loc[original_e6.feature.isin(new)]],ignore_index=True)
    matched=pd.concat([read_stats(base/'matched/full'/STAT), matched_e6.loc[matched_e6.feature.isin(new)]],ignore_index=True)
    expected={(f,s) for f in MODELS for s in ['random','scaffold']}
    for d in [original,matched]:
        assert len(d)==len(expected) and set(zip(d.feature,d.split_mode))==expected, 'Missing or duplicate E1 feature/split result'
    qc=json.loads((base/'matched/matching_qc.json').read_text())
    raw=[descriptor_data(root,'np_likeness'),descriptor_data(root,'np_likeness_matched')]
    assert [len(d) for d in raw]==[qc['n_original'],qc['n_matched']]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    fig=plt.figure(figsize=(10.6,9.0),layout='constrained')
    outer=fig.add_gridspec(2,1,height_ratios=[1,1.16])
    top=outer[0].subgridspec(2,3,hspace=.12)
    bottom=outer[1].subgridspec(1,2,wspace=.10)
    # Panel A: normalized step histograms and discrete ring-count probability.
    # Shared bins and y limits across original/matched; normalize by ALL molecules
    # in each class, including any outside the displayed central range.
    widths = [10., .2, 1.]
    for j,(p,lab,width) in enumerate(zip(PROPS,PROP_LABELS,widths)):
        pooled=raw[0][p].to_numpy()
        lo,hi=np.quantile(pooled,[.005,.995]); pad=max((hi-lo)*.04,.01)
        discrete=p=='ring_count'
        if discrete:
            lo=max(0,np.floor(lo))-.5; hi=np.ceil(hi)+.5
            edges=np.arange(lo,hi+.5,1.)
        else:
            lo=np.floor((lo-pad)/width)*width
            hi=np.ceil((hi+pad)/width)*width
            edges=lo+np.arange(round((hi-lo)/width)+1)*width
        panels=[]; ymax=0.
        for i,d in enumerate(raw):
            ax=fig.add_subplot(top[i,j]); panels.append(ax)
            for cls,label,color,ls in [(1,'COCONUT',COLORS[0],'-'),(0,'ZINC',COLORS[1],'--')]:
                x=d.loc[d.is_np.eq(cls),p].to_numpy()
                counts=np.histogram(x,bins=edges)[0]
                y=counts/len(x)
                if not discrete: y=y/np.diff(edges)
                ymax=max(ymax,float(y.max()))
                ax.stairs(y,edges,color=color,linestyle=ls,linewidth=1.5,label=label,baseline=None)
            ax.set_xlim(edges[0],edges[-1])
            if i==0: ax.set_title(lab,fontsize=10)
            else: ax.set_xlabel(lab)
            ylabel='Probability' if discrete else 'Density'
            if j==0: ylabel=('Original' if i==0 else 'Matched')+'\n'+ylabel
            ax.set_ylabel(ylabel)
            ax.ticklabel_format(axis='y',style='plain',useOffset=False)
            if i==0 and j==0: ax.text(-.24,1.14,'A',transform=ax.transAxes,weight='bold',fontsize=13)
            if i==0 and j==2: ax.legend(loc='upper right',frameon=False,fontsize=8)
            ax.grid(axis='y',alpha=.15)
        for ax in panels: ax.set_ylim(0,ymax*1.12)
    # Panels B/C: common model order; means and independent 95% Student-t CIs.
    order=list(MODELS); y=np.arange(len(order))
    for j,split in enumerate(['random','scaffold']):
        ax=fig.add_subplot(bottom[0,j])
        a=original.loc[original.split_mode.eq(split)].set_index('feature').loc[order]
        b=matched.loc[matched.split_mode.eq(split)].set_index('feature').loc[order]
        for d,offset,color,mark,label in [(a,-.13,COLORS[0],'o','Original'),(b,.13,COLORS[1],'s','Property-matched')]:
            ax.errorbar(d.auroc_mean,y+offset,xerr=d.ci95,fmt=mark,color=color,
                        ms=4.5,lw=1,capsize=2,label=label,zorder=3)
        ax.axvline(.5,color='.5',ls='--',lw=1)
        ax.axhline(len(order)-1.5,color='.75',lw=.7)
        ax.set(yticks=y,yticklabels=[MODELS[f] for f in order],ylim=(len(order)-.5,-.5),
               xlim=(.3,1.0),xticks=[.3,.4,.5,.6,.7,.8,.9,1.0],xlabel='Test AUROC',
               title=split.title()+' split')
        ax.tick_params(axis='y',length=0,labelleft=(j==0)); ax.grid(axis='x',alpha=.17)
        ax.text(-.08,1.03,'BC'[j],transform=ax.transAxes,weight='bold',fontsize=13)
        if j==0: ax.legend(loc='upper left',frameon=False,fontsize=8)
    stem=out/'np_likeness_e1_property_matched'
    for ext in ['png','pdf']:
        fig.savefig(stem.with_suffix('.'+ext),dpi=600 if ext=='png' else 300,bbox_inches='tight')
    plt.close(fig)
    print('Saved:',stem.with_suffix('.png'),stem.with_suffix('.pdf'))
    print('Original / matched:',qc['n_original'],qc['n_matched'])

if __name__=='__main__':
    main()
