#!/usr/bin/env python3
"""Publication figures for E2 and E4 from completed analysis outputs only."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t

TASKS = {'np_likeness':'NP-likeness', 'np_classification':'NP chemical classes',
         'pmn':'PMN pathway', 'kegg':'KEGG pathway'}
MODELS = {'morgan_r2_2048':'Morgan r2','morgan_r3_2048':'Morgan r3',
          'chemberta_77m_mlm':'ChemBERTa-77M','chemberta_100m_mlm':'ChemBERTa-100M',
          'molformer_c3_1_1b':'MolFormer','molclr_gcn':'MolCLR-GCN',
          'molclr_gin':'MolCLR-GIN','graphmvp_gin':'GraphMVP-GIN',
          'molebert_gin':'Mole-BERT','nafm_graph_mean':'NaFM',
          'chemeleon':'CheMeleon','moljepa_cls':'Mol-JEPA'}
SEEDS = set(range(2026,2031))
MODES = ['random','scaffold','chemical_cluster']
COLORS = ['#0072B2','#D55E00','#009E73']

def save(fig, stem, dpi):
    stem.parent.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','png']:
        f=stem.with_suffix('.'+ext)
        fig.savefig(f,dpi=dpi,bbox_inches='tight')
        print('Saved:', f)
    plt.close(fig)

def e2(root,out,dpi):
    base=root/'results/e2_similarity'
    d=pd.read_csv(base/'summary_by_seed.tsv',sep='\t')
    d=d.loc[d.reference.eq('train') & d.split_mode.isin(MODES[:2])]
    expected={(a,b,c) for a in TASKS for b in MODES[:2] for c in SEEDS}
    assert len(d)==len(expected) and set(zip(d.task,d.split_mode,d.seed))==expected
    bins=np.linspace(0,1,41)
    fig,axs=plt.subplots(2,2,figsize=(9,5.8),sharex=True,layout='constrained')
    for i,(task,name) in enumerate(TASKS.items()):
        ax=axs.flat[i]
        for mode,color,ls in zip(MODES[:2],COLORS,['-','--']):
            sub=d.loc[d.task.eq(task)&d.split_mode.eq(mode)]
            hist=[]
            for r in sub.itertuples():
                f=base/'per_compound'/f'{task}_{mode}_seed{r.seed}_train.tsv.gz'
                v=pd.read_csv(f,sep='\t',usecols=['max_tanimoto']).max_tanimoto.to_numpy()
                assert len(v)==r.n_test and np.isfinite(v).all() and ((v>=0)&(v<=1)).all(), f
                assert np.isclose(v.mean(),r.mean,atol=1e-7),f
                hist.append(np.histogram(v,bins=bins)[0]/len(v)*100)
            ax.stairs(np.mean(hist,axis=0),bins,color=color,linestyle=ls,
                      linewidth=1.6,label=mode.title(),baseline=None)
        ax.axvline(.7,color='.45',linestyle=':',linewidth=1.1,zorder=0)
        ax.set(title=name,xlim=(0,1),ylim=(0,None),xticks=np.arange(0,1.01,.2))
        if i%2==0: ax.set_ylabel('Test compounds per bin (%)')
        if i>=2: ax.set_xlabel('Maximum Tanimoto similarity')
        ax.text(-.10,1.04,'ABCD'[i],transform=ax.transAxes,fontsize=12,fontweight='bold')
        ax.grid(axis='y',alpha=.15)
    axs[0,0].legend(loc='upper left',frameon=False)
    save(fig,out/'supplementary/test_train_similarity_e2',dpi)

def e4(root,out,dpi):
    base=root/'results/e4_chemical_cluster_min5'
    d=pd.read_csv(base/'comparison_random_scaffold_cluster.tsv',sep='\t')
    expected={(a,b) for a in MODES for b in MODELS}
    assert len(d)==len(expected) and set(zip(d.split_mode,d.feature))==expected
    assert d.n_runs.eq(5).all()
    assert np.isfinite(d[['auroc_mean','auroc_sd']]).all().all() and d.auroc_sd.ge(0).all()
    q=pd.read_csv(base/'split_qc.tsv',sep='\t')
    assert len(q)==5 and set(q.seed)==SEEDS and q.threshold.eq(.7).all()
    assert q.test_to_train_max_sim.lt(.7).all() and q.validation_to_train_max_sim.lt(.7).all()
    assert q.min_val_label_positives.ge(5).all() and q.min_test_label_positives.ge(5).all()
    d['ci95']=t.ppf(.975,d.n_runs-1)*d.auroc_sd/np.sqrt(d.n_runs)
    # Common ordering by chemical-cluster mean; offsets prevent overlap.
    order=d.loc[d.split_mode.eq('chemical_cluster')].sort_values('auroc_mean',ascending=False).feature.tolist()
    y=np.arange(len(order)); fig,ax=plt.subplots(figsize=(7.5,5.6),layout='constrained')
    for mode,color,mark,off,label in zip(MODES,COLORS,['o','s','^'],[-.23,0,.23],['Random','Scaffold','Chemical cluster']):
        sub=d.loc[d.split_mode.eq(mode)].set_index('feature').loc[order]
        ax.errorbar(sub.auroc_mean,y+off,xerr=sub.ci95,fmt=mark,color=color,
                    markersize=4.5,elinewidth=1,capsize=2,label=label)
    ax.set(yticks=y,yticklabels=[MODELS[f] for f in order],ylim=(len(order)-.45,-.55),
           xlabel='Test macro-AUROC',title='KEGG pathway prediction',
           xlim=(min(.84,np.floor((d.auroc_mean-d.ci95).min()*100)/100),1.0))
    ax.grid(axis='x',alpha=.2); ax.tick_params(axis='y',length=0)
    if set(order[:2])=={'morgan_r2_2048','morgan_r3_2048'}:
        ax.axhline(1.5,color='.75',linewidth=.7)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.08),ncol=3,frameon=False)
    save(fig,out/'supplementary/kegg_chemical_cluster_e4',dpi)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path('.'))
    p.add_argument('--output-dir',type=Path,default=Path('results/figures'))
    p.add_argument('--tasks',nargs='+',choices=['e2','e4'],default=['e2','e4'])
    p.add_argument('--dpi',type=int,default=600)
    a=p.parse_args(); root=a.project_root.resolve(); out=root/a.output_dir
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    for task in a.tasks: {'e2':e2,'e4':e4}[task](root,out,a.dpi)
if __name__=='__main__': main()
