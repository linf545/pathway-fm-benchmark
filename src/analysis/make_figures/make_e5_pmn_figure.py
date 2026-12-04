#!/usr/bin/env python3
"""Plot the completed E5 PMN rare-label sensitivity analysis (no recomputation)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MODELS = {'morgan_r2_2048':'Morgan r2','morgan_r3_2048':'Morgan r3',
          'chemberta_77m_mlm':'ChemBERTa-77M','chemberta_100m_mlm':'ChemBERTa-100M',
          'molformer_c3_1_1b':'MolFormer','molclr_gcn':'MolCLR-GCN',
          'molclr_gin':'MolCLR-GIN','graphmvp_gin':'GraphMVP-GIN',
          'molebert_gin':'Mole-BERT','nafm_graph_mean':'NaFM',
          'chemeleon':'CheMeleon','moljepa_cls':'Mol-JEPA'}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path('.'))
    p.add_argument('--output-dir',type=Path,default=Path('results/figures/supplementary'))
    p.add_argument('--dpi',type=int,default=600)
    a=p.parse_args()
    root=a.project_root.resolve()
    d=pd.read_csv(root/'results/e5_pmn_rare_labels/pmn_rare_label_sensitivity.tsv',sep='\t')
    modes=['random','scaffold']; scenarios=['original','min5']
    expected={(s,f,c) for s in modes for f in MODELS for c in scenarios}
    assert len(d)==len(expected) and set(zip(d.split_mode,d.feature,d.scenario))==expected
    assert d.n_training_seeds.eq(5).all()
    assert d.n_pathways.eq(d.scenario.map({'original':17,'min5':10})).all()
    vals=d[['mean_macro_auroc','bootstrap_ci95_low','bootstrap_ci95_high']].to_numpy()
    assert np.isfinite(vals).all() and ((vals>=0)&(vals<=1)).all()
    assert (vals[:,1]<=vals[:,2]).all()
    order=d[(d.split_mode=='random')&(d.scenario=='original')].sort_values('mean_macro_auroc',ascending=False).feature.tolist()
    y=np.arange(len(order))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    fig,axs=plt.subplots(1,2,figsize=(10.2,5.7),sharey=True)
    fig.subplots_adjust(left=.19,right=.985,top=.82,bottom=.14,wspace=.09)
    colors=['#0072B2','#D55E00']; markers=['o','s']
    labels=['Original (17 labels)','At least 5 positives (10 labels)']
    for i,(ax,mode) in enumerate(zip(axs,modes)):
        for scenario,color,mark,off in zip(scenarios,colors,markers,[-.15,.15]):
            sub=d[(d.split_mode==mode)&(d.scenario==scenario)].set_index('feature').loc[order]
            m=sub.mean_macro_auroc.to_numpy()
            lo=sub.bootstrap_ci95_low.to_numpy(); hi=sub.bootstrap_ci95_high.to_numpy()
            ax.hlines(y+off,lo,hi,color=color,linewidth=1.05,zorder=2)
            ax.vlines(lo,y+off-.035,y+off+.035,color=color,linewidth=1.05)
            ax.vlines(hi,y+off-.035,y+off+.035,color=color,linewidth=1.05)
            ax.plot(m,y+off,linestyle="none",marker=mark,color=color,markersize=4.5,zorder=3)
        ax.set(yticks=y,yticklabels=[MODELS[f] for f in order],ylim=(len(order)-.45,-.55),
               title=mode.title()+' split',xlabel='Test macro-AUROC',xlim=(min(.70,np.floor(vals.min()*20)/20),1.0))
        ax.set_xticks(np.arange(.70,1.001,.05))
        ax.grid(axis='x',alpha=.20); ax.tick_params(axis='y',length=0)
        ax.text(-.025,1.04,'AB'[i],transform=ax.transAxes,fontsize=12,fontweight='bold',va='bottom')
    axs[1].tick_params(labelleft=False)
    handles=[Line2D([0],[0],marker=m,linestyle='-',color=c,markersize=5,label=l) for c,m,l in zip(colors,markers,labels)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.57,.98),ncol=2,frameon=False)
    out=root/a.output_dir; out.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf']:
        f=out/('pmn_rare_label_sensitivity_e5.'+ext)
        fig.savefig(f,dpi=a.dpi,bbox_inches='tight',pad_inches=.10)
        print('Saved:',f)
    plt.close(fig)

if __name__=='__main__': main()
