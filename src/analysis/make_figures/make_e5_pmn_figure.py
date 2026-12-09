#!/usr/bin/env python3
"""E5: combined PMN rare-label sensitivity figure from completed result tables.

Default: clean dumbbell plot of five-seed means. --with-ci also draws
bootstrap intervals in a separately named companion figure.
No predictions, models, or bootstrap samples are recomputed.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

MODELS = {'morgan_r2_2048':'Morgan r2','morgan_r3_2048':'Morgan r3',
          'chemberta_77m_mlm':'ChemBERTa-77M','chemberta_100m_mlm':'ChemBERTa-100M',
          'molformer_c3_1_1b':'MolFormer','molclr_gcn':'MolCLR-GCN',
          'molclr_gin':'MolCLR-GIN','graphmvp_gin':'GraphMVP-GIN',
          'molebert_gin':'MoleBERT-GIN','nafm_graph_mean':'NaFM',
          'chemeleon':'CheMeleon','moljepa_cls':'Mol-JEPA'}
MODES = {'random':'Random split', 'scaffold':'Scaffold split',
         'cluster':'Chemical-cluster split'}
BLUE, ORANGE = '#1676B6', '#FF7F0E'


def load(path, modes):
    d = pd.read_csv(path, sep='\t')
    d = d.rename(columns={'n_training_seeds':'n_seeds'})
    d['scenario'] = d.scenario.replace({'original':'all', 'all_evaluable':'all',
                                        'min_positive':'min5'})
    expected = {(m,f,s) for m in modes for f in MODELS for s in ['all','min5']}
    actual = set(zip(d.split_mode,d.feature,d.scenario))
    if len(d) != len(expected) or actual != expected:
        raise ValueError(f'{path}: missing={expected-actual}; unexpected={actual-expected}; rows={len(d)}')
    if not d.n_seeds.eq(5).all():
        raise ValueError(f'{path}: expected five seeds for every result')
    v = d[['mean_macro_auroc','bootstrap_ci95_low','bootstrap_ci95_high']].to_numpy()
    if not (np.isfinite(v).all() and ((v>=0)&(v<=1)).all() and (v[:,1]<=v[:,2]).all()):
        raise ValueError(f'{path}: invalid AUROC or confidence interval')
    return d


def subsets(d, mode, order):
    return [d.loc[d.split_mode.eq(mode) & d.scenario.eq(s)].set_index('feature').loc[order]
            for s in ['all','min5']]


def draw_panel(ax, d, mode, order, letter, show_labels, xmin, with_ci):
    orig, filt = subsets(d, mode, order)
    m0, m1 = [s.mean_macro_auroc.to_numpy() for s in (orig,filt)]
    y = np.arange(len(order))
    # Pearson correlation of average ranks = Spearman's rho, including ties.
    rho = pd.Series(m0).rank().corr(pd.Series(m1).rank())
    # Subtle band distinguishes the two fingerprint baselines, as in reference.
    for j, name in enumerate(order):
        if name.startswith('morgan_'):
            ax.axhspan(j-.5,j+.5,facecolor='#E9EDF0',edgecolor='none',zorder=0)
    ax.hlines(y,np.minimum(m0,m1),np.maximum(m0,m1),color='#A0A0A0',lw=1.6,zorder=3)
    if with_ci:
        # Plot percentile intervals independently of point positions, because
        # a percentile interval need not contain the observed point estimate.
        for sub, color, offset in [(orig,BLUE,-.16),(filt,ORANGE,.16)]:
            lo=sub.bootstrap_ci95_low.to_numpy(); hi=sub.bootstrap_ci95_high.to_numpy()
            ax.hlines(y+offset,lo,hi,color=color,lw=.85,alpha=.65,zorder=2)
            ax.vlines(lo,y+offset-.04,y+offset+.04,color=color,lw=.7,alpha=.65,zorder=2)
            ax.vlines(hi,y+offset-.04,y+offset+.04,color=color,lw=.7,alpha=.65,zorder=2)
    # Open blue circle and filled orange circle on exactly the same y position.
    # The open marker is slightly larger so nearly identical means remain visible.
    ax.scatter(m0,y,s=43,facecolors='white',edgecolors=BLUE,linewidths=1.45,zorder=4)
    ax.scatter(m1,y,s=31,facecolors=ORANGE,edgecolors='white',linewidths=.6,zorder=5)
    ax.set(xlim=(xmin,1.008),ylim=(len(order)-.5,-.5),yticks=y,
           yticklabels=[MODELS[f] for f in order],
           xticks=np.arange(xmin,1.0001,.05))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.tick_params(axis='y',length=0,labelleft=show_labels,pad=7)
    if show_labels:
        for lbl,f in zip(ax.get_yticklabels(),order):
            if f.startswith('morgan_'): lbl.set_fontweight('bold')
    ax.grid(axis='x',color='#D9DDE0',alpha=.60,lw=.7)
    ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_linewidth(.8)
    ax.set_title(MODES[mode],fontsize=10.5,fontweight='bold',pad=8)
    ax.text(-.025,1.065,letter,transform=ax.transAxes,fontsize=12,fontweight='bold',ha='right',va='top')
    ax.set_xlabel('Mean macro-AUROC',labelpad=3)
    print(f'{letter} {mode}: mean {m0.mean():.6f} -> {m1.mean():.6f}; rho={rho:.6f}')


def plot(temporal,pooled,order,out,dpi,with_ci=False):
    d=pd.concat([temporal,pooled],ignore_index=True)
    col='bootstrap_ci95_low' if with_ci else 'mean_macro_auroc'
    xmin=np.floor(d[col].min()*20)/20
    # Random/scaffold columns aligned across protocols. Use the unused third
    # temporal column for the shared legend instead of an empty plot.
    fig,axs=plt.subplots(2,3,figsize=(12,8.5))
    fig.subplots_adjust(left=.165,right=.982,top=.865,bottom=.085,wspace=.17,hspace=.52)
    panels=[(0,0,temporal,'random'),(0,1,temporal,'scaffold'),
            (1,0,pooled,'random'),(1,1,pooled,'scaffold'),(1,2,pooled,'cluster')]
    for i,(r,c,frame,mode) in enumerate(panels):
        draw_panel(axs[r,c],frame,mode,order,chr(65+i),c==0,xmin,with_ci)
    for r,title in enumerate(['PMN: Temporal holdout evaluation','PMN: Pooled-dataset evaluation']):
        pos=axs[r,0].get_position()
        fig.text(pos.x0,pos.y1+.073,title,fontsize=13,fontweight='bold',ha='left',va='bottom')
    legend_ax=axs[0,2]
    legend_ax.axis('off')
    handles=[Line2D([0],[0],marker='o',ls='none',mfc='white',mec=BLUE,mew=1.45,ms=7,label='All evaluable pathways'),
             Line2D([0],[0],marker='o',ls='none',mfc=ORANGE,mec='white',mew=.6,ms=6.5,label='After rare-label exclusion')]
    legend_ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(.01,.93),frameon=False,
                     fontsize=10,handletextpad=.55,labelspacing=1.05,borderaxespad=0)
    if with_ci:
        legend_ax.text(.05,.34,'Thin lines: 95% bootstrap\nconfidence intervals.',
                       transform=legend_ax.transAxes,fontsize=9.4,color='#454545',va='top',linespacing=1.45)
    suffix='_bootstrap_ci' if with_ci else ''
    for ext in ['png','pdf']:
        path=out/f'pmn_rare_label_sensitivity_e5{suffix}.{ext}'
        fig.savefig(path,dpi=dpi,facecolor='white',bbox_inches=None)
        print('Saved:',path)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=Path('.'))
    p.add_argument('--output-dir',type=Path,default=Path('results/figures/supplementary'))
    p.add_argument('--dpi',type=int,default=600)
    p.add_argument('--with-ci',action='store_true',help='Also generate a separate bootstrap CI companion figure')
    a=p.parse_args(); root=a.project_root.resolve(); out=root/a.output_dir
    temporal=load(root/'results/e5_pmn_rare_labels/pmn_rare_label_sensitivity.tsv',['random','scaffold'])
    pooled=load(root/'results/e5_pmn_combined_rare_labels/pmn_combined_rare_label_sensitivity.tsv',list(MODES))
    order=temporal.query("split_mode == 'random' and scenario == 'all'").sort_values('mean_macro_auroc',ascending=False).feature.tolist()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'pdf.fonttype':42,'ps.fonttype':42})
    out.mkdir(parents=True,exist_ok=True)
    plot(temporal,pooled,order,out,a.dpi)
    if a.with_ci:
        plot(temporal,pooled,order,out,a.dpi,True)

if __name__=='__main__':
    main()
