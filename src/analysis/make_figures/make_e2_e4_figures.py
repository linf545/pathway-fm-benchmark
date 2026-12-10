#!/usr/bin/env python3
"""Publication figures for E2 and E4 from completed analysis outputs only.

E4 produces a unified four-panel figure (PMN, then KEGG). Each panel is
ordered by its own chemical-cluster AUROC, with a shared scale and legend.
E2 includes temporal and pooled PMN similarity distributions.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t, spearmanr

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

def pooled_pmn_similarity(root):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    base = root/'results/pmn_combined_split_audit'
    q = pd.read_csv(base/'split_feasibility_summary.tsv', sep='\t')
    q = q.set_index(['split_mode', 'split_seed'])

    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048
    )
    cache = {}
    values = {}

    for mode in MODES[:2]:
        for seed in sorted(SEEDS):
            f = base/f'pmn_combined_{mode}_split_seed{seed}.tsv'
            a = pd.read_csv(f, sep='\t')

            assert a.task_compound_id.is_unique

            for smi in a.canonical_smiles.unique():
                if smi not in cache:
                    mol = Chem.MolFromSmiles(smi)
                    assert mol is not None, smi
                    cache[smi] = gen.GetFingerprint(mol)

            train = [
                cache[s] for s in
                a.loc[a.split.eq('train'), 'canonical_smiles']
            ]
            test = [
                cache[s] for s in
                a.loc[a.split.eq('test'), 'canonical_smiles']
            ]

            v = np.array([
                max(DataStructs.BulkTanimotoSimilarity(fp, train))
                for fp in test
            ])

            assert np.isclose(
                v.mean(), q.loc[(mode, seed), 'maxsim_mean'],
                atol=1e-6, rtol=0
            ), f'Similarity audit mismatch: {mode}, {seed}'

            values[(mode, seed)] = v

            print(f'Pooled PMN {mode} {seed}: '
                  f'n={len(v)}, mean={v.mean():.6f}')

    return values


def e2(root,out,dpi):
    base = root/'results/e2_similarity'
    d = pd.read_csv(base/'summary_by_seed.tsv', sep='\t')
    d = d.loc[d.reference.eq('train') &
              d.split_mode.isin(MODES[:2])]

    expected = {
        (a,b,c) for a in TASKS
        for b in MODES[:2] for c in SEEDS
    }
    assert len(d) == len(expected)
    assert set(zip(d.task,d.split_mode,d.seed)) == expected

    pooled = pooled_pmn_similarity(root)
    bins = np.linspace(0,1,41)

    panels = [
        ('np_likeness', 'NP-likeness'),
        ('np_classification', 'NP chemical classes'),
        ('kegg', 'KEGG pathway'),
        ('pmn', 'PMN pathway (temporal holdout)'),
        ('pmn_pooled', 'PMN pathway (pooled dataset)')
    ]

    fig, axs = plt.subplots(
        2, 3, figsize=(12,6.2),
        sharex=True, layout='constrained'
    )

    for i, (task, name) in enumerate(panels):
        ax = axs.flat[i]

        for mode, color, ls in zip(
            MODES[:2], COLORS, ['-', '--']
        ):
            hist = []

            if task == 'pmn_pooled':
                for seed in sorted(SEEDS):
                    v = pooled[(mode, seed)]
                    hist.append(
                        np.histogram(v,bins=bins)[0]/len(v)*100
                    )
            else:
                sub = d.loc[d.task.eq(task) &
                            d.split_mode.eq(mode)]

                for r in sub.itertuples():
                    f = base/'per_compound'/(
                        f'{task}_{mode}_seed{r.seed}_train.tsv.gz'
                    )
                    v = pd.read_csv(
                        f,sep='\t',usecols=['max_tanimoto']
                    ).max_tanimoto.to_numpy()

                    assert len(v) == r.n_test
                    assert np.isfinite(v).all()
                    assert ((v>=0)&(v<=1)).all()
                    assert np.isclose(v.mean(),r.mean,atol=1e-7)

                    hist.append(
                        np.histogram(v,bins=bins)[0]/len(v)*100
                    )

            ax.stairs(
                np.mean(hist,axis=0),bins,
                color=color,linestyle=ls,
                linewidth=1.6,label=mode.title(),
                baseline=None
            )


        ax.set(
            title=name,xlim=(0,1),ylim=(0,None),
            xticks=np.arange(0,1.01,.2)
        )

        if i%3 == 0:
            ax.set_ylabel('Test compounds per bin (%)')

        if i >= 2:
            ax.set_xlabel('Maximum Tanimoto similarity')
            ax.tick_params(axis='x',labelbottom=True)

        ax.text(
            -.10,1.04,'ABCDE'[i],
            transform=ax.transAxes,
            fontsize=12,fontweight='bold'
        )
        ax.grid(axis='y',alpha=.15)

    ymax = max(
        axs[1,0].get_ylim()[1],
        axs[1,1].get_ylim()[1]
    )

    for ax in axs[1,:2]:
        ax.set_ylim(0,ymax)

    handles, labels = axs[0,0].get_legend_handles_labels()
    axs[1,2].axis('off')
    axs[1,2].legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.62), frameon=False)

    save(fig,out/'supplementary/test_train_similarity_e2',dpi)


def checked_summary(d):
    expected={(a,b) for a in MODES for b in MODELS}
    assert len(d)==len(expected) and set(zip(d.split_mode,d.feature))==expected
    assert d.n_runs.eq(5).all()
    assert np.isfinite(d[['auroc_mean','auroc_sd']]).all().all() and d.auroc_sd.ge(0).all()
    assert d.auroc_mean.between(0,1).all()
    d=d.copy()
    d['ci95']=t.ppf(.975,d.n_runs-1)*d.auroc_sd/np.sqrt(d.n_runs)
    return d


def e4_similarity(root):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    # PMN: existing pooled-data similarity audit.
    pmn = pd.read_csv(
        root/'results/pmn_combined_split_audit/split_feasibility_summary.tsv',
        sep='\t'
    ).rename(columns={
        'split_seed':'seed',
        'maxsim_mean':'mean',
        'pct_test_maxsim_ge_threshold':'pct_ge_070'
    })
    pmn['split_mode'] = pmn.split_mode.replace(
        {'cluster':'chemical_cluster'}
    )
    pmn['dataset'] = 'PMN (pooled dataset)'

    # KEGG: existing random and scaffold similarity results.
    kegg = pd.read_csv(
        root/'results/e2_similarity/summary_by_seed.tsv', sep='\t'
    )
    kegg = kegg.loc[
        kegg.task.eq('kegg') &
        kegg.reference.eq('train') &
        kegg.split_mode.isin(MODES[:2])
    ].copy()
    kegg['dataset'] = 'KEGG'

    # KEGG chemical-cluster: calculate the missing mean
    # from the original saved split assignments.
    key = 'internal_compound_id'
    mols = pd.read_csv(
        root/'data/splits/kegg_pathway/kegg_pathway_random_split_seed2026.tsv',
        sep='\t', usecols=[key, 'canonical_smiles']
    )
    assert mols[key].is_unique
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048
    )
    fps = {
        k: gen.GetFingerprint(Chem.MolFromSmiles(smiles))
        for k, smiles in zip(mols[key], mols.canonical_smiles)
    }

    qc = pd.read_csv(
        root/'results/e4_chemical_cluster_min5/split_qc.tsv',
        sep='\t'
    ).set_index('seed')

    rows = []
    for seed in sorted(SEEDS):
        a = pd.read_csv(
            root/'data/splits/kegg_pathway_cluster_min5'/
            f'kegg_pathway_cluster_split_seed{seed}.tsv',
            sep='\t'
        )
        assert a[key].is_unique
        assert set(a[key]) == set(fps)
        train = [fps[k] for k in a.loc[a.split.eq('train'), key]]
        test = [fps[k] for k in a.loc[a.split.eq('test'), key]]
        v = np.array([
            max(DataStructs.BulkTanimotoSimilarity(fp, train))
            for fp in test
        ])

        # Validate against the original E4 audit.
        assert len(test) == qc.loc[seed, 'n_test']
        assert len(train) == qc.loc[seed, 'n_train']
        assert np.isclose(v.max(),
            qc.loc[seed, 'test_to_train_max_sim'])
        assert np.isclose(np.median(v),
            qc.loc[seed, 'test_to_train_median_max_sim'])
        assert v.max() < 0.7

        rows.append(dict(
            dataset='KEGG', split_mode='chemical_cluster',
            seed=seed, mean=v.mean(),
            pct_ge_070=100*np.mean(v >= 0.7)
        ))

    cols = ['dataset','split_mode','seed','mean','pct_ge_070']
    d = pd.concat([
        pmn[cols], kegg[cols], pd.DataFrame(rows)[cols]
    ], ignore_index=True)

    assert len(d) == 30
    assert not d.duplicated(['dataset','split_mode','seed']).any()
    assert d.groupby(['dataset','split_mode']).seed.apply(
        lambda x: set(x) == SEEDS
    ).all()
    assert d['mean'].between(0,1).all()
    return d


def plot_e4_similarity(ax, d, dataset, panel):
    for i, (mode, color, marker) in enumerate(
        zip(MODES, COLORS, ['o','s','^'])
    ):
        v = d.loc[
            d.dataset.eq(dataset) & d.split_mode.eq(mode), 'mean'
        ].to_numpy()
        ci = t.ppf(.975, len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
        ax.errorbar(
            i, v.mean(), yerr=ci, fmt=marker,
            color=color, markersize=5.5, capsize=3
        )

    ax.set(
        xticks=[0,1,2],
        xticklabels=['Random','Scaffold','Chemical cluster'],
        xlim=(-.5,2.5),
        ylabel='Mean maximum Tanimoto similarity'
    )
    ax.set_title(dataset, fontsize=10, pad=10)
    ax.text(-.015,1.075,panel,transform=ax.transAxes,
            fontsize=13,fontweight='bold',ha='right',va='bottom')
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)


def e4(root,out,dpi):
    base=root/'results/e4_chemical_cluster_min5'
    kegg=checked_summary(pd.read_csv(base/'comparison_random_scaffold_cluster.tsv',sep='\t'))
    q=pd.read_csv(base/'split_qc.tsv',sep='\t')
    assert len(q)==5 and set(q.seed)==SEEDS and q.threshold.eq(.7).all()
    assert q.test_to_train_max_sim.lt(.7).all() and q.validation_to_train_max_sim.lt(.7).all()
    assert q.min_val_label_positives.ge(5).all() and q.min_test_label_positives.ge(5).all()
    pmn=pd.read_csv(root/'results/pmn_combined/full/pmn_combined_individual_models_main_statistics.tsv',sep='\t')
    pmn=pmn.loc[pmn.eval_set.eq('test') & pmn.feature.isin(MODELS)].copy()
    pmn['split_mode']=pmn.split_mode.replace({'cluster':'chemical_cluster'})
    pmn=checked_summary(pmn.rename(columns={'macro_auroc_mean':'auroc_mean','macro_auroc_sd':'auroc_sd','n_split_replicates':'n_runs'}))
    q=pd.read_csv(root/'results/pmn_combined_split_audit/split_feasibility_summary.tsv',sep='\t')
    q=q.loc[q.split_mode.eq('cluster')]
    assert len(q)==5 and set(q.split_seed)==SEEDS
    assert q.maxsim_max.lt(.7).all() and q.pct_test_maxsim_ge_threshold.eq(0).all()
    assert q.n_test_labels_auroc_evaluable.eq(18).all()
    assert q[['group_overlap_train_validation','group_overlap_train_test','group_overlap_validation_test']].eq(0).all().all()
    # Use each task's cluster-split ranking, as in the approved individual plots.
    # The x-axis, uncertainty calculation, symbols, and layout are identical.
    all_d=pd.concat([pmn.assign(dataset='PMN (pooled dataset)'),
                     kegg.assign(dataset='KEGG')],ignore_index=True)
    xmin=min(.84,np.floor((all_d.auroc_mean-all_d.ci95).min()*100)/100)
    xmax=max(1.,np.ceil((all_d.auroc_mean+all_d.ci95).max()*100)/100)
    similarity = e4_similarity(root)
    fig,axs=plt.subplots(
        2,2,figsize=(10.8,8.0),
        gridspec_kw={'height_ratios':[1,2.3]}
    )
    fig.subplots_adjust(
        left=.145,right=.985,bottom=.075,top=.88,
        wspace=.55,hspace=.55
    )
    plot_e4_similarity(axs[0,0],similarity,'PMN (pooled dataset)','A')
    plot_e4_similarity(axs[0,1],similarity,'KEGG','B')
    ymin = min(axs[0,0].get_ylim()[0],axs[0,1].get_ylim()[0])
    ymax = max(axs[0,0].get_ylim()[1],axs[0,1].get_ylim()[1])
    for ax in axs[0]:
        ax.set_ylim(ymin,ymax)
    axs[0,1].set_ylabel('')

    sim_source=out/'source_data/chemical_cluster_e4_similarity.tsv'
    sim_source.parent.mkdir(parents=True,exist_ok=True)
    similarity.to_csv(sim_source, sep=chr(9), index=False)

    print(similarity.groupby(['dataset','split_mode'])['mean']
          .agg(['mean','std']).to_string())
    y=np.arange(len(MODELS))
    source_frames=[]
    for ax,d,title,panel,dataset in [
        (axs[1,0],pmn,'PMN pathway prediction (pooled dataset)','C','PMN (pooled dataset)'),
        (axs[1,1],kegg,'KEGG pathway prediction','D','KEGG')]:
        order=d.loc[d.split_mode.eq('chemical_cluster')].sort_values(
            'auroc_mean',ascending=False).feature.tolist()
        for mode,color,mark,off,label in zip(MODES,COLORS,['o','s','^'],
                                            [-.23,0,.23],['Random','Scaffold','Chemical cluster']):
            sub=d.loc[d.split_mode.eq(mode)].set_index('feature').loc[order]
            ax.errorbar(sub.auroc_mean,y+off,xerr=sub.ci95,fmt=mark,color=color,
                        markersize=4.5,elinewidth=1,capsize=2,label=label)
        ax.set(yticks=y,yticklabels=[MODELS[f] for f in order],
               ylim=(len(order)-.45,-.55),xlabel='Test macro-AUROC',xlim=(xmin,xmax))
        ax.set_title(title,fontsize=10,pad=10)
        ax.text(-.015,1.075,panel,transform=ax.transAxes,fontsize=13,
                fontweight='bold',ha='right',va='bottom')
        ax.grid(axis='x',alpha=.2); ax.tick_params(axis='y',length=0)
        ax.set_axisbelow(True)
        ranks={f:i+1 for i,f in enumerate(order)}
        source_frames.append(d.assign(dataset=dataset,panel=panel,
                                      plot_order=d.feature.map(ranks)))
        p=d.pivot(index='feature',columns='split_mode',values='auroc_mean')
        print(f'{title}: scaffold vs cluster Spearman rho = {spearmanr(p.scaffold,p.chemical_cluster).statistic:.6f}')
    handles,labels=axs[1,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.56,.985),
               ncol=3,frameon=False,columnspacing=2.5,handletextpad=.5)
    save(fig,out/'supplementary/pmn_kegg_chemical_cluster_panels_AB',dpi)
    source=out/'source_data/chemical_cluster_e4_source_data.tsv'
    source.parent.mkdir(parents=True,exist_ok=True)
    pd.concat(source_frames,ignore_index=True)[
        ['dataset','panel','plot_order','feature','split_mode','auroc_mean','auroc_sd','n_runs','ci95']
    ].to_csv(source,sep='\t',index=False)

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
