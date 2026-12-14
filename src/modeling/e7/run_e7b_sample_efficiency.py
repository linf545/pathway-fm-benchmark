#!/usr/bin/env python3
"""E7b: paired CheMeleon frozen vs full fine-tuning sample efficiency.
Run from the FM_bench root in the existing plantfm_chemeleon_moljepa env.
No regeneration of subsets; existing E7 trainers are imported, not edited.
Default = 62-run pilot; --all-sampling-seeds = 310 runs (including pilot).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path('results/e7/sample_efficiency')
VERSION = 'e7b_paired_chemeleon_v1'
TASKS = {
    'np_likeness': dict(folder='np_likeness/label_efficiency',
        runs='np_likeness_label_efficiency_repeated_runs.tsv',
        subsets='np_likeness_label_efficiency_sample_indices.npz',
        mode='split_mode', split='base_split_seed', sample='sample_seed',
        size='requested_n_train', count='actual_n_train',
        auc='auroc', pr='auprc', ftauc='test_auroc', ftpr='test_auprc',
        id='compound_id', sizes=[3,10,30,100,300,1000],
        module='finetune_np_likeness_chemeleon', common='np_likeness_ft_common'),
    'np_classification': dict(folder='np_classification/label_efficiency',
        runs='npclassification_label_efficiency_runs.tsv',
        subsets='npclassification_label_efficiency_samples.npz',
        mode='split', split='base_split_seed', sample='sample_seed',
        size='requested_n_train', count='n_train',
        auc='auroc_ovr_macro', pr='auprc_ovr_macro',
        ftauc='test_macro_auroc', ftpr='test_macro_auprc',
        id='inchikey', sizes=[10,30,100,300,1000],
        module='finetune_npclass_20ep_chemeleon', common='npclass_ft_common'),
    'kegg': dict(folder='kegg_pathway/data_efficiency',
        runs='kegg_pathway_data_efficiency_repeated_runs.tsv',
        subsets='kegg_pathway_data_efficiency_repeated_samples.tsv',
        mode='split_mode', split='split_seed', sample='sampling_seed',
        size='requested_n_per_label', count='n_train',
        auc='macro_auroc', pr='macro_auprc',
        ftauc='test_macro_auroc', ftpr='test_macro_auprc',
        id='internal_compound_id', sizes=[4,8,16,24],
        module='finetune_kegg_chemeleon', common='kegg_ft_common'),
}
KEYS = ['task','split_mode','split_seed','sample_seed','requested_size']
METRICS = ['frozen_auroc','full_auroc','morgan_auroc','delta_auroc',
           'frozen_auprc','full_auprc','morgan_auprc','delta_auprc']


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha_ids(ids):
    return hashlib.sha256('\n'.join(sorted(map(str,ids))).encode('utf-8')).hexdigest()


def sha_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def read_tsv(path):
    require(path.is_file(),f'Missing original artifact: {path}')
    return pd.read_csv(path,sep='\t',low_memory=False)


def subset_path(spec):
    for base in (Path('results/e6'),Path('results')):
        p=base/spec['folder']/spec['subsets']
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing saved subsets: {spec['folder']}/{spec['subsets']} in results/e6 or results. Restore the original file; do not resample.")


def reference_rows(spec):
    frozen=read_tsv(Path('results/e6')/spec['folder']/spec['runs'])
    baseline=read_tsv(Path('results')/spec['folder']/spec['runs'])
    frozen=frozen[frozen.feature.eq('chemeleon')].copy()
    baseline=baseline[baseline.feature.eq('morgan_r2_2048')].copy()
    keys=[spec[k] for k in ('mode','split','sample','size')]+['eval_set']
    for frame in (frozen,baseline):
        require(len(frame)>0 and not frame.duplicated(keys).any(),f'Invalid reference rows: {spec["folder"]}')
    return frozen.set_index(keys),baseline.set_index(keys)


def condition_rows(ref,baseline,mode,split,sample,n,spec,ix):
    result={}
    for part in ('validation','test'):
        key=(mode,split,sample,n,part)
        require(key in ref.index and key in baseline.index,f'Missing frozen/Morgan condition: {key}')
        a,b=ref.loc[key],baseline.loc[key]
        for r in (a,b):
            require(int(r[spec['count']])==len(ix['train']),f'Frozen train count mismatch: {key}')
            require(int(r.n_eval)==len(ix[part]),f'Frozen evaluation count mismatch: {key}')
        if 'sample_sha256' in a.index:
            require(a.sample_sha256==b.sample_sha256,f'Frozen/Morgan sample hash mismatch: {key}')
        result[part]=(a,b)
    return result


def native_args(trainer,root):
    # Parse native E7 defaults, not this wrapper's CLI. All options remain E7 defaults.
    previous=sys.argv
    try:
        sys.argv=[str(trainer.__file__)]
        args=trainer.parse_args()
    finally:
        sys.argv=previous
    args.output_root=str(root)
    args.resume=False
    return args


def full_loader(task,y,ids,batch_size,shuffle,seed,num_workers):
    # Chemprop's convenience loader can drop a singleton last batch. Explicitly
    # retain all molecules, as the existing NP E7 trainers already do.
    from chemprop import data
    from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
    from chemprop.data.collate import collate_batch
    import torch
    points=[data.MoleculeDatapoint.from_smi(str(smi),y=target.astype(np.float32))
            for smi,target in zip(task.iloc[ids].canonical_smiles,y[ids])]
    require(all(p.mol is not None for p in points),'Invalid KEGG SMILES')
    dataset=data.MoleculeDataset(points,featurizer=SimpleMoleculeMolGraphFeaturizer())
    dataset.cache=True
    return torch.utils.data.DataLoader(dataset,batch_size=batch_size,
        shuffle=shuffle,drop_last=False,num_workers=num_workers,collate_fn=collate_batch,
        generator=torch.Generator().manual_seed(seed) if shuffle else None)


def conditions(task_name,cli):
    spec=TASKS[task_name]
    modes=['random','scaffold'] if cli.split_mode=='both' else [cli.split_mode]
    splits=list(range(2026,2031)) if task_name=='kegg' else [2026]
    if cli.split_seeds:
        require(set(cli.split_seeds)<=set(splits),f'Invalid split seeds for {task_name}')
        splits=cli.split_seeds
    samples=(list(range(5)) if task_name=='kegg' else list(range(2026,2031)))
    if not cli.all_sampling_seeds:
        samples=samples[:1]
    sizes=cli.sizes or spec['sizes']
    require(set(sizes)<=set(spec['sizes']),f'Invalid requested sizes for {task_name}: {sizes}')
    return [(m,s,p,n) for m in modes for s in splits for p in samples for n in sizes]


def prepare(task_name,cli):
    spec=TASKS[task_name]
    trainer=importlib.import_module(spec['module'])
    common=importlib.import_module(spec['common'])
    args=native_args(trainer,cli.output_root)
    if cli.checkpoint:
        args.checkpoint=cli.checkpoint
    if cli.num_workers is not None:
        args.num_workers=cli.num_workers
    if task_name!='kegg':
        common.check_args(args)
    if task_name=='np_likeness':
        task=common.load_task(args); y=task.is_np.to_numpy(dtype=np.int8)
        task_hash=sha_file(args.task_file)
    elif task_name=='np_classification':
        task,y,_,task_hash=common.load_task(args)
    else:
        task,y,labels=common.load_data(args)
        task_hash=sha_ids([sha_file(args.compound_file),sha_file(args.label_file)])
    ref,baseline=reference_rows(spec)
    source=subset_path(spec)
    if task_name=='kegg':
        manifest=read_tsv(source)
        manifest['internal_compound_id']=manifest.internal_compound_id.astype(str)
        manifest=manifest.set_index(['split_mode','split_seed','sampling_seed','requested_n_per_label'])
        mapping=pd.Series(np.arange(len(task)),index=task.internal_compound_id.astype(str))
        trainer.build_loader=full_loader
        archive=None
    else:
        archive=np.load(source,allow_pickle=False)
    split_cache={}
    jobs=[]
    try:
        for mode,seed,sample,n in conditions(task_name,cli):
            if (mode,seed) not in split_cache:
                if task_name=='np_likeness':
                    pool,path=common.load_split(task,args,mode,seed)
                    split_hash=sha_file(path)
                elif task_name=='np_classification':
                    pool,path=common.get_split(task,y,mode,seed)
                    split_hash=sha_ids(f'{part}:{sha_ids(task.iloc[ii].inchikey)}' for part,ii in pool.items())
                else:
                    pool,path=common.load_split(task,y,labels,mode,seed,args)
                    split_hash=sha_file(path)
                split_cache[mode,seed]=(pool,path,split_hash)
            pool,path,split_hash=split_cache[mode,seed]
            if task_name=='kegg':
                key=(mode,seed,sample,n)
                require(key in manifest.index,f'Missing KEGG subset {key}')
                sub=manifest.loc[[key]]
                selected=mapping.reindex(sub.internal_compound_id).to_numpy()
                require(not pd.isna(selected).any(),f'Unknown KEGG compound in {key}')
                selected=selected.astype(np.int64)
                require(np.array_equal(task.iloc[selected].inchikey.astype(str).to_numpy(),sub.inchikey.astype(str).to_numpy()),f'KEGG InChIKey mismatch {key}')
                selected=np.sort(selected)
                positive=y[selected].sum(0)
                require(np.all(positive>=n) and np.all(positive<len(selected)),f'KEGG class support failure {key}')
            else:
                key=f'{mode}_basesplit{seed}_sampleseed{sample}_n{n}'
                require(key in archive.files,f'Missing saved array {key}')
                selected=np.asarray(archive[key])
                require(np.issubdtype(selected.dtype,np.integer) and selected.ndim==1 and len(selected)==n,f'Invalid saved array {key}')
                selected=np.sort(selected.astype(np.int64))
                require(np.unique(y[selected]).size==(2 if task_name=='np_likeness' else 7),f'Missing class in subset {key}')
            require(len(selected)>0 and len(np.unique(selected))==len(selected),f'Duplicate/empty training subset {key}')
            require(np.isin(selected,pool['train']).all(),f'Subset not entirely in original training pool: {key}')
            ix={**pool,'train':selected}
            rows=condition_rows(ref,baseline,mode,seed,sample,n,spec,ix)
            sample_hash=sha_ids(task.iloc[selected][spec['id']])
            if task_name!='kegg':
                for a,b in rows.values():
                    require(a.sample_sha256==sample_hash,f'Frozen subset identity mismatch {key}')
            ids=task.iloc[selected][['inchikey',spec['id']]] if spec['id']!='inchikey' else task.iloc[selected][['inchikey']]
            a,b=rows['test']
            record=dict(task=task_name,split_mode=mode,split_seed=seed,sample_seed=sample,
                        requested_size=n,actual_n_train=len(selected),
                        n_validation=len(ix['validation']),n_test=len(ix['test']),
                        sample_sha256=sample_hash,subset_source=str(source),
                        task_sha256=task_hash,split_sha256=split_hash,
                        validation_inchikey_sha256=sha_ids(task.iloc[ix['validation']].inchikey),
                        test_inchikey_sha256=sha_ids(task.iloc[ix['test']].inchikey),
                        frozen_auroc=float(a[spec['auc']]),frozen_auprc=float(a[spec['pr']]),
                        morgan_auroc=float(b[spec['auc']]),morgan_auprc=float(b[spec['pr']]))
            jobs.append((record,ix,path,ids.copy()))
            print('SUBSET-QC PASS',task_name,mode,seed,sample,n,'actual=',len(selected),flush=True)
    finally:
        if archive is not None:
            archive.close()
    # Independently enforce the nested-subset property across requested sizes.
    prior={}
    for record,ix,_,_ in sorted(jobs,key=lambda z:tuple(z[0][k] for k in KEYS)):
        key=tuple(record[k] for k in KEYS[:-1]); now=set(ix['train'].tolist())
        require(prior.get(key,set())<=now,f'Non-nested subset sequence {key}')
        prior[key]=now
    context=(trainer,common,args,task,y,task_hash,labels if task_name=='kegg' else None)
    return context,jobs


def run_job(context,job,cli):
    import torch
    trainer,common,args,task,y,task_hash,labels=context
    record,ix,path,ids=job
    name,mode,seed,sample,n=(record[k] for k in KEYS)
    spec=TASKS[name]
    out=cli.output_root/name/mode/f'split{seed}'/f'sample{sample}'/f'n{n}'
    # Training RNG is fixed to the original split seed across nested sizes and
    # sample seeds; the data-sampling randomness is inherited from the frozen protocol.
    protocol=dict(wrapper_version=VERSION,training_seed=seed,
                  trainer_sha256=sha_file(trainer.__file__),common_sha256=sha_file(common.__file__),
                  checkpoint_sha256=cli.checkpoint_sha256,
                  keep_checkpoints=cli.keep_checkpoints,
                  native_args={k:v for k,v in vars(args).items() if k not in ('output_root','resume','data_check_only')})
    expected=json.loads(json.dumps({**record,**protocol},sort_keys=True))
    done=out/'paired_result.json'
    if out.exists():
        require(done.is_file(),f'Incomplete output {out}; inspect before rerun')
        old=json.loads(done.read_text())
        require(all(old.get(k)==v for k,v in expected.items()),f'Resume protocol mismatch: {out}')
        for file in ('predictions.npz','epoch_history.tsv','run_metadata.json','training_subset.tsv'):
            require((out/file).is_file(),f'Incomplete run {out}: {file}')
        if cli.keep_checkpoints:
            require((out/'best.pt').is_file(),f'Missing retained checkpoint {out}')
        print('RESUME SKIP',out,flush=True)
        return
    require(torch.cuda.is_available(),'CUDA required for full fine-tuning')
    out.parent.mkdir(parents=True,exist_ok=True)
    # Native trainer writes into temporary sibling; publish only completed runs.
    with tempfile.TemporaryDirectory(prefix='.e7b_tmp_',dir=out.parent) as tmp:
        stage=Path(tmp)/'run'
        if name=='kegg':
            original=trainer.output_dir
            trainer.output_dir=lambda *a,**k: stage
        else:
            original=trainer.run_path
            trainer.run_path=lambda *a,**k: stage
        try:
            if name=='np_likeness':
                trainer.train_one(args,task.canonical_smiles.tolist(),y,mode,seed,ix,path,task_hash,record['split_sha256'])
            elif name=='np_classification':
                trainer.train_one(args,task,y,task_hash,mode,seed,ix,path)
            else:
                trainer.train_one(task,y,labels,mode,seed,ix,path,args)
        finally:
            if name=='kegg':
                trainer.output_dir=original
            else:
                trainer.run_path=original
        meta=json.loads((stage/'run_metadata.json').read_text())
        require(int(meta['n_train'])==len(ix['train']),f'Native training size mismatch: {out}')
        require(int(meta['total_parameters'])==int(meta['trainable_parameters']),f'Encoder not fully trainable: {out}')
        with np.load(stage/'predictions.npz',allow_pickle=False) as pred:
            for part in ('validation','test'):
                yy=pred[f'{part}_y']; pp=pred[f'{part}_probability']
                require(np.array_equal(yy,y[ix[part]]),f'Native prediction labels/count/order differ: {part} {out}')
                require(len(pp)==len(yy) and np.isfinite(pp).all(),f'Bad predictions {part} {out}')
        ids.to_csv(stage/'training_subset.tsv',sep='\t',index=False)
        result={**expected,'full_auroc':float(meta[spec['ftauc']]),'full_auprc':float(meta[spec['ftpr']]),
                'selected_epoch':int(meta['selected_epoch']),'epochs_trained':int(meta['epochs_trained']),
                'training_seconds':float(meta['training_seconds']),
                'optimizer_steps':math.ceil(len(ix['train'])/args.batch_size)*int(meta['epochs_trained'])}
        for metric in ('auroc','auprc'):
            result[f'delta_{metric}']=result[f'full_{metric}']-result[f'frozen_{metric}']
        require(all(np.isfinite(result[k]) for k in METRICS),f'Nonfinite comparison {out}')
        if not cli.keep_checkpoints:
            (stage/'best.pt').unlink()
        (stage/'paired_result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
        stage.rename(out)
    print('PAIRED RESULT',name,mode,seed,sample,n,'delta AUROC=',result['delta_auroc'],flush=True)


def collect(cli):
    rows=[]
    for file in cli.output_root.glob('*/*/split*/sample*/n*/paired_result.json'):
        r=json.loads(file.read_text())
        require(r.get('wrapper_version')==VERSION,f'Incompatible result {file}')
        rows.append({k:v for k,v in r.items() if k!='native_args'})
    require(rows,'No completed runs found; train before plotting')
    frame=pd.DataFrame(rows).sort_values(KEYS)
    require(not frame.duplicated(KEYS).any(),'Duplicate paired conditions')
    for task,sub in frame.groupby('task'):
        require(sub.checkpoint_sha256.nunique()==1 and sub.trainer_sha256.nunique()==1 and sub.common_sha256.nunique()==1,
                f'Mixed pretrained checkpoints or trainer versions for {task}')
    frame.to_csv(cli.output_root/'e7b_paired_runs.tsv',sep='\t',index=False)
    # Match original KEGG aggregation: first average samples within each split,
    # then mean/SD across split seeds. NP tasks have one fixed split and use the
    # sampling replicates directly, not five independent test sets.
    units=[]
    for task,sub in frame.groupby('task'):
        if task=='kegg':
            sub=sub.groupby(['task','split_mode','split_seed','requested_size'],as_index=False)[METRICS+['actual_n_train']].mean()
        units.append(sub)
    unit=pd.concat(units,ignore_index=True)
    summary=unit.groupby(['task','split_mode','requested_size'])[METRICS+['actual_n_train']].agg(['mean','std','count'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary=summary.reset_index()
    counts=frame.groupby(['task','split_mode','requested_size']).size().rename('n_paired_runs').reset_index()
    summary=summary.merge(counts,on=['task','split_mode','requested_size'],validate='one_to_one')
    summary.to_csv(cli.output_root/'e7b_paired_summary.tsv',sep='\t',index=False)
    print(summary[['task','split_mode','requested_size','n_paired_runs','frozen_auroc_mean','full_auroc_mean','delta_auroc_mean']].to_string(index=False))
    return frame,summary


def plot(cli,frame,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels={'np_likeness':'NP-likeness','np_classification':'NP classification','kegg':'KEGG pathway'}
    fig,axs=plt.subplots(2,3,figsize=(10,5.6),sharey=True)
    for row,mode in enumerate(('random','scaffold')):
        for col,task in enumerate(TASKS):
            ax=axs[row,col]
            d=summary[(summary.task==task)&(summary.split_mode==mode)].sort_values('requested_size')
            if d.empty:
                ax.text(.5,.5,'Not run',ha='center',va='center',transform=ax.transAxes)
            else:
                x=d.requested_size.to_numpy(float)
                for metric,label,color,style,marker in [('morgan_auroc','Morgan r2','#777777','--','s'),('frozen_auroc','CheMeleon frozen','#3274a1','-','o'),('full_auroc','CheMeleon full FT','#d55e00','-','^')]:
                    mu=d[f'{metric}_mean'].to_numpy(float); sd=d[f'{metric}_std'].to_numpy(float)
                    ax.plot(x,mu,label=label,color=color,ls=style,marker=marker,ms=3.8,lw=1.5)
                    if np.isfinite(sd).any():
                        ax.fill_between(x,mu-sd,mu+sd,color=color,alpha=.10)
                ax.set_xscale('log')
                ax.set_xticks(x,[str(int(v)) for v in x])
            ax.set_ylim(0,1.02); ax.grid(axis='y',alpha=.2)
            for spine in ('top','right'):
                ax.spines[spine].set_visible(False)
            ax.set_title(f'{labels[task]} | {mode.capitalize()}',fontsize=11)
            ax.set_xlabel('Positive examples per label' if task=='kegg' else 'Training compounds')
            if col==0:
                ax.set_ylabel('Test AUROC')
    handles=[]; legend_labels=[]
    for ax in axs.ravel():
        handles,legend_labels=ax.get_legend_handles_labels()
        if handles: break
    fig.legend(handles,legend_labels,loc='upper center',bbox_to_anchor=(.5,.955),ncol=3,frameon=False)
    # Counts are in source data; explicitly flag incomplete/pilot designs.
    complete=True
    for task in TASKS:
        expected={(m,s,p,n) for m in ('random','scaffold') for s in (range(2026,2031) if task=='kegg' else [2026]) for p in (range(5) if task=='kegg' else range(2026,2031)) for n in TASKS[task]['sizes']}
        actual=set(map(tuple,frame.loc[frame.task.eq(task),KEYS[1:]].to_numpy()))
        complete &= actual==expected
    stem='e7b_sample_efficiency' if complete else 'e7b_sample_efficiency_pilot_or_partial'
    if not complete:
        fig.suptitle('Pilot / partial paired evaluation',fontsize=10,y=.995)
    fig.tight_layout(rect=(0,0,1,.88))
    for ext in ('png','pdf'):
        fig.savefig(cli.output_root/f'{stem}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    print('FIGURE',cli.output_root/f'{stem}.png')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['all',*TASKS],default='all')
    p.add_argument('--split-mode',choices=['both','random','scaffold'],default='both')
    p.add_argument('--split-seeds',type=int,nargs='+')
    p.add_argument('--sizes',type=int,nargs='+')
    p.add_argument('--all-sampling-seeds',action='store_true')
    p.add_argument('--output-root',type=Path,default=ROOT)
    p.add_argument('--checkpoint')
    p.add_argument('--num-workers',type=int)
    p.add_argument('--keep-checkpoints',action='store_true')
    p.add_argument('--dry-run',action='store_true',help='Verify every selected subset and frozen pair; no GPU training')
    p.add_argument('--plot-only',action='store_true',help='Summarize completed paired runs and generate comparison plot')
    cli=p.parse_args()
    require(not (cli.dry_run and cli.plot_only),'Choose --dry-run or --plot-only')
    require(cli.task!='all' or not (cli.sizes or cli.split_seeds),'Use --sizes/--split-seeds with a single task')
    for seq in (cli.sizes,cli.split_seeds):
        require(seq is None or len(set(seq))==len(seq),'Repeated CLI values')
    if cli.num_workers is not None:
        require(cli.num_workers>=0,'Invalid --num-workers')
    cli.output_root=cli.output_root.resolve()
    if cli.plot_only:
        frame,summary=collect(cli); plot(cli,frame,summary);return
    require(Path('src/modeling/e7').is_dir(),'Run from FM_bench repository root')
    sys.path.insert(0,str(Path('src/modeling/e7').resolve()))
    tasks=list(TASKS) if cli.task=='all' else [cli.task]
    print('PLANNED RUNS',sum(len(conditions(task,cli)) for task in tasks),flush=True)
    # Compute checkpoint hash once; dry-run does not need the checkpoint.
    checkpoint=Path(cli.checkpoint or Path.home()/'.chemprop/chemeleon_mp.pt').expanduser().resolve()
    if not cli.dry_run:
        require(checkpoint.is_file(),f'Missing CheMeleon checkpoint {checkpoint}')
        cli.checkpoint=str(checkpoint)
        cli.checkpoint_sha256=sha_file(checkpoint)
    for task in tasks:
        context,jobs=prepare(task,cli)
        print('PREFLIGHT PASS',task,len(jobs),'paired conditions',flush=True)
        if not cli.dry_run:
            for job in jobs:
                run_job(context,job,cli)
        del context,jobs
    print('PASS', 'preflight only' if cli.dry_run else 'requested full fine-tuning runs complete',flush=True)
    if not cli.dry_run:
        print('Run --plot-only after all GPU jobs finish to generate combined outputs.',flush=True)


if __name__=='__main__':
    main()
