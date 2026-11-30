#!/usr/bin/env python3
"""E8: controlled continued CheMeleon pretraining, COCONUT vs PubChem.
Run from FM_bench. No network access or modification of existing E6 outputs.
The driver uses the existing Chemprop/Molfeat environment for pretraining and
plantfm_data for the original downstream evaluators.
"""
from __future__ import annotations
import argparse, copy, gc, hashlib, importlib.util, json, math, os, re, shutil, subprocess, sys, time
from collections import Counter
from importlib.metadata import version as package_version
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for _k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
 os.environ[_k]='1'
os.environ['LOKY_MAX_CPU_COUNT']='8'
import numpy as np
import pandas as pd

ROOT=Path.cwd(); VINA=Path('/private/vina'); DATA=ROOT/'data/e8'; PREP=DATA/'pretraining'; RES=ROOT/'results/e8'
BASE=VINA/'model_repos/CheMeleon/chemeleon_mp.pt'
COCONUT=VINA/'Data/coconut2/coconut_csv-03-2026.csv'
PUBCHEM=VINA/'Data/pubchem/pubchem-10m.txt'
ORIGINAL=VINA/'Data/pubchem/chemeleon_original_pubchem_1MM.smiles'
E6_FEATURES=ROOT/'data/features/bao_plant_pathway/full'; E6_RESULTS=ROOT/'results/e6'
DATA_PY=VINA/'conda_envs/plantfm_data/bin/python'
CORPORA=('coconut','pubchem'); SEEDS=(8301,8302,8303); SPLITS=tuple(range(2026,2031))
N=100000; NTRAIN=90000; POOL_N=150000; SAMPLE_SEED=8300; SPLIT_SEED=8310
MAX_EPOCHS=30; MIN_EPOCHS=5; PATIENCE=3; LR0=1e-5; LRMAX=1e-4; LRF=1e-5
MASK_DROP=.30; ROW_MIN=.50; COL_MIN=.05; MAX_ATOMS=150; CPU_WORKERS=int(os.getenv('E8_CPU_WORKERS','6'))
BATCHES=(64,128,256,512,1024,2048); MEM_FRACTION=.85
TASKS={
 'kegg_pathway':('src/modeling/kegg_pathway/run_kegg_pathway_full_ensemble.py','kegg_pathway_full_ensemble','split_mode','test','macro_auroc','macro_auprc'),
 'pmn_secondary_pathway':('src/modeling/pmn_secondary_pathway/run_pmn_secondary_pathway_full_ensemble.py','pmn_secondary_pathway_full_ensemble','split_mode','bao_B_external_test','macro_auroc','macro_auprc'),
 'np_classification':('src/modeling/np_classification/run_npclassification_full.py','npclassification','split','test','auroc_ovr_macro','auprc_ovr_macro')}
BENCH_FILES=(ROOT/'data/tasks/np_likeness/np_likeness_task.tsv',ROOT/'data/tasks/np_classification/npclassifier_label_task.tsv',ROOT/'data/tasks/bao_plant_pathway/bao_plant_pathway_task.tsv',ROOT/'data/processed_bao/C_kegg/compounds_master.tsv')
KEY_RE=re.compile(r'^[A-Z]{14}$')


def log(*a): print(*a,flush=True)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
 return h.hexdigest()
def jwrite(p,x):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(x,indent=2,allow_nan=False,default=str)+'\n'); t.replace(p)
def jread(p): return json.loads(Path(p).read_text())
def tsv(p,x):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp'); x.to_csv(t,sep='\t',index=False); t.replace(p)
def npwrite(p,x):
 p=Path(p); t=p.with_suffix(p.suffix+'.tmp');
 with open(t,'wb') as f: np.save(f,x,allow_pickle=False)
 t.replace(p)
def key(s):
 k=str(s).split('-')[0]; return k if KEY_RE.fullmatch(k) else None
def rdinit():
 from rdkit import RDLogger
 RDLogger.DisableLog('rdApp.*')
def canon(s):
 from rdkit import Chem
 try:
  m=Chem.MolFromSmiles(str(s).strip());
  if m is None or m.GetNumAtoms()==0: return None
  k=key(Chem.MolToInchiKey(m));
  if not k: return None
  # For exclusions, the full molecule and individual fragments are represented.
  ks={k}
  if len(Chem.GetMolFrags(m))>1:
   for f in Chem.GetMolFrags(m,asMols=True):
    fk=key(Chem.MolToInchiKey(f));
    if fk: ks.add(fk)
   return (None,k,tuple(sorted(ks)),0,0)
  return (Chem.MolToSmiles(m,isomericSmiles=True),k,tuple(sorted(ks)),m.GetNumAtoms(),m.GetNumBonds())
 except Exception: return None

def read_keys(p):
 df=pd.read_csv(p,sep='\t',usecols=lambda c:c in ('inchikey','canonical_smiles'),dtype=str,keep_default_na=False)
 if 'inchikey' not in df: raise ValueError(f'No inchikey: {p}')
 ks={k for s in df.inchikey if (k:=key(s))}
 needs=~df.inchikey.map(lambda s:key(s) is not None)
 if 'canonical_smiles' in df: needs |= df.canonical_smiles.str.contains('.',regex=False)
 bad=df[needs]
 if len(bad) and 'canonical_smiles' not in bad: raise ValueError(f'Missing structures in {p}')
 for s in bad.get('canonical_smiles',[]):
  q=canon(s)
  if not q: raise ValueError(f'Could not recover connectivity in {p}: {s}')
  ks.update(q[2])
 return ks

def benchmark_exclusion():
 ks=set(); counts={}
 for p in BENCH_FILES:
  z=read_keys(p); ks.update(z); counts[str(p.relative_to(ROOT))]=len(z)
 # Read actual pair tables, not only successful embedding metadata.
 pairfiles=sorted((ROOT/'data/tasks/plantcyc_reaction_neighbor').glob('plantcyc_reaction_neighbor_*_seed*.tsv'))
 if not pairfiles: raise FileNotFoundError('Missing PlantCyc repeated task tables')
 pairsmiles=set()
 for p in pairfiles:
  d=pd.read_csv(p,sep='\t',usecols=['substrate_smiles','product_smiles'],dtype=str)
  pairsmiles.update(d.substrate_smiles.dropna()); pairsmiles.update(d.product_smiles.dropna())
 with ProcessPoolExecutor(max_workers=CPU_WORKERS,initializer=rdinit) as ex:
  pc=set()
  for q in ex.map(canon,sorted(pairsmiles),chunksize=128):
   if q: pc.update(q[2])
   else: raise ValueError('Unparseable molecule in processed PlantCyc task')
 ks.update(pc); counts['PlantCyc']=len(pc)
 return ks,counts,pairfiles

def original_keys():
 p=PREP/'original_connectivity.txt'; m=PREP/'original_connectivity.json'; h=sha(ORIGINAL)
 if p.exists() and m.exists() and jread(m).get('source_sha256')==h:
  return set(p.read_text().splitlines()),jread(m)
 keys=set(); bad=0; n=0
 with open(ORIGINAL) as f, ProcessPoolExecutor(max_workers=CPU_WORKERS,initializer=rdinit) as ex:
  # Bound submitted work on Python 3.11.
  while True:
   from itertools import islice
   ss=list(islice(f,20000))
   if not ss: break
   for q in ex.map(canon,ss,chunksize=128):
    n+=1
    if q: keys.update(q[2])
    else: bad+=1
   if n%100000==0: log('Original corpus keys:',n,'invalid:',bad)
 if n==0 or bad/n>.02: raise RuntimeError(f'Original corpus incomplete or excessive parse failure: {n}, {bad}')
 p.write_text('\n'.join(sorted(keys))+'\n'); a={'source_sha256':h,'rows':n,'invalid':bad,'connectivity_keys':len(keys)}; jwrite(m,a)
 return keys,a

def select_candidates(name,excluded,coconut_keys):
 p=PREP/f'{name}_candidates.tsv'; report=PREP/f'{name}_candidate_qc.json'
 if p.exists() and report.exists(): return pd.read_csv(p,sep='\t'),jread(report)
 rng=np.random.default_rng(SAMPLE_SEED); qc=Counter(); rows=[]; seen=set()
 if name=='coconut':
  d=pd.read_csv(COCONUT,usecols=['canonical_smiles','standard_inchi_key'],dtype=str,keep_default_na=False)
  ss=d.canonical_smiles.to_numpy(); order=rng.permutation(len(ss)); get=lambda i:ss[i]
 else:
  # Random order of all 10M rows; no sequential-first-N sampling bias.
  ss=PUBCHEM.read_text().splitlines()
  if len(ss)!=10000000: raise ValueError(f'Expected 10M PubChem rows; got {len(ss)}')
  order=rng.permutation(len(ss)); get=lambda i:ss[i]
 with ProcessPoolExecutor(max_workers=CPU_WORKERS,initializer=rdinit) as ex:
  for start in range(0,len(order),10000):
   chunk=order[start:start+10000]; strings=[get(int(i)) for i in chunk]
   for idx,q in zip(chunk,ex.map(canon,strings,chunksize=128)):
    qc['examined']+=1
    if not q: qc['invalid']+=1; continue
    s,k,ks,atoms,bonds=q
    if not s or bonds<1 or atoms>MAX_ATOMS: qc['graph_filter']+=1; continue
    if set(ks)&excluded: qc['benchmark_or_original_overlap']+=1; continue
    if name=='pubchem' and k in coconut_keys: qc['known_coconut_overlap']+=1; continue
    if k in seen: qc['duplicate_connectivity']+=1; continue
    seen.add(k); rows.append((s,k,atoms,bonds,int(idx)))
    if len(rows)>=POOL_N: break
   if len(rows)>=POOL_N: break
   if start%50000==0: log(name,'candidate scan:',qc['examined'],'eligible:',len(rows))
 if len(rows)<N: raise RuntimeError(f'{name}: only {len(rows)} eligible molecules; cannot make {N}')
 df=pd.DataFrame(rows,columns=['smiles','connectivity','atoms','bonds','source_row']); qc['eligible_candidates']=len(df)
 tsv(p,df); jwrite(report,dict(qc)); return df,dict(qc)

_CALC=None

def desc_init():
 global _CALC
 rdinit()
 from mordred import Calculator,descriptors
 _CALC=Calculator(descriptors,ignore_3D=True)
 _CALC.config(timeout=1)

def desc_one(s):
 from rdkit import Chem
 a=np.full(len(_CALC.descriptors),np.nan,np.float32)
 try:
  m=Chem.MolFromSmiles(s); m.SetProp('_Name',''); r=_CALC(m)
  for i,v in enumerate(r):
   try:
    f=float(v)
    if np.isfinite(f) and abs(f)<=np.finfo(np.float32).max: a[i]=f
   except (ValueError,TypeError,OverflowError): pass
 except Exception: pass
 return a

def make_raw(name,df,ncols):
 folder=PREP/name; folder.mkdir(exist_ok=True); blocks=folder/'descriptor_chunks'; blocks.mkdir(exist_ok=True)
 kept=[]; ys=[]; rejected=0; chunk_size=2000
 with ProcessPoolExecutor(max_workers=CPU_WORKERS,initializer=desc_init) as ex:
  for lo in range(0,len(df),chunk_size):
   hi=min(lo+chunk_size,len(df)); p=blocks/f'{lo:06d}.npy'
   if p.exists(): a=np.load(p,allow_pickle=False)
   else:
    a=np.stack(list(ex.map(desc_one,df.smiles.iloc[lo:hi],chunksize=16)))
    if a.shape!=(hi-lo,ncols): raise RuntimeError('Descriptor shape mismatch')
    npwrite(p,a)
   if a.shape!=(hi-lo,ncols): raise RuntimeError(f'Invalid descriptor cache: {p}')
   ok=np.isfinite(a).mean(axis=1)>=ROW_MIN
   rejected+=int((~ok).sum()); ids=np.flatnonzero(ok); kept.extend((lo+ids).tolist()); ys.append(a[ids]);
   log(name,'descriptor rows processed',hi,'accepted',len(kept),'rejected',rejected)
   if len(kept)>=N: break
 if len(kept)<N: raise RuntimeError(f'{name}: insufficient descriptor-valid molecules ({len(kept)}).')
 f=df.iloc[kept[:N]].reset_index(drop=True); a=np.concatenate(ys,axis=0)[:N]
 order=np.random.default_rng(SPLIT_SEED).permutation(N); f=f.iloc[order].reset_index(drop=True); a=a[order]; f['partition']=np.where(np.arange(N)<NTRAIN,'train','validation')
 tsv(folder/'molecules.tsv',f); npwrite(folder/'raw.npy',a); return f,a,{'descriptor_rejected_in_processed_pool':rejected,'rows':N,'train':NTRAIN,'validation':N-NTRAIN}

def prepare():
 PREP.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True); rdinit()
 for p in [COCONUT,PUBCHEM,ORIGINAL,BASE,*BENCH_FILES]:
  if not p.is_file(): raise FileNotFoundError(p)
 bkeys,bc,pairs=benchmark_exclusion(); src={str(p):sha(p) for p in [COCONUT,PUBCHEM,ORIGINAL,BASE,*BENCH_FILES,*pairs]}
 signature={'sources':src,'n':N,'ntrain':NTRAIN,'pool_n':POOL_N,'sample_seed':SAMPLE_SEED,'split_seed':SPLIT_SEED,'max_atoms':MAX_ATOMS,'row_min':ROW_MIN,'col_min':COL_MIN,'prep_protocol_version':1,'rdkit':package_version('rdkit'),'mordredcommunity':package_version('mordredcommunity'),'numpy':np.__version__}
 manifest=PREP/'input_manifest.json'
 if manifest.exists() and jread(manifest)!=signature: raise RuntimeError('E8 inputs or settings changed; move data/e8/pretraining aside before rerunning.')
 jwrite(manifest,signature); jwrite(RES/'pretraining_input_manifest.json',signature)
 if (PREP/'READY.json').exists():
  ready=jread(PREP/'READY.json')
  for name in CORPORA:
   for f in ('molecules.tsv','targets.npy'):
    p=PREP/name/f
    if sha(p)!=ready['prepared_hashes'][str(p.relative_to(PREP))]: raise RuntimeError(f'Prepared file changed: {p}')
  log('E8 preparation already complete'); return
 orig,oq=original_keys(); excluded=bkeys|orig
 cdf=pd.read_csv(COCONUT,usecols=['canonical_smiles','standard_inchi_key'],dtype=str,keep_default_na=False)
 ck={k for s in cdf.standard_inchi_key if (k:=key(s))}
 # Recover absent InChIKeys; supplied standard keys already cover the normal case.
 missing=cdf[~cdf.standard_inchi_key.map(lambda s:key(s) is not None) | cdf.canonical_smiles.str.contains('.',regex=False)]
 with ProcessPoolExecutor(max_workers=CPU_WORKERS,initializer=rdinit) as ex:
  for q in ex.map(canon,missing.canonical_smiles,chunksize=128):
   if q: ck.update(q[2])
 del cdf,missing
 c,qc1=select_candidates('coconut',excluded,ck); ck.update(c.connectivity)
 p,qc2=select_candidates('pubchem',excluded,ck)
 desc_init(); names=[str(x) for x in _CALC.descriptors]
 for s in ['CCO','c1ccccc1','CC(=O)Oc1ccccc1C(=O)O']:
  a=desc_one(s)
  if np.isfinite(a).mean()<ROW_MIN: raise RuntimeError('Mordred smoke test failed; check installed mordred-community/numpy compatibility.')
 raw={}; meta={}; qcs={}
 for name,df in [('coconut',c),('pubchem',p)]:
  meta[name],raw[name],qcs[name]=make_raw(name,df,len(names))
 ks={n:set(meta[n].connectivity) for n in CORPORA}
 assert all(len(ks[n])==N and not ks[n]&excluded for n in CORPORA)
 assert not ks['coconut']&ks['pubchem'] and not ks['pubchem']&ck
 # Fit descriptor selection, normalization and winsorization on pooled TRAINING only.
 x,y=(raw[n][:NTRAIN] for n in CORPORA)
 good=(np.isfinite(x).mean(axis=0)>=COL_MIN)&(np.isfinite(y).mean(axis=0)>=COL_MIN)
 # Chunked per-column sums and variances in float64.
 count=np.zeros(len(names),np.int64); total=np.zeros(len(names)); squares=np.zeros(len(names))
 for mat in (x,y):
  for lo in range(0,len(mat),2000):
   b=mat[lo:lo+2000].astype(np.float64); ok=np.isfinite(b); b=np.where(ok,b,0); count+=ok.sum(0); total+=b.sum(0); squares+=(b*b).sum(0)
 mean=np.divide(total,count,out=np.zeros_like(total),where=count>0); var=np.divide(squares,count,out=np.zeros_like(total),where=count>0)-mean**2
 good &= np.isfinite(var)&(var>1e-12)
 if good.sum()<100: raise RuntimeError('Too few shared usable Mordred descriptors')
 std=np.sqrt(var[good]); selected=np.array(names)[good]
 tsv(PREP/'descriptor_scaling.tsv',pd.DataFrame({'descriptor':selected,'mean':mean[good],'std':std,'n_train_finite':count[good]}))
 property_rows=[]
 for name in CORPORA:
  a=raw[name]; z=np.empty((N,len(selected)),np.float32)
  for lo in range(0,N,2000):
   b=(a[lo:lo+2000,good].astype(np.float64)-mean[good])/std; b[~np.isfinite(b)]=np.nan; z[lo:lo+len(b)]=np.clip(b,-6,6).astype(np.float32)
  if np.any(np.isfinite(z).sum(1)==0): raise RuntimeError(f'{name}: molecule without valid target after feature selection')
  npwrite(PREP/name/'targets.npy',z)
  qcs[name].update({'finite_target_fraction':float(np.isfinite(z).mean()),'n_descriptors':len(selected)})
  for part in ['train','validation']:
   v=meta[name][meta[name].partition==part]
   for field in ['atoms','bonds']:
    property_rows.append(dict(corpus=name,partition=part,property=field,mean=float(v[field].mean()),median=float(v[field].median()),min=int(v[field].min()),max=int(v[field].max())))
   for prop in ['MW','SLogP','nRing']:
    if prop in names:
     j=names.index(prop); vv=a[v.index,j]; vv=vv[np.isfinite(vv)]
     if len(vv): property_rows.append(dict(corpus=name,partition=part,property=prop,mean=float(vv.mean()),median=float(np.median(vv)),min=float(vv.min()),max=float(vv.max())))
 tsv(RES/'pretraining_corpus_properties.tsv',pd.DataFrame(property_rows))
 qc={'benchmark_exclusion_keys':len(bkeys),'benchmark_counts':bc,'original_corpus':oq,'known_coconut_keys':len(ck),'candidates':{'coconut':qc1,'pubchem':qc2},'prepared':qcs,'new_corpus_overlap':0,'downstream_overlap':0,'original_overlap':0,'descriptor_count':int(good.sum()),'prepared_hashes':{str((PREP/n/f).relative_to(PREP)):sha(PREP/n/f) for n in CORPORA for f in ('molecules.tsv','targets.npy')}}
 jwrite(RES/'pretraining_data_qc.json',qc); jwrite(PREP/'READY.json',qc); log('PREP PASS',qcs)


def torch_setup():
 import torch
 torch.set_num_threads(1); torch.set_num_interop_threads(1)
 if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
 if torch.cuda.device_count()!=1: raise RuntimeError('Expose exactly one GPU per worker')
 if not torch.cuda.is_bf16_supported(): raise RuntimeError('BF16 unavailable')
 torch.set_float32_matmul_precision('high')
 free,total=torch.cuda.mem_get_info(); budget=int(free*MEM_FRACTION); torch.cuda.set_per_process_memory_fraction(budget/total,0)
 return torch,budget

def load_encoder(torch):
 from chemprop.nn import BondMessagePassing
 from molfeat.trans.pretrained import CheMeleonTransformer
 tr=CheMeleonTransformer(checkpoint_path=BASE,download_url=None,device='cpu')
 if not tr._checkpoint_is_valid(BASE): raise RuntimeError('Persistent checkpoint fails official Molfeat checksum')
 ck=torch.load(BASE,map_location='cpu',weights_only=True); h=dict(ck['hyper_parameters'])
 expected={'d_v':72,'d_e':14,'d_h':2048,'depth':6,'activation':'relu','undirected':False}
 if any(h.get(k)!=v for k,v in expected.items()): raise RuntimeError(f'Unexpected original architecture {h}')
 enc=BondMessagePassing(**h); enc.load_state_dict(ck['state_dict'],strict=True)
 return enc,h

def model(torch,nt,seed):
 torch.manual_seed(seed); enc,h=load_encoder(torch)
 # Released checkpoint provides message-passing weights, not descriptor head.
 class Net(torch.nn.Module):
  def __init__(self):
   super().__init__(); self.encoder=enc; self.head=torch.nn.Sequential(torch.nn.Linear(2048,2048),torch.nn.LeakyReLU(),torch.nn.Linear(2048,nt))
  def forward(self,g):
   a=self.encoder(g).float(); out=torch.zeros((len(g),a.shape[1]),device=a.device,dtype=a.dtype); out.index_add_(0,g.batch,a)
   counts=torch.bincount(g.batch,minlength=len(g)).clamp_min(1).to(a.dtype); return self.head(out/counts[:,None])
 return Net().cuda(),h

def graph_list(smiles):
 from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
 from rdkit import Chem
 f=SimpleMoleculeMolGraphFeaturizer(); assert (f.atom_fdim,f.bond_fdim)==(72,14)
 out=[]
 for s in smiles:
  m=Chem.MolFromSmiles(str(s))
  if m is None: raise RuntimeError(f'Invalid prepared SMILES: {s}')
  out.append(f(m))
 return out

def pack(graphs,y,ids):
 import torch
 from chemprop.data import BatchMolGraph
 return BatchMolGraph([graphs[i] for i in ids]),torch.from_numpy(np.asarray(y[ids],dtype=np.float32))

def to_gpu(g,y):
 # copy wrapper, never mutate cached CPU tensors.
 q=copy.copy(g)
 for a in ('V','E','edge_index','rev_edge_index','batch'):
  setattr(q,a,getattr(g,a).to('cuda',non_blocking=True))
 return q,y.to('cuda',non_blocking=True)

def bytes_batch(g,y):
 return sum(getattr(g,k).numel()*getattr(g,k).element_size() for k in ('V','E','edge_index','rev_edge_index','batch'))+y.numel()*y.element_size()

def loss_stats(torch,net,g,y,training):
 with torch.autocast('cuda',dtype=torch.bfloat16,enabled=training): pred=net(g)
 mask=torch.isfinite(y)
 if training: mask=mask&(torch.rand_like(y)>MASK_DROP)
 target=torch.nan_to_num(y,nan=0.0); error=(pred.float()-target).square(); s=(error*mask).sum(); n=mask.sum()
 return s,n

def optimize(torch,net,opt,g,y):
 opt.zero_grad(set_to_none=True); s,n=loss_stats(torch,net,g,y,True); loss=s/n.clamp_min(1); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),5.0); opt.step(); return s.detach(),n.detach()

def prep_read(name):
 if not (PREP/'READY.json').exists(): raise RuntimeError('Run prepare first')
 return pd.read_csv(PREP/name/'molecules.tsv',sep='\t'),np.load(PREP/name/'targets.npy',mmap_mode='r')

def profile(name):
 torch,budget=torch_setup(); rdinit(); d,y=prep_read(name); rates=[]
 # Profile largest actual graphs as a memory stress test, and random typical graphs for rate.
 cost=d.atoms.to_numpy()*72+d.bonds.to_numpy()*2*2048; top=np.argsort(cost)[-max(BATCHES):][::-1]; rng=np.random.default_rng(8377); typ=rng.choice(NTRAIN,size=max(BATCHES)*5,replace=False)
 unique=np.unique(np.concatenate([top,typ])); gg=graph_list(d.smiles.iloc[unique]); index={i:j for j,i in enumerate(unique)}; yy=np.asarray(y[unique]); nt=y.shape[1]
 # Conservative estimate of resident GPU data cache, including allocator overhead.
 cache=int((d.atoms.sum()*(72*4+8)+2*d.bonds.sum()*(14*4+24)+y.size*4)*1.3)
 for bs in BATCHES:
  net=opt=g=t=None; entry={'batch_size':bs,'memory_budget_bytes':budget,'estimated_cache_bytes':cache,'ok':False}
  if math.ceil(NTRAIN/bs)<40: continue
  try:
   gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); net,_=model(torch,nt,8301); opt=torch.optim.AdamW(net.parameters(),lr=LRMAX,weight_decay=1e-5)
   ids=[index[int(i)] for i in top[:bs]]; g,t=to_gpu(*pack(gg,yy,ids)); optimize(torch,net,opt,g,t)
   with torch.no_grad(): loss_stats(torch,net,g,t,False)
   torch.cuda.synchronize(); del g,t; g=t=None
   # Five representative batches, repeated twice, timed excluding graph construction.
   batches=[pack(gg,yy,[index[int(i)] for i in typ[k*bs:(k+1)*bs]]) for k in range(5)]
   torch.cuda.synchronize(); start=time.perf_counter()
   for _ in range(2):
    for bg,by in batches:
     g,t=to_gpu(bg,by); optimize(torch,net,opt,g,t); del g,t; g=t=None
   torch.cuda.synchronize(); elapsed=time.perf_counter()-start
   peak=torch.cuda.max_memory_reserved(); entry.update({'peak_reserved_bytes':int(peak),'molecules_per_second':float(10*bs/elapsed),'ok':bool(peak<budget*.93),'gpu_cache_safe':bool(peak+cache<budget*.90)})
  except torch.cuda.OutOfMemoryError: entry['error']='CUDA OOM'
  finally:
   del net,opt,g,t; gc.collect(); torch.cuda.empty_cache()
  rates.append(entry); log(name,'PROFILE',entry)
  if not entry['ok'] and entry.get('error')=='CUDA OOM': break
 jwrite(RES/f'profile_{name}.json',rates)

def choose_batch():
 a={n:{r['batch_size']:r for r in jread(RES/f'profile_{n}.json') if r['ok']} for n in CORPORA}; common=set(a['coconut'])&set(a['pubchem'])
 if not common: raise RuntimeError('No common memory-safe batch size')
 # Throughput is a systems setting, not a scientific performance comparison.
 bs=max(common,key=lambda k:(min(a[n][k]['molecules_per_second'] for n in CORPORA),-k))
 result={'batch_size':bs,'gpu_cache':{n:a[n][bs]['gpu_cache_safe'] for n in CORPORA},'profiles':{n:a[n][bs] for n in CORPORA}}
 jwrite(RES/'batch_selection.json',result); log('Selected common batch size:',result); return result

def save_torch(torch,p,obj):
 p=Path(p); t=p.with_suffix(p.suffix+'.tmp'); torch.save(obj,t); t.replace(p)

def model_dir(name,seed): return DATA/'models'/name/f'seed{seed}'
def feature_dir(name,seed): return ROOT/'data/features/e8'/name/f'seed{seed}'

def lr_at(ep,step,steps):
 progress=(step+1)/steps
 if ep==1: return LR0+(LRMAX-LR0)*progress
 return LRMAX*(LRF/LRMAX)**min(1,((ep-2)+progress)/(MAX_EPOCHS-1))

def train(name):
 if all((model_dir(name,seed)/'COMPLETE.json').exists() for seed in SEEDS):
  for seed in SEEDS:
   out=model_dir(name,seed)
   if sha(out/'best_encoder.pt')!=jread(out/'COMPLETE.json')['best_encoder_sha256']: raise RuntimeError('Best encoder checksum mismatch')
  log('All checkpoints already complete:',name); return
 torch,budget=torch_setup(); rdinit(); cfg=jread(RES/'batch_selection.json'); bs=cfg['batch_size']; d,y=prep_read(name); nt=y.shape[1]
 # Fixed randomized chunk membership (the updated author's chunkwise strategy), shuffle batches each epoch.
 log(name,'preparing graph cache'); graphs=graph_list(d.smiles); batches=[]; vals=[]
 for lo in range(0,NTRAIN,bs): batches.append(pack(graphs,y,np.arange(lo,min(lo+bs,NTRAIN))))
 for lo in range(NTRAIN,N,bs): vals.append(pack(graphs,y,np.arange(lo,min(lo+bs,N))))
 del graphs; gc.collect(); cache_bytes=sum(bytes_batch(g,t) for g,t in batches+vals)
 use_gpu=cfg['gpu_cache'][name] and cache_bytes*1.3+cfg['profiles'][name]['peak_reserved_bytes']<budget*.90
 if use_gpu:
  gb=gv=None
  try:
   gb=[to_gpu(g,t) for g,t in batches]; gv=[to_gpu(g,t) for g,t in vals]
  except torch.cuda.OutOfMemoryError:
   gb=gv=None; use_gpu=False; gc.collect(); torch.cuda.empty_cache(); log('GPU cache allocation failed; using pinned CPU cache instead')
  if use_gpu: batches,vals=gb,gv; del gb,gv
 if not use_gpu:
  # Pin only once, use async H2D transfers; no repeated graph featurization.
  try:
   for g,t in batches+vals:
    for k in ('V','E','edge_index','rev_edge_index','batch'): setattr(g,k,getattr(g,k).pin_memory())
   batches=[(g,t.pin_memory()) for g,t in batches]; vals=[(g,t.pin_memory()) for g,t in vals]
  except RuntimeError as exc:
   log('Pinned memory unavailable; using available CPU cache:',str(exc))
 log(name,'cache bytes',cache_bytes,'GPU resident',use_gpu,'batch size',bs)
 def device_batch(pair): return pair if use_gpu else to_gpu(*pair)
 for seed in SEEDS:
  out=model_dir(name,seed); out.mkdir(parents=True,exist_ok=True); manifest={'corpus':name,'seed':seed,'batch_size':bs,'prepared_hash':sha(PREP/name/'targets.npy'),'original_checkpoint_sha256':sha(BASE),'epochs':MAX_EPOCHS,'min_epochs':MIN_EPOCHS,'patience':PATIENCE,'mask_dropout':MASK_DROP,'head_warmup_epochs':1,'lr':[LR0,LRMAX,LRF],'head':'2048-LeakyReLU-descriptors','aggregation':'mean','precision':'bf16 train / fp32 validation'}
  if (out/'config.json').exists() and jread(out/'config.json')!=manifest: raise RuntimeError(f'Incompatible previous run {out}')
  jwrite(out/'config.json',manifest)
  if (out/'COMPLETE.json').exists():
   if sha(out/'best_encoder.pt')!=jread(out/'COMPLETE.json')['best_encoder_sha256']: raise RuntimeError('Best encoder checksum mismatch')
   log('SKIP',name,seed); continue
  net,h=model(torch,nt,seed); opt=torch.optim.AdamW(net.parameters(),lr=LRMAX,weight_decay=1e-5)
  last=out/'last.pt'; best=math.inf; best_epoch=0; wait=0; history=[]; first=0
  if last.exists():
   ck=torch.load(last,map_location='cpu',weights_only=True); net.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); first=ck['epoch']+1; best=ck['best']; best_epoch=ck['best_epoch']; wait=ck['wait']; history=ck['history']; del ck
  for ep in range(first,MAX_EPOCHS+1):
   # Epoch 0: identical one-epoch head warmup, frozen encoder, not eligible for selection.
   if ep>0 and ep>MIN_EPOCHS and wait>=PATIENCE: break
   net.train(); net.encoder.requires_grad_(ep>0); torch.manual_seed(seed+1000*ep); order=np.random.default_rng(seed+ep).permutation(len(batches)); sums=torch.zeros((),device='cuda'); ns=torch.zeros((),device='cuda'); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
   for step,i in enumerate(order):
    lr=LRMAX if ep==0 else lr_at(ep,step,len(batches))
    for pg in opt.param_groups: pg['lr']=lr
    g,t=device_batch(batches[int(i)]); s,n=optimize(torch,net,opt,g,t); sums+=s; ns+=n
   net.eval(); vs=torch.zeros((),device='cuda'); vn=torch.zeros((),device='cuda')
   # Validation FP32 and all finite descriptor targets; no random masking.
   with torch.no_grad():
    for pair in vals:
     g,t=device_batch(pair); s,n=loss_stats(torch,net,g,t,False); vs+=s; vn+=n
   train_mse=float((sums/ns).item()); val_mse=float((vs/vn).item()); seconds=time.perf_counter()-start
   if not np.isfinite(train_mse) or not np.isfinite(val_mse): raise RuntimeError(f'Nonfinite training/validation loss: {name}/{seed}/epoch{ep}')
   if ep>0:
    if val_mse<best:
     best=val_mse; best_epoch=ep; wait=0
     save_torch(torch,out/'best_encoder.pt',{'hyper_parameters':h,'state_dict':{k:v.detach().cpu() for k,v in net.encoder.state_dict().items()}})
     save_torch(torch,out/'best_model.pt',{k:v.detach().cpu() for k,v in net.state_dict().items()})
    else: wait+=1
   row={'epoch':ep,'stage':'head_warmup' if ep==0 else 'joint','train_masked_mse':train_mse,'validation_mse':val_mse,'lr_end':lr,'seconds':seconds,'train_molecules_per_second':NTRAIN/seconds,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'best_epoch':best_epoch,'patience_count':wait}
   history.append(row); tsv(out/'training_history.tsv',pd.DataFrame(history)); log(name,seed,row)
   # First warmup checkpoint has infinite best; torch serialization supports it.
   save_torch(torch,last,{'model':net.state_dict(),'optimizer':opt.state_dict(),'epoch':ep,'best':best,'best_epoch':best_epoch,'wait':wait,'history':history})
   if ep>=MIN_EPOCHS and wait>=PATIENCE: break
  if not best_epoch: raise RuntimeError('No selected joint checkpoint')
  jwrite(out/'COMPLETE.json',{'corpus':name,'seed':seed,'best_epoch':best_epoch,'best_validation_mse':best,'joint_epochs_completed':history[-1]['epoch'],'hit_epoch_cap':history[-1]['epoch']==MAX_EPOCHS,'best_encoder_sha256':sha(out/'best_encoder.pt'),'gpu_cache':use_gpu})
  del net,opt; gc.collect(); torch.cuda.empty_cache()


def base_parity():
 # Use the exact E6 adapter, local official checkpoint, and recorded E6 rows.
 from molfeat.trans.pretrained import CheMeleonTransformer
 m=pd.read_csv(E6_FEATURES/'chemeleon.metadata.tsv',sep='\t'); a=np.load(E6_FEATURES/'chemeleon.embeddings.npy',mmap_mode='r');
 if len(m)!=len(a) or a.shape[1]!=2048 or m.inchikey.duplicated().any(): raise RuntimeError('Invalid E6 metadata/embedding alignment')
 idx=np.random.default_rng(8350).choice(len(m),64,replace=False); f=CheMeleonTransformer(checkpoint_path=BASE,download_url=None,device='cuda')
 if not f._checkpoint_is_valid(BASE): raise RuntimeError('Official CheMeleon checksum mismatch')
 z=np.asarray(f(m.canonical_smiles.iloc[idx].tolist()),dtype=np.float32); ref=np.asarray(a[idx]); rel=np.linalg.norm(z-ref,axis=1)/np.maximum(np.linalg.norm(ref,axis=1),1e-8)
 if not np.isfinite(z).all() or float(rel.max())>1e-3: raise RuntimeError(f'E6 original embedding parity failed: max relative error {rel.max()}')
 # Verify the trainable Chemprop encoder + mean pooling agrees with E6 Molfeat.
 import torch
 from chemprop.data import BatchMolGraph
 from chemprop.nn import MeanAggregation
 torch.set_float32_matmul_precision('highest'); enc,_=load_encoder(torch); enc.cuda().eval(); g=BatchMolGraph(graph_list(m.canonical_smiles.iloc[idx])); g.to('cuda')
 with torch.no_grad(): direct=MeanAggregation()(enc(g),g.batch).float().cpu().numpy()
 err=np.linalg.norm(direct-z,axis=1)/np.maximum(np.linalg.norm(z,axis=1),1e-8)
 if not np.isfinite(direct).all() or float(err.max())>1e-3: raise RuntimeError(f'Chemprop vs E6 adapter parity failed: {err.max()}')
 jwrite(RES/'original_embedding_parity.json',{'n':64,'max_relative_l2_error':float(rel.max()),'trainable_encoder_vs_e6_adapter_max_relative_l2_error':float(err.max()),'checkpoint_sha256':sha(BASE),'e6_metadata_sha256':sha(E6_FEATURES/'chemeleon.metadata.tsv'),'e6_embeddings_sha256':sha(E6_FEATURES/'chemeleon.embeddings.npy')}); log('E6 parity PASS',rel.max())
 del f; return m

def embed(name):
 import torch
 torch.set_num_threads(1); torch.set_float32_matmul_precision('highest'); rdinit()
 from molfeat.trans.pretrained import CheMeleonTransformer
 if not (RES/'original_embedding_parity.json').exists(): base_parity()
 m=pd.read_csv(E6_FEATURES/'chemeleon.metadata.tsv',sep='\t',usecols=['inchikey','canonical_smiles']);
 if m.inchikey.duplicated().any(): raise RuntimeError('Duplicate E6 keys')
 for seed in SEEDS:
  src=model_dir(name,seed); done=jread(src/'COMPLETE.json'); ck=src/'best_encoder.pt'; out=feature_dir(name,seed); out.mkdir(parents=True,exist_ok=True); qc=out/'qc.json'
  if qc.exists():
   old=jread(qc)
   if old['checkpoint_sha256']==sha(ck) and old['metadata_sha256']==sha(out/'chemeleon.metadata.tsv') and old['embedding_sha256']==sha(out/'chemeleon.embeddings.npy'): log('SKIP embedding',name,seed); continue
   raise RuntimeError('Embedding cache changed')
  if sha(ck)!=done['best_encoder_sha256']: raise RuntimeError('Selected checkpoint changed')
  f=CheMeleonTransformer(checkpoint_path=ck,checksum=None,download_url=None,device='cuda')
  batch=min(jread(RES/'batch_selection.json')['batch_size'],512); path=out/'chemeleon.embeddings.npy'; tmp=out/'partial.npy'; a=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(len(m),2048))
  lo=0
  while lo<len(m):
   hi=min(lo+batch,len(m))
   try: z=np.asarray(f(m.canonical_smiles.iloc[lo:hi].tolist()),dtype=np.float32)
   except torch.cuda.OutOfMemoryError:
    gc.collect(); torch.cuda.empty_cache(); batch//=2
    if batch<1: raise
    continue
   if z.shape!=(hi-lo,2048) or not np.isfinite(z).all(): raise RuntimeError(f'Bad embedding batch {lo}:{hi}; never skip rows')
   a[lo:hi]=z; lo=hi
   if lo%8192<batch: log(name,seed,'embedded',lo,'/',len(m))
  a.flush(); del a; tmp.replace(path); tsv(out/'chemeleon.metadata.tsv',m)
  jwrite(qc,{'checkpoint_sha256':sha(ck),'metadata_sha256':sha(out/'chemeleon.metadata.tsv'),'embedding_sha256':sha(path),'rows':len(m),'dim':2048,'adapter':'same E6 Molfeat CheMeleonTransformer','pooling':'mean','precision':'float32'}); del f; gc.collect(); torch.cuda.empty_cache()


def load_module(path):
 p=ROOT/path; sys.path.insert(0,str(p.parent)); name=p.stem; spec=importlib.util.spec_from_file_location(name,p); mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod); return mod

def read_run(task,folder):
 _,stem,split,test,ac,pc=TASKS[task]; file=folder/(stem+'_repeated_runs.tsv'); d=pd.read_csv(file,sep='\t'); d=d[d.feature.eq('chemeleon')].copy();
 x=d[d.eval_set.eq(test)].copy(); expect={(m,s) for m in ('random','scaffold') for s in SPLITS};
 if len(x)!=10 or set(zip(x[split],x.split_seed))!=expect or not np.isfinite(x[[ac,pc]].to_numpy()).all(): raise RuntimeError(f'Incomplete run results: {file}')
 return d,x

def qc_equal(a,b):
 x=pd.read_csv(a,sep='\t'); y=pd.read_csv(b,sep='\t')
 if set(x.columns)!=set(y.columns): return False
 cols=sorted(x.columns); x=x[cols].astype(str).sort_values(cols).reset_index(drop=True); y=y[cols].astype(str).sort_values(cols).reset_index(drop=True)
 return x.equals(y)

def native_eval(task,features,out):
 path,stem,split_col,test,ac,pc=TASKS[task]; mod=load_module(path); out.mkdir(parents=True,exist_ok=True)
 original=E6_RESULTS/task/'full'; baseline=None
 try: baseline=read_run(task,original)[0]
 except Exception as e: log('E6 raw unavailable:',e)
 sys.argv=[str(ROOT/path),'--embedding-dir',str(features),'--output-dir',str(out)]
 if task=='np_classification':
  sys.argv+=['--features','chemeleon','--split-seeds',*map(str,SPLITS),'--split-modes','random','scaffold','--parallel-runs','2']
  # Retain E6 settings when recorded; checkpoint and C selection stay validation-only.
  cp=original/'npclassification_run_config.json'
  if cp.exists():
   c=jread(cp); a=c['classifier'];
   if c['C_selection']!='validation_macro_ovr_auroc_then_auprc_then_smaller_C': log('E6 NP C-selection differs; E8 uses current AUROC selection and reruns original')
   sys.argv+=['--C-grid',*map(str,c['C_grid']),'--class-weight',str(a['class_weight']),'--dense-solver',a['dense_solver'],'--dense-max-iter',str(a['dense_max_iter']),'--tol',str(a['tol'])]
  mod.main(); return
 sys.argv+=['--split-mode','both','--split-seeds',*map(str,SPLITS),'--fm-patterns','chemeleon']
 if task=='pmn_secondary_pathway': sys.argv+=['--n-jobs','4']
 if baseline is not None:
  if set(baseline.C_selection_metric)!={'validation_macro_auroc'}: log('E6',task,'C-selection differs; E8 uses native AUROC selection and reruns original')
  for flag,col in [('--C-grid','C_grid'),('--threshold-grid','threshold_grid')]:
   vals=baseline[col].dropna().unique()
   if len(vals)!=1: raise RuntimeError(f'E6 {task} inconsistent {col}')
   sys.argv += [flag,*str(vals[0]).split('|')]
 args=mod.parse_args(); pmn=task=='pmn_secondary_pathway'
 if pmn: d,labels,Y=mod.load_task(args.metadata_file,args.labels_file,args.label_columns_file)
 else: d,labels,Y=mod.load_task(args.compound_file,args.label_file); args.n_per_label=[64]
 _,X=mod.load_aligned_embedding(d,'chemeleon',args.embedding_dir); rows=[]; qcs=[]
 for mode in ('scaffold','random'):
  for seed in SPLITS:
   saved=Path(args.split_dir)/f'{task}_{mode}_split_seed{seed}.tsv'
   if not saved.exists(): raise FileNotFoundError(f'Refusing to generate new split: {saved}')
   s=mod.create_or_load_split(d,Y,labels,mode,seed,args); qcs.extend(mod.split_qc_record(s,Y,labels,mode,seed)); tr=s.split.eq('train').to_numpy(); va=s.split.eq('validation').to_numpy(); te=s.split.eq('external_test' if pmn else 'test').to_numpy()
   kw={'n_jobs':args.n_jobs} if pmn else {}
   sel=mod.fit_select_c_and_threshold(X=X,Y=Y,train_idx=np.flatnonzero(tr),validation_mask=va,feature_type='dense_embedding',seed=seed,C_grid=args.C_grid,max_iter=args.max_iter,threshold_grid=args.threshold_grid,**kw)
   metadata={'C_grid':'|'.join(str(float(c)) for c in args.C_grid),'selected_C':sel['selected_C'],'C_selection_metric':'validation_macro_auroc','validation_macro_auprc_for_selected_C':sel['validation_macro_auprc_for_C'],'validation_macro_auroc_for_selected_C':sel['validation_macro_auroc_for_C'],'threshold_strategy':'global_threshold_tuned_on_validation_macro_f1','threshold_grid':'|'.join(str(float(t)) for t in args.threshold_grid),'validation_best_macro_f1_at_tuned_threshold':sel['validation_best_macro_f1_at_threshold']}
   if pmn: metadata['external_test_source']=mod.DATASET_B_NAME
   for ev,mask in [('validation',va),(test,te)]:
    prob=sel['validation_probability'] if ev=='validation' else np.asarray(sel['model'].predict_proba(X[mask]),dtype=float)
    row=mod.evaluate_probability_row(feature='chemeleon',model_name='one_vs_rest_logistic_regression',split_mode=mode,split_seed=seed,eval_set=ev,n_train=int(tr.sum()),n_eval=int(mask.sum()),n_labels=Y.shape[1],y_true=Y[mask],probabilities=prob,tuned_threshold=sel['tuned_threshold'],metadata=metadata,**({'feature_type':'dense_embedding'} if pmn else {})); rows.append(row)
   log(task,mode,seed,'completed')
 tsv(out/(stem+'_repeated_runs.tsv'),pd.DataFrame(rows)); tsv(out/(stem+'_split_qc.tsv'),pd.DataFrame(qcs)); jwrite(out/'protocol.json',{'native_evaluator':path,'sha256':sha(ROOT/path),'C_grid':args.C_grid,'threshold_grid':args.threshold_grid,'max_iter':args.max_iter,'split_seeds':SPLITS})

def evaluate():
 # Existing task evaluators run in plantfm_data to match E6 numerical environment.
 allrows=[]; reuse=[]
 for task,(path,stem,split,test,ac,pc) in TASKS.items():
  refs=E6_RESULTS/task/'full'; e6q=refs/(stem+'_split_qc.tsv'); first=None
  for name in CORPORA:
   for seed in SEEDS:
    f=feature_dir(name,seed); q=jread(f/'qc.json'); out=RES/'downstream'/task/name/f'seed{seed}'; mark=out/'E8_COMPLETE.json'; signature={'embedding_sha256':q['embedding_sha256'],'evaluator_sha256':sha(ROOT/path),'split_seeds':list(SPLITS)}
    if not mark.exists():
     # No unsafe resume of partially written native results.
     if out.exists(): shutil.rmtree(out)
     native_eval(task,f,out); read_run(task,out); jwrite(mark,signature)
    elif jread(mark)!=signature: raise RuntimeError(f'Changed downstream inputs: {out}')
    d,x=read_run(task,out); qpath=out/(stem+'_split_qc.tsv')
    if first is None: first=qpath
    elif not qc_equal(first,qpath): raise RuntimeError(f'Downstream split QC mismatch: {out}')
    z=x.rename(columns={split:'split',ac:'auroc',pc:'auprc'})[['split','split_seed','auroc','auprc']].copy(); z['task']=task; z['corpus']=name; z['pretrain_seed']=seed; allrows.append(z)
  # Reuse original only if parity and full E6 protocol/replicate checks pass.
  ref_status='reused_E6'; reason='verified raw runs, split QC, embedding parity, C grid and native selection'
  try:
   if not (RES/'original_embedding_parity.json').exists() or not e6q.exists() or not qc_equal(first,e6q): raise ValueError('E6 split QC or embedding parity unavailable/mismatch')
   rd,rx=read_run(task,refs)
   nd,nx=read_run(task,RES/'downstream'/task/'coconut'/f'seed{SEEDS[0]}')
   columns=['n_train','n_eval','C_grid','model','C_selection_metric','threshold_grid','threshold_strategy','max_iter','tol','n_labels','n_classes','n_valid_auroc_labels','n_valid_auprc_labels']
   keys=[split,'split_seed','eval_set']; shared=[c for c in columns if c in rd and c in nd]
   for col in ['n_train','C_grid','model']:
    if col not in shared: raise ValueError(f'Cannot confirm {col}')
   if not qc_equal_frames(rd[keys+shared],nd[keys+shared]): raise ValueError('E6 run settings differ')
   if task=='np_classification':
    a=jread(refs/'npclassification_run_config.json'); b=jread(RES/'downstream'/task/'coconut'/f'seed{SEEDS[0]}'/'npclassification_run_config.json');
    for k in ['C_selection','C_grid','split_seeds','split_modes','metrics']:
     if a[k]!=b[k]: raise ValueError(f'NP configuration differs: {k}')
    ca={k:v for k,v in a['classifier'].items() if k!='parallel_split_seed_runs'}; cb={k:v for k,v in b['classifier'].items() if k!='parallel_split_seed_runs'}
    if ca!=cb: raise ValueError('NP classifier configuration differs')
   # Consolidated E6 must contain identical original scores (not an untracked older run).
   c=pd.read_csv(E6_RESULTS/'consolidated/e6_all_models_per_seed.tsv',sep='\t'); c=c[(c.task==task)&(c.feature=='chemeleon')]; rr=rx.rename(columns={split:'split',ac:'auroc',pc:'auprc'}); j=c.merge(rr,on=['split','split_seed'],suffixes=('_e6','_raw'),validate='one_to_one')
   if len(j)!=10 or not np.allclose(j.auroc_e6,j.auroc_raw,rtol=0,atol=1e-10) or not np.allclose(j.auprc_e6,j.auprc_raw,rtol=0,atol=1e-10): raise ValueError('E6 raw and consolidated baseline differ')
  except Exception as exc:
   reason=str(exc); ref_status='rerun_original'; out=RES/'downstream'/task/'original'; mark=out/'E8_COMPLETE.json'
   if not mark.exists():
    if out.exists(): shutil.rmtree(out)
    native_eval(task,E6_FEATURES,out); read_run(task,out); jwrite(mark,{'evaluator_sha256':sha(ROOT/path),'embedding_sha256':sha(E6_FEATURES/'chemeleon.embeddings.npy')})
   rd,rx=read_run(task,out)
   if not qc_equal(first,out/(stem+'_split_qc.tsv')): raise RuntimeError('Original rerun split mismatch')
  z=rx.rename(columns={split:'split',ac:'auroc',pc:'auprc'})[['split','split_seed','auroc','auprc']].copy(); z['task']=task; z['corpus']='original'; z['pretrain_seed']=-1; allrows.append(z); reuse.append({'task':task,'baseline':ref_status,'reason':reason})
 d=pd.concat(allrows,ignore_index=True); assert len(d)==210 and not d.duplicated(['task','split','split_seed','corpus','pretrain_seed']).any(); tsv(RES/'e8_per_run.tsv',d); tsv(RES/'e8_baseline_reuse_qc.tsv',pd.DataFrame(reuse))
 # Do not treat 3 x 5 crossed evaluations as 15 independent pretraining replicates.
 group=['task','split','corpus','pretrain_seed']; u=d.groupby(group,as_index=False).agg(auroc=('auroc','mean'),auprc=('auprc','mean'),auroc_sd_across_splits=('auroc','std'),auprc_sd_across_splits=('auprc','std')); tsv(RES/'e8_per_pretraining_seed.tsv',u)
 summary=u.groupby(['task','split','corpus'],as_index=False).agg(n_pretrain=('pretrain_seed','size'),auroc_mean=('auroc','mean'),auroc_sd_across_pretrain=('auroc','std'),auprc_mean=('auprc','mean'),auprc_sd_across_pretrain=('auprc','std'))
 split_units=d.groupby(['task','split','corpus','split_seed'],as_index=False)[['auroc','auprc']].mean(); split_sd=split_units.groupby(['task','split','corpus'],as_index=False).agg(n_split_seeds=('split_seed','size'),auroc_sd_across_split_means=('auroc','std'),auprc_sd_across_split_means=('auprc','std')); summary=summary.merge(split_sd,on=['task','split','corpus'],validate='one_to_one'); tsv(RES/'e8_summary.tsv',summary)
 b=d[d.corpus.eq('coconut')]; c=d[d.corpus.eq('pubchem')]; keys=['task','split','split_seed','pretrain_seed']; delta=b.merge(c,on=keys,suffixes=('_np','_general'),validate='one_to_one'); delta['delta_auroc']=delta.auroc_np-delta.auroc_general; delta['delta_auprc']=delta.auprc_np-delta.auprc_general; tsv(RES/'e8_paired_deltas.tsv',delta)
 units=delta.groupby(['task','split','pretrain_seed'],as_index=False)[['delta_auroc','delta_auprc']].mean(); tsv(RES/'e8_paired_deltas_per_pretraining_seed.tsv',units)
 ds=units.groupby(['task','split'],as_index=False).agg(n_pretrain_pairs=('pretrain_seed','size'),delta_auroc_mean=('delta_auroc','mean'),delta_auroc_sd=('delta_auroc','std'),delta_auprc_mean=('delta_auprc','mean'),delta_auprc_sd=('delta_auprc','std')); tsv(RES/'e8_primary_comparison.tsv',ds)
 hist=[]; best=[]
 for name in CORPORA:
  for seed in SEEDS:
   p=model_dir(name,seed); h=pd.read_csv(p/'training_history.tsv',sep='\t'); h['corpus']=name; h['pretrain_seed']=seed; hist.append(h); best.append(jread(p/'COMPLETE.json'))
 tsv(RES/'e8_training_history.tsv',pd.concat(hist,ignore_index=True)); tsv(RES/'e8_best_checkpoints.tsv',pd.DataFrame(best)); log('E8 COMPLETE\n',ds.to_string(index=False))

def qc_equal_frames(x,y):
 cols=list(x.columns); x=x[cols].astype(str).sort_values(cols).reset_index(drop=True); y=y[cols].astype(str).sort_values(cols).reset_index(drop=True); return x.equals(y)

def wait_gpus():
 if os.getenv('E8_ALLOW_BUSY')=='1': log('Explicit override: GPU occupancy check disabled'); return
 stable=0
 while stable<3:
  raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
  info={int(x.split(',')[0]):[int(v.strip()) for v in x.split(',')[1:]] for x in raw.strip().splitlines()}
  if not {0,1}<=set(info): raise RuntimeError('Expected GPUs 0 and 1')
  ok=all(info[i][0]<2048 and info[i][1]<10 for i in (0,1)); stable=stable+1 if ok else 0
  if stable<3: log('GPU availability',info,'waiting for both GPUs to be idle'); time.sleep(30)

def run_child(cmd,env,logpath):
 logpath.parent.mkdir(parents=True,exist_ok=True); f=open(logpath,'a',buffering=1); proc=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT); return proc,f

def dual(stage):
 ps=[]
 for gpu,name in enumerate(CORPORA):
  env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=str(gpu); cmd=[sys.executable,str(Path(__file__).resolve()),stage,'--corpus',name]; ps.append((name,*run_child(cmd,env,RES/'logs'/f'{stage}_{name}.log')))
  log('START',stage,name,'GPU',gpu,'PID',ps[-1][1].pid)
 failures=[]; monitor=None; mf=None
 try:
  mf=open(RES/'logs'/f'gpu_{stage}.csv','a',buffering=1)
  monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw','--format=csv','-l','10'],stdout=mf,stderr=subprocess.STDOUT)
  for name,p,f in ps:
   code=p.wait(); f.close()
   if code: failures.append((name,code))
 finally:
  if monitor is not None:
   monitor.terminate(); monitor.wait()
  if mf is not None: mf.close()
 if failures: raise RuntimeError(f'{stage} failed: {failures}; see results/e8/logs/')

def preflight():
 import torch
 import chemprop
 import mordred
 from molfeat.trans.pretrained import CheMeleonTransformer
 for p in [BASE,COCONUT,PUBCHEM,ORIGINAL,DATA_PY,*BENCH_FILES,E6_FEATURES/'chemeleon.metadata.tsv',E6_FEATURES/'chemeleon.embeddings.npy']:
  if not p.is_file(): raise FileNotFoundError(p)
 for task,(path,*_) in TASKS.items():
  if not (ROOT/path).is_file(): raise FileNotFoundError(ROOT/path)
  if task!='np_classification':
   for mode in ('random','scaffold'):
    for seed in SPLITS:
     p=ROOT/'data/splits'/task/f'{task}_{mode}_split_seed{seed}.tsv'
     if not p.is_file(): raise FileNotFoundError(f'Existing downstream split required: {p}')
 # No downloads: verify checksum, exact encoder state and CPU feature path before expensive descriptor calculation.
 enc,h=load_encoder(torch); del enc
 m=pd.read_csv(E6_FEATURES/'chemeleon.metadata.tsv',sep='\t',usecols=['inchikey','canonical_smiles']); ids=set(m.inchikey.astype(str))
 if m.inchikey.duplicated().any(): raise RuntimeError('Duplicated E6 metadata keys')
 for p in [BENCH_FILES[1],ROOT/'data/features/bao_plant_pathway/metadata.tsv',BENCH_FILES[3]]:
  b=pd.read_csv(p,sep='\t',usecols=['inchikey']); missing=set(b.inchikey.astype(str))-ids
  if missing: raise RuntimeError(f'E6 embedding metadata lacks {len(missing)} compounds from {p}')
 jwrite(RES/'runtime_environment.json',{'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'chemprop':chemprop.__version__,'numpy':np.__version__,'rdkit':package_version('rdkit'),'mordredcommunity':package_version('mordredcommunity'),'molfeat':package_version('molfeat'),'source_sha256':sha(Path(__file__).resolve())}); log('PREFLIGHT PASS: checkpoint, environment and local benchmark inputs')

def run_all():
 preflight(); prepare()
 if all((feature_dir(n,s)/'qc.json').exists() for n in CORPORA for s in SEEDS) and (RES/'original_embedding_parity.json').exists():
  log('Existing embedding outputs found; verifying and evaluating')
  for n in CORPORA:
   for seed in SEEDS:
    f=feature_dir(n,seed); q=jread(f/'qc.json')
    if sha(f/'chemeleon.embeddings.npy')!=q['embedding_sha256'] or sha(f/'chemeleon.metadata.tsv')!=q['metadata_sha256'] or sha(model_dir(n,seed)/'best_encoder.pt')!=q['checkpoint_sha256']: raise RuntimeError(f'Embedding or checkpoint checksum mismatch: {f}')
  subprocess.run([str(DATA_PY),str(Path(__file__).resolve()),'evaluate'],check=True,env=os.environ.copy()); return
 wait_gpus()
 if not (RES/'batch_selection.json').exists(): dual('profile'); choose_batch()
 # Validate baseline parity in one isolated GPU process, before six trainings.
 if not (RES/'original_embedding_parity.json').exists():
  env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']='0'; subprocess.run([sys.executable,str(Path(__file__).resolve()),'parity'],env=env,check=True)
 dual('train'); dual('embed');
 subprocess.run([str(DATA_PY),str(Path(__file__).resolve()),'evaluate'],check=True,env=os.environ.copy())

def main():
 # Limit native BLAS/joblib fanout to the actual 8-core container allocation.
 for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
  os.environ.setdefault(k,'1')
 os.environ.setdefault('LOKY_MAX_CPU_COUNT','8')
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=['run','prepare','profile','choose-batch','train','embed','evaluate','parity']); p.add_argument('--corpus',choices=CORPORA); a=p.parse_args()
 if not (ROOT/'src/modeling').exists(): p.error('Run from /private/vina/FM_bench')
 if not 1<=CPU_WORKERS<=8: p.error('E8_CPU_WORKERS must be 1..8')
 RES.mkdir(parents=True,exist_ok=True); PREP.mkdir(parents=True,exist_ok=True)
 if a.stage in ('profile','train','embed') and not a.corpus: p.error('--corpus required')
 if a.stage=='run': run_all()
 elif a.stage=='prepare': prepare()
 elif a.stage=='profile': profile(a.corpus)
 elif a.stage=='choose-batch': choose_batch()
 elif a.stage=='train': train(a.corpus)
 elif a.stage=='embed': embed(a.corpus)
 elif a.stage=='evaluate': evaluate()
 elif a.stage=='parity': base_parity()
if __name__=='__main__': main()
