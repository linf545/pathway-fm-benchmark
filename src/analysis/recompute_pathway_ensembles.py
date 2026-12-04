#!/usr/bin/env python3
"""Recompute pathway probability ensembles from aligned original and E6 predictions.
No model fitting. Preserve old individual predictions and check old ensemble
AUROCs before expanding the equal-weight ensemble to all twelve representations.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

OLD = ("morgan_r2_2048", "morgan_r3_2048", "chemberta_77m_mlm", "chemberta_100m_mlm", "molformer_c3_1_1b", "nafm_graph_mean", "molclr_gcn", "molclr_gin", "graphmvp_gin", "molebert_gin")
NEW = ("chemeleon", "moljepa_cls")
FEATURES = OLD + NEW
DESIGN = {(mode, seed) for mode in ("random", "scaffold") for seed in range(2026, 2031)}
CONFIG = {
    "pmn": ("pmn_secondary_pathway", "pmn_secondary_pathway_full_ensemble_predictions.npz", "pmn_secondary_pathway_full_ensemble_repeated_runs.tsv", "bao_B_external_test"),
    "kegg": ("kegg_pathway", "kegg_pathway_full_ensemble_repeated_predictions.npz", "kegg_pathway_full_ensemble_repeated_runs.tsv", "test"),
}

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def task_paths(root, task):
    name, pred, runs, evaluation = CONFIG[task]
    old = Path(root) / "results" / name / "full"
    new = Path(root) / "results/e6" / name / "full"
    return old/pred, old/runs, new/pred, new/runs, evaluation

def metric(y, p, fn=roc_auc_score):
    mask = (y.sum(axis=0) > 0) & (y.sum(axis=0) < len(y))
    require(mask.any(), "No evaluable pathways")
    return float(np.mean([fn(y[:, j], p[:, j]) for j in np.flatnonzero(mask)]))

def load_expanded_predictions(old_predictions, old_runs, new_predictions, new_runs, evaluation):
    """Return old+new standalone run rows and an aligned, in-memory NPZ-like dict.
    E6 arrays are reordered to the original compound IDs if necessary; labels
    must be identical after alignment. Only designated old/new models are used.
    """
    frames = []
    for path, expected in ((old_runs, OLD), (new_runs, NEW)):
        df = pd.read_csv(path, sep="\t", low_memory=False)
        df = df[df.eval_set.eq(evaluation) & df.feature.isin(expected)].copy()
        df["split_seed"] = pd.to_numeric(df.split_seed, errors="raise").astype(int)
        require(not df.duplicated(["split_mode", "split_seed", "feature"]).any(), f"Duplicate runs: {path}")
        require(set(zip(df.split_mode, df.split_seed, df.feature)) == {(m,s,f) for m,s in DESIGN for f in expected}, f"Incomplete model/seed coverage: {path}")
        require(df.macro_auroc.between(0,1).all(), f"Invalid AUROC: {path}")
        frames.append(df)
    runs = pd.concat(frames, ignore_index=True, sort=False)
    scores = runs.set_index(["split_mode", "split_seed", "feature"]).macro_auroc
    merged = {"feature_order": np.array(FEATURES)}
    with np.load(old_predictions, allow_pickle=True) as a, np.load(new_predictions, allow_pickle=True) as b:
        labels = np.asarray(a["label_columns"]).astype(str)
        require(np.array_equal(labels, np.asarray(b["label_columns"]).astype(str)), "Pathway label order mismatch")
        merged["label_columns"] = labels
        for mode, seed in sorted(DESIGN):
            prefix = f"{mode}_seed{seed}_{evaluation}"
            ai = np.asarray(a[prefix+"_ids"]).astype(str)
            bi = np.asarray(b[prefix+"_ids"]).astype(str)
            require(ai.ndim == bi.ndim == 1 and len(set(ai)) == len(ai) and len(set(bi)) == len(bi), f"Invalid/duplicate IDs: {prefix}")
            require(set(ai) == set(bi), f"Test compounds differ: {prefix}")
            order = pd.Index(bi).get_indexer(ai)
            y = np.asarray(a[prefix+"_y_true"])
            yb = np.asarray(b[prefix+"_y_true"])
            require(y.shape == (len(ai),len(labels)) and yb.shape == (len(bi),len(labels)) and np.isin(y,[0,1]).all(), f"Invalid label matrix: {prefix}")
            require(np.array_equal(y, yb[order]), f"Labels differ: {prefix}")
            merged[prefix+"_ids"] = ai
            merged[prefix+"_y_true"] = y.astype(int)
            for f in FEATURES:
                key = prefix+"_"+f+"_probability"
                p = np.asarray((a if f in OLD else b)[key], dtype=float)
                if f in NEW:
                    p = p[order]
                require(p.shape == y.shape and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(), f"Invalid probabilities: {key}")
                observed = metric(y,p)
                require(abs(observed-scores.loc[(mode,seed,f)]) <= 1e-3, f"Standalone AUROC mismatch: {key}: {observed} vs {scores.loc[(mode,seed,f)]}")
                merged[key] = p
    return runs, merged

def ensembles(root, task):
    old_pred, old_runs, new_pred, new_runs, evaluation = task_paths(root,task)
    runs, data = load_expanded_predictions(old_pred, old_runs, new_pred, new_runs, evaluation)
    original = pd.read_csv(old_runs,sep="\t")
    original = original[original.eval_set.eq(evaluation) & original.feature.str.startswith("ensemble_")].copy()
    require(not original.duplicated(["split_mode","split_seed","feature"]).any(), f"Duplicate original ensembles: {task}")
    check = original.set_index(["split_mode","split_seed","feature"]).macro_auroc
    expected_old = {f"ensemble_morgan_r2_plus_{f}" for f in OLD[2:]} | {"ensemble_all_equal_probability"}
    require(set(check.index) == {(m,s,f) for m,s in DESIGN for f in expected_old}, f"Missing original ensemble reference rows: {task}")
    rows=[]
    for m,s in sorted(DESIGN):
        prefix=f"{m}_seed{s}_{evaluation}"
        y=data[prefix+"_y_true"]
        probs={f:data[prefix+"_"+f+"_probability"] for f in FEATURES}
        scores={f"ensemble_morgan_r2_plus_{f}":(probs[FEATURES[0]]+probs[f])/2 for f in FEATURES[2:]}
        # Validate all old pairs and the original all-model ensemble, before replacing it.
        old_all=np.mean([probs[f] for f in OLD],axis=0)
        for name,p in {**{k:v for k,v in scores.items() if k in expected_old},"ensemble_all_equal_probability":old_all}.items():
            actual=metric(y,p)
            saved=float(check.loc[(m,s,name)])
            require(abs(actual-saved)<=1e-3,f"Original ensemble AUROC mismatch: {task} {m} {s} {name}: {actual} vs {saved}")
        scores["ensemble_all_equal_probability"]=np.mean([probs[f] for f in FEATURES],axis=0)
        scores[FEATURES[0]]=probs[FEATURES[0]]
        for name,p in scores.items():
            rows.append(dict(task=task,split_mode=m,split_seed=s,eval_set=evaluation,feature=name,
                             feature_type="probability_ensemble" if name.startswith("ensemble_") else "individual_representation",
                             n_members=12 if name=="ensemble_all_equal_probability" else (2 if name.startswith("ensemble_") else 1),
                             macro_auroc=metric(y,p),macro_auprc=metric(y,p,average_precision_score)))
    out=pd.DataFrame(rows)
    require(len(out)==120, f"Unexpected row count: {len(out)}")
    ref=out[out.feature.eq(FEATURES[0])].set_index(["split_mode","split_seed"]).macro_auroc
    out["delta_auroc_vs_morgan_r2"]=[v-ref.loc[(m,s)] for m,s,v in zip(out.split_mode,out.split_seed,out.macro_auroc)]
    outdir=Path(root)/"results/e6/pathway_ensembles"
    outdir.mkdir(parents=True,exist_ok=True)
    path=outdir/f"{task}_ensemble_repeated_runs.tsv"
    out.to_csv(path,sep="\t",index=False)
    print(f"PASS {task}: original ensembles reproduced; wrote {path} ({len(out)} rows)")
    print(out.groupby(["split_mode","feature"]).macro_auroc.mean().to_string())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root",type=Path,default=Path.cwd())
    p.add_argument("--tasks",default="pmn",help="pmn or pmn,kegg")
    a=p.parse_args()
    for task in a.tasks.split(","):
        ensembles(a.project_root.resolve(),task.strip())

if __name__=="__main__": main()
