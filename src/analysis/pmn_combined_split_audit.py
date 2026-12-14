#!/usr/bin/env python3
"""Audit combined Bao A+B PMN random, scaffold and chemical-cluster splits.

Creates five-seed 80:10:10 split assignments and QC only; no model training.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import GroupShuffleSplit

SPLITS = ("train", "validation", "test")
FRACTIONS = (0.80, 0.10, 0.10)


def load_task(path):
    df = pd.read_csv(path, sep="\t", low_memory=False)
    labels = [c for c in df if re.match(r"^label_\d+_", c)]
    labels.sort(key=lambda c: int(re.match(r"^label_(\d+)_", c).group(1)))
    required = {
        "task_compound_id", "dataset_name", "canonical_smiles",
        "murcko_scaffold", "inchikey",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if len(labels) != 18:
        raise ValueError(f"Expected 18 labels, found {len(labels)}")
    if df.task_compound_id.duplicated().any() or df.inchikey.duplicated().any():
        raise ValueError("Duplicate task_compound_id or InChIKey")
    expected = {"Bao_A_trainval", "Bao_B_external_test"}
    if set(df.dataset_name) != expected:
        raise ValueError(f"Unexpected dataset_name values: {sorted(df.dataset_name.unique())}")

    Y = df[labels].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.int8)
    if not np.isin(Y, [0, 1]).all() or np.any(Y.sum(axis=1) == 0):
        raise ValueError("Labels must be binary and every compound must have >=1 label")
    source_b = df.dataset_name.eq("Bao_B_external_test").to_numpy(dtype=np.int8)
    return df, labels, Y, source_b


def fingerprints(smiles):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"Invalid SMILES at row {i}: {smi}")
        out.append(gen.GetFingerprint(mol))
        if (i + 1) % 500 == 0 or i + 1 == len(smiles):
            print(f"Fingerprints: {i+1:,}/{len(smiles):,}", flush=True)
    return out


class UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)
        self.sz = np.ones(n, dtype=int)

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = int(self.p[x])
        return int(x)

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.sz[a] < self.sz[b]:
            a, b = b, a
        self.p[b] = a
        self.sz[a] += self.sz[b]


def cluster_groups(fps, cutoff):
    """Exact connected components of Morgan r2 pairs with Tanimoto >= cutoff."""
    uf = UnionFind(len(fps))
    edges = 0
    for i in range(1, len(fps)):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i]))
        js = np.flatnonzero(sims >= cutoff - 1e-12)
        for j in js:
            uf.union(i, int(j))
        edges += len(js)
        if (i + 1) % 500 == 0 or i + 1 == len(fps):
            print(f"Pair comparisons: {i+1:,}/{len(fps):,}; edges={edges:,}")
    roots = np.array([uf.find(i) for i in range(len(fps))])
    _, groups = np.unique(roots, return_inverse=True)
    return np.array([f"C{x:06d}" for x in groups]), edges


def scaffold_groups(df):
    scaffold = df.murcko_scaffold.fillna("").astype(str).str.strip().copy()
    empty = scaffold.eq("") | scaffold.str.lower().isin({"nan", "none", "null"})
    # Acyclic compounds receive individual groups, using canonical SMILES.
    scaffold.loc[empty] = "ACYCLIC::" + df.loc[empty, "canonical_smiles"].astype(str)
    return scaffold.to_numpy(dtype=str)


def random_split(Y_aug, seed):
    """Two-stage iterative multilabel stratification into 80:10:10."""
    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    except ImportError as exc:
        raise ImportError(
            "Install iterative-stratification: pip install iterative-stratification"
        ) from exc

    n = len(Y_aug)
    first = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=0.20, random_state=seed
    )
    train_idx, hold_idx = next(first.split(np.zeros((n, 1)), Y_aug))

    second = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=0.50, random_state=seed + 100003
    )
    val_rel, test_rel = next(
        second.split(np.zeros((len(hold_idx), 1)), Y_aug[hold_idx])
    )

    split = np.empty(n, dtype=object)
    split[train_idx] = "train"
    split[hold_idx[val_rel]] = "validation"
    split[hold_idx[test_rel]] = "test"
    return split


def grouped_split(Y, Y_aug, groups, seed, n_candidates):
    """Search grouped 80:10:10 assignments; prioritize label support and balance."""
    if len(np.unique(groups)) < 3:
        raise RuntimeError("Fewer than three groups; cannot make a three-way split")

    n = len(Y)
    overall = Y_aug.mean(axis=0)
    first = GroupShuffleSplit(
        n_splits=n_candidates, test_size=0.20, random_state=seed
    )
    best, best_key = None, None
    X = np.zeros((n, 1), dtype=np.uint8)

    for trial, (train_idx, hold_idx) in enumerate(first.split(X, groups=groups)):
        if len(np.unique(groups[hold_idx])) < 2:
            continue
        second = GroupShuffleSplit(
            n_splits=1, test_size=0.50,
            random_state=seed * 100000 + trial + 17,
        )
        try:
            val_rel, test_rel = next(
                second.split(
                    np.zeros((len(hold_idx), 1)), groups=groups[hold_idx]
                )
            )
        except ValueError:
            continue

        val_idx, test_idx = hold_idx[val_rel], hold_idx[test_rel]
        parts = (train_idx, val_idx, test_idx)

        # Count labels lacking either class in each partition.
        unsupported = 0
        for idx in parts:
            positives = Y[idx].sum(axis=0)
            unsupported += int(
                np.sum(positives == 0) + np.sum(positives == len(idx))
            )

        size_error = sum(
            abs(len(idx) / n - fraction)
            for idx, fraction in zip(parts, FRACTIONS)
        )
        prevalence_error = sum(
            np.mean(np.abs(Y_aug[idx].mean(axis=0) - overall))
            for idx in parts
        )
        score = size_error + 0.25 * prevalence_error
        key = (unsupported, score)

        if best_key is None or key < best_key:
            best_key = key
            best = np.empty(n, dtype=object)
            best[train_idx], best[val_idx], best[test_idx] = (
                "train", "validation", "test"
            )

    if best is None:
        raise RuntimeError(f"No grouped split candidate succeeded for seed {seed}")
    return best, int(best_key[0]), float(best_key[1])


def group_overlap(groups, split):
    sets = [set(groups[split == name]) for name in SPLITS]
    return [
        len(sets[0] & sets[1]),
        len(sets[0] & sets[2]),
        len(sets[1] & sets[2]),
    ]


def max_similarity_to_train(fps, split):
    train_idx = np.flatnonzero(split == "train")
    test_idx = np.flatnonzero(split == "test")
    train_fps = [fps[i] for i in train_idx]
    maxima = [
        max(DataStructs.BulkTanimotoSimilarity(fps[i], train_fps))
        for i in test_idx
    ]
    return test_idx, np.asarray(maxima, dtype=float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task-file", type=Path,
        default=Path("data/tasks/bao_plant_pathway/bao_plant_pathway_task.tsv"),
    )
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument(
        "--seeds", nargs="+", type=int,
        default=[2026, 2027, 2028, 2029, 2030],
    )
    parser.add_argument("--candidates", type=int, default=5000)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("results/pmn_combined_split_audit"),
    )
    args = parser.parse_args()
    if not 0 < args.threshold < 1 or args.candidates < 1:
        parser.error("threshold must be in (0,1); candidates must be >=1")

    df, label_cols, Y, source_b = load_task(args.task_file)
    n = len(df)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    # Bao source is a stratification feature, not a held-out partition.
    Y_aug = np.column_stack([Y, source_b])

    print(f"Combined compounds: {n:,}")
    print(df.dataset_name.value_counts().to_string())
    print("Positive counts:")
    print(pd.Series(Y.sum(axis=0), index=label_cols).to_string())

    print("\nGenerating Morgan r2 fingerprints...")
    fps = fingerprints(df.canonical_smiles.astype(str).tolist())
    print("Constructing exact Tanimoto connected components...")
    cgroups, n_edges = cluster_groups(fps, args.threshold)
    sgroups = scaffold_groups(df)

    group_stats = []
    for name, groups in [("scaffold", sgroups), ("cluster", cgroups)]:
        sizes = pd.Series(groups).value_counts()
        group_stats.append({
            "grouping": name,
            "n_groups": len(sizes),
            "largest_group": int(sizes.max()),
            "singleton_groups": int((sizes == 1).sum()),
            "groups_size_ge5": int((sizes >= 5).sum()),
        })
    pd.DataFrame(group_stats).to_csv(
        out / "group_structure_summary.tsv", sep="\t", index=False
    )

    assignments, supports, similarities, summaries = [], [], [], []

    for mode in ("random", "scaffold", "cluster"):
        groups = None if mode == "random" else (
            sgroups if mode == "scaffold" else cgroups
        )

        for seed in args.seeds:
            print(f"\n=== {mode.upper()} / seed {seed} ===")
            if mode == "random":
                split = random_split(Y_aug, seed)
                unsupported, candidate_score = np.nan, np.nan
            else:
                split, unsupported, candidate_score = grouped_split(
                    Y, Y_aug, groups, seed, args.candidates
                )

            idxs = {name: np.flatnonzero(split == name) for name in SPLITS}
            if any(len(idxs[name]) == 0 for name in SPLITS):
                raise RuntimeError(f"Empty partition in {mode} seed {seed}")

            overlaps = [np.nan] * 3 if groups is None else group_overlap(groups, split)
            if groups is not None and any(overlaps):
                raise RuntimeError(f"{mode} group leakage in seed {seed}: {overlaps}")

            # Save split assignment; existing task and feature files remain untouched.
            part = df[[
                "task_compound_id", "dataset_name", "canonical_smiles",
                "inchikey", "murcko_scaffold",
            ]].copy()
            part["split"] = split
            part["split_mode"] = mode
            part["split_seed"] = seed
            if groups is not None:
                part["group_id"] = groups
            part.to_csv(
                out / f"pmn_combined_{mode}_split_seed{seed}.tsv",
                sep="\t", index=False,
            )

            support_ok, min_positive = {}, {}
            for name in SPLITS:
                idx = idxs[name]
                positives = Y[idx].sum(axis=0)
                negatives = len(idx) - positives
                support_ok[name] = bool(
                    np.all((positives > 0) & (negatives > 0))
                )
                min_positive[name] = int(positives.min())
                source_counts = df.iloc[idx].dataset_name.value_counts()

                assignments.append({
                    "split_mode": mode, "split_seed": seed, "split": name,
                    "n_compounds": len(idx), "fraction": len(idx) / n,
                    "bao_A": int(source_counts.get("Bao_A_trainval", 0)),
                    "bao_B": int(source_counts.get("Bao_B_external_test", 0)),
                    "mean_label_cardinality": float(Y[idx].sum(axis=1).mean()),
                })
                for j, label in enumerate(label_cols):
                    supports.append({
                        "split_mode": mode, "split_seed": seed, "split": name,
                        "label_column": label,
                        "positive": int(positives[j]),
                        "negative": int(negatives[j]),
                        "auroc_evaluable": bool(
                            positives[j] > 0 and negatives[j] > 0
                        ),
                    })

            test_idx, max_sims = max_similarity_to_train(fps, split)
            for idx, sim in zip(test_idx, max_sims):
                similarities.append({
                    "split_mode": mode, "split_seed": seed,
                    "task_compound_id": df.iloc[idx].task_compound_id,
                    "max_tanimoto_to_train": float(sim),
                })

            sim_stats = {
                "maxsim_mean": float(max_sims.mean()),
                "maxsim_median": float(np.median(max_sims)),
                "maxsim_q25": float(np.quantile(max_sims, 0.25)),
                "maxsim_q75": float(np.quantile(max_sims, 0.75)),
                "pct_test_maxsim_ge_threshold": float(
                    100 * np.mean(max_sims >= args.threshold - 1e-12)
                ),
                "maxsim_max": float(max_sims.max()),
            }
            if mode == "cluster" and np.any(
                max_sims >= args.threshold - 1e-12
            ):
                raise RuntimeError(
                    "Cluster split failed the cross-split Tanimoto cutoff check"
                )

            test_pos = Y[idxs["test"]].sum(axis=0)
            summaries.append({
                "split_mode": mode, "split_seed": seed,
                "n_train": len(idxs["train"]),
                "n_validation": len(idxs["validation"]),
                "n_test": len(idxs["test"]),
                "train_all_labels_supported": support_ok["train"],
                "validation_all_labels_supported": support_ok["validation"],
                "test_all_labels_auroc_evaluable": support_ok["test"],
                "n_test_labels_auroc_evaluable": int(np.sum(
                    (test_pos > 0) & (test_pos < len(idxs["test"]))
                )),
                "n_test_labels_with_ge5_positives": int(np.sum(
                    (test_pos >= 5) & (test_pos < len(idxs["test"]))
                )),
                "min_train_positives": min_positive["train"],
                "min_validation_positives": min_positive["validation"],
                "min_test_positives": min_positive["test"],
                "candidate_unsupported_label_counts": unsupported,
                "candidate_score": candidate_score,
                "group_overlap_train_validation": overlaps[0],
                "group_overlap_train_test": overlaps[1],
                "group_overlap_validation_test": overlaps[2],
                **sim_stats,
            })

            print(
                f"Sizes train/val/test: {len(idxs['train'])}/"
                f"{len(idxs['validation'])}/{len(idxs['test'])}"
            )
            print(
                f"All labels supported train/val/test: "
                f"{support_ok['train']}/{support_ok['validation']}/"
                f"{support_ok['test']}; "
                f"test AUROC-evaluable labels="
                f"{summaries[-1]['n_test_labels_auroc_evaluable']}/18"
            )
            print(
                f"Median max Tanimoto={sim_stats['maxsim_median']:.3f}; "
                f"test compounds >= {args.threshold}="
                f"{sim_stats['pct_test_maxsim_ge_threshold']:.1f}%"
            )

    pd.DataFrame(assignments).to_csv(
        out / "split_size_source_qc.tsv", sep="\t", index=False
    )
    pd.DataFrame(supports).to_csv(
        out / "per_label_support.tsv", sep="\t", index=False
    )
    pd.DataFrame(similarities).to_csv(
        out / "test_to_train_similarity_per_compound.tsv",
        sep="\t", index=False,
    )
    summary = pd.DataFrame(summaries)
    summary.to_csv(
        out / "split_feasibility_summary.tsv", sep="\t", index=False
    )

    manifest = {
        "task": "combined Bao A+B PMN",
        "n_compounds": int(n),
        "n_labels": len(label_cols),
        "fractions": dict(zip(SPLITS, FRACTIONS)),
        "seeds": [int(s) for s in args.seeds],
        "random": "two-stage iterative multilabel stratification including Bao source indicator",
        "scaffold": "Bemis-Murcko groups; acyclic compounds grouped by canonical SMILES",
        "cluster": "exact connected components of Morgan r2 2048-bit Tanimoto graph",
        "cluster_threshold": args.threshold,
        "cluster_similarity_edges": int(n_edges),
        "grouped_candidates_per_seed": args.candidates,
        "model_training_performed": False,
    }
    (out / "audit_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    print("\n=== FEASIBILITY SUMMARY ===")
    print(summary.to_string(index=False))
    print(f"\nAudit outputs: {out.resolve()}")


if __name__ == "__main__":
    main()
