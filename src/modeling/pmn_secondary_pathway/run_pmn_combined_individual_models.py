#!/usr/bin/env python

"""
Repeated-split frozen-representation benchmark for the combined Bao A+B PMN task.

Task definition
---------------
- Bao Dataset A and B are pooled into one 2,431-compound dataset.
- Precomputed random, scaffold-disjoint, and Tanimoto-cluster-disjoint 80:10:10 splits are loaded.
- 18-label multilabel plant secondary-metabolic pathway prediction.

Representations
---------------
- Precomputed Morgan radius-2 and radius-3 fingerprints aligned to the A/B task.
- Precomputed molecular foundation-model embeddings aligned by InChIKey.

Model selection
---------------
- Logistic-regression C is selected using validation macro-AUROC, with macro-AUPRC as a tie-breaker.
- A single global decision threshold is selected using validation macro-F1.
- The held-out test partition is never used for model or threshold selection.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import gc
import re
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SCRIPT_VERSION = "pmn_combined_individual_models_random_scaffold_cluster_v2"
TASK_NAME = "pmn_secondary_pathway_18label_combined"
DATASET_A_NAME = "Bao_A_trainval"
DATASET_B_NAME = "Bao_B_external_test"
ID_COL = "task_compound_id"

DEFAULT_FULL_FM_PATTERNS = [
    "chemberta_77m_mlm",
    "chemberta_100m_mlm",
    "molformer_c3_1_1b",
    "nafm_graph_mean",
    "molclr_gcn",
    "molclr_gin",
    "graphmvp_gin",
    "molebert_gin",
    "chemeleon",
    "moljepa_cls",
]

PRIMARY_METRICS = [
    "macro_auprc",
    "macro_auroc",
    "macro_f1",
    "micro_f1",
    "sample_f1",
]


def default_threshold_grid() -> List[float]:
    # Reduced default for faster runs; users can provide a denser grid by CLI.
    return [0.2, 0.4, 0.6, 0.8]


def requested_modes(split_mode: str) -> List[str]:
    if split_mode == "all":
        return ["random", "scaffold", "cluster"]
    return [split_mode]


def label_number(column: str) -> int:
    match = re.match(r"label_(\d+)_", column)
    if not match:
        raise ValueError(f"Cannot parse label number from: {column}")
    return int(match.group(1))


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Combined-data PMN evaluation using precomputed random, scaffold, and "
            "chemical-cluster train/validation/test splits."
        )
    )
    parser.add_argument(
        "--metadata-file",
        default="data/features/bao_plant_pathway/metadata.tsv",
        help="A/B task metadata aligned row-for-row with labels and precomputed fingerprints.",
    )
    parser.add_argument(
        "--labels-file",
        default="data/features/bao_plant_pathway/labels.npy",
    )
    parser.add_argument(
        "--label-columns-file",
        default="data/features/bao_plant_pathway/label_columns.txt",
    )
    parser.add_argument(
        "--morgan-r2-file",
        default="data/features/bao_plant_pathway/morgan_r2_2048.npz",
    )
    parser.add_argument(
        "--morgan-r3-file",
        default="data/features/bao_plant_pathway/morgan_r3_2048.npz",
    )
    parser.add_argument(
        "--embedding-dir",
        default="data/features/bao_plant_pathway/full",
    )
    parser.add_argument(
        "--split-dir",
        default="results/pmn_combined_split_audit",
    )
    parser.add_argument(
        "--output-dir",
        default="results/pmn_combined/full",
    )
    parser.add_argument(
        "--split-mode",
        choices=["random", "scaffold", "cluster", "all"],
        default="all",
    )
    parser.add_argument(
        "--split-seeds",
        nargs="+",
        type=int,
        default=[2026, 2027, 2028, 2029, 2030],
    )
    parser.add_argument(
        "--fm-patterns",
        nargs="+",
        default=DEFAULT_FULL_FM_PATTERNS,
    )
    parser.add_argument(
        "--skip-missing-fm",
        action="store_true",
        help="Skip FM patterns whose embedding or metadata file is missing.",
    )
    parser.add_argument(
        "--C-grid",
        nargs="+",
        type=float,
        default=[0.01, 0.1, 1.0],
        help="Logistic-regression C candidates selected by validation macro-AUROC (AUPRC tie-breaker).",
    )
    parser.add_argument(
        "--threshold-grid",
        nargs="+",
        type=float,
        default=default_threshold_grid(),
        help="Candidate global thresholds selected by validation macro-F1.",
    )
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument(
        "--skip-ensembles",
        action="store_true",
        help="Evaluate individual molecular representations only; do not calculate probability ensembles.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=4,
        help="Parallel one-vs-rest label fits. Avoid -1 when other runs are active.",
    )
    return parser.parse_args()


def load_task(metadata_file: str, labels_file: str, label_columns_file: str):
    metadata = pd.read_csv(metadata_file, sep="\t", low_memory=False)
    labels = np.load(labels_file).astype(int)
    with open(label_columns_file) as handle:
        label_cols = [line.strip() for line in handle if line.strip()]

    required = {
        ID_COL,
        "dataset_name",
        "canonical_smiles",
        "inchikey",
        "murcko_scaffold",
    }
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"Metadata lacks required columns: {sorted(missing)}")
    if labels.ndim != 2:
        raise ValueError(f"Expected a 2D label matrix, found shape {labels.shape}")
    if len(metadata) != labels.shape[0]:
        raise ValueError(
            f"Metadata/label row mismatch: metadata={len(metadata)}, labels={labels.shape[0]}"
        )
    if labels.shape[1] != len(label_cols):
        raise ValueError(
            f"Label matrix/name mismatch: matrix={labels.shape[1]}, names={len(label_cols)}"
        )
    if len(label_cols) != 18:
        raise ValueError(f"Expected 18 Bao A/B pathway labels, found {len(label_cols)}")

    parsed_order = sorted(label_cols, key=label_number)
    if parsed_order != label_cols:
        raise ValueError("label_columns.txt is not ordered by numeric label index")

    task = metadata.copy()
    task[ID_COL] = task[ID_COL].astype(str)
    task["dataset_name"] = task["dataset_name"].astype(str)
    task["inchikey"] = task["inchikey"].astype(str)

    if task[ID_COL].duplicated().any():
        raise ValueError(f"Duplicated {ID_COL} values")
    if task["inchikey"].duplicated().any():
        raise ValueError("Duplicated InChIKeys in the final A/B task")

    observed_datasets = set(task["dataset_name"].unique())
    expected_datasets = {DATASET_A_NAME, DATASET_B_NAME}
    if observed_datasets != expected_datasets:
        raise ValueError(
            f"Expected datasets {sorted(expected_datasets)}, found {sorted(observed_datasets)}"
        )

    cardinality = labels.sum(axis=1)
    if np.any(cardinality == 0):
        raise ValueError(f"{int((cardinality == 0).sum())} compounds have no pathway labels")
    if np.any((labels != 0) & (labels != 1)):
        raise ValueError("Label matrix contains values other than 0 and 1")

    a_mask = task["dataset_name"].eq(DATASET_A_NAME).to_numpy()
    b_mask = task["dataset_name"].eq(DATASET_B_NAME).to_numpy()
    if not a_mask.any() or not b_mask.any():
        raise ValueError("Both Bao A and Bao B must be present in the pooled dataset")
    if len(task) != 2431:
        raise ValueError(f"Expected the audited 2,431-compound combined PMN task; found {len(task)}")

    print("SCRIPT_VERSION:", SCRIPT_VERSION)
    print("Task:", TASK_NAME)
    print("Bao A compounds:", int(a_mask.sum()))
    print("Bao B external compounds:", int(b_mask.sum()))
    print("Pathway labels:", len(label_cols))
    print("Overall label cardinality:")
    print(pd.Series(cardinality).value_counts().sort_index().to_string())
    print("\nPositive counts in Bao A:")
    for column, count in zip(label_cols, labels[a_mask].sum(axis=0)):
        print(f"{column}: {int(count)}")
    print("\nPositive counts in Bao B external test:")
    for column, count in zip(label_cols, labels[b_mask].sum(axis=0)):
        print(f"{column}: {int(count)}")

    return task, label_cols, labels


def split_file_path(split_dir: str, split_mode: str, split_seed: int) -> Path:
    return Path(split_dir) / f"pmn_combined_{split_mode}_split_seed{split_seed}.tsv"


def assign_saved_split(
    task: pd.DataFrame,
    split_file: Path,
    split_mode: str,
    split_seed: int,
) -> pd.DataFrame:
    if not split_file.exists():
        raise FileNotFoundError(
            f"Audited combined split is missing: {split_file}. Run the split feasibility audit first."
        )
    saved = pd.read_csv(split_file, sep="	", low_memory=False)
    required = {ID_COL, "split"}
    missing = required - set(saved.columns)
    if missing:
        raise ValueError(f"Existing split file lacks columns: {sorted(missing)}")

    saved = saved.copy()
    saved[ID_COL] = saved[ID_COL].astype(str)
    if saved[ID_COL].duplicated().any():
        raise ValueError(f"Existing split contains duplicated {ID_COL} values")
    task_ids = set(task[ID_COL].astype(str))
    saved_ids = set(saved[ID_COL])
    if task_ids != saved_ids:
        raise ValueError(
            f"Split/task ID mismatch: missing={len(task_ids - saved_ids)}, "
            f"unexpected={len(saved_ids - task_ids)}"
        )
    if "split_mode" in saved and not saved["split_mode"].astype(str).eq(split_mode).all():
        raise ValueError(f"Split mode metadata mismatch in {split_file}")
    if "split_seed" in saved and not saved["split_seed"].astype(int).eq(split_seed).all():
        raise ValueError(f"Split seed metadata mismatch in {split_file}")

    result = task.copy()
    indexed = saved.set_index(ID_COL)
    result["split"] = result[ID_COL].map(indexed["split"])
    if result["split"].isna().any():
        raise ValueError("Some task compounds have no split assignment")
    allowed = {"train", "validation", "test"}
    observed = set(result["split"].astype(str).unique())
    if observed != allowed:
        raise ValueError(f"Expected exactly {sorted(allowed)}; found {sorted(observed)}")

    # Carry the audited group identifier forward for independent leakage checks.
    if split_mode in {"scaffold", "cluster"}:
        if "group_id" not in saved.columns:
            raise ValueError(f"Grouped split {split_mode} lacks group_id: {split_file}")
        result["group_id"] = result[ID_COL].map(indexed["group_id"])
        if result["group_id"].isna().any():
            raise ValueError(f"Missing group_id values in {split_file}")
    result["split_mode"] = split_mode
    result["split_seed"] = split_seed
    return result


def validate_split(
    task: pd.DataFrame,
    Y: np.ndarray,
    label_cols: List[str],
    split_mode: str,
    split_seed: int,
):
    print(f"\n{split_mode.capitalize()} combined split seed {split_seed} counts:")
    print(task["split"].value_counts().to_string())

    for split_name in ["train", "validation", "test"]:
        mask = task["split"].eq(split_name).to_numpy()
        if not mask.any():
            raise ValueError(f"{split_mode} seed {split_seed}: empty {split_name} split")
        positive = Y[mask].sum(axis=0)
        negative = mask.sum() - positive
        unsupported = [label_cols[i] for i in range(len(label_cols))
                       if positive[i] == 0 or negative[i] == 0]
        if unsupported:
            raise ValueError(
                f"{split_mode} seed {split_seed} {split_name} has single-class labels: "
                + ", ".join(unsupported)
            )

    if split_mode in {"scaffold", "cluster"}:
        group_sets = [
            set(task.loc[task["split"].eq(name), "group_id"].astype(str))
            for name in ["train", "validation", "test"]
        ]
        overlaps = [
            len(group_sets[0] & group_sets[1]),
            len(group_sets[0] & group_sets[2]),
            len(group_sets[1] & group_sets[2]),
        ]
        if any(overlaps):
            raise RuntimeError(
                f"{split_mode} leakage for seed {split_seed}: "
                f"train-val={overlaps[0]}, train-test={overlaps[1]}, "
                f"val-test={overlaps[2]}"
            )


def split_qc_record(
    task: pd.DataFrame,
    Y: np.ndarray,
    label_cols: List[str],
    split_mode: str,
    split_seed: int,
):
    rows = []
    for split_name in ["train", "validation", "test"]:
        mask = task["split"].eq(split_name).to_numpy()
        counts = Y[mask].sum(axis=0)
        row = {
            "task": TASK_NAME,
            "split_mode": split_mode,
            "split_seed": split_seed,
            "split": split_name,
            "n_compounds": int(mask.sum()),
            "bao_A_compounds": int(task.loc[mask, "dataset_name"].eq(DATASET_A_NAME).sum()),
            "bao_B_compounds": int(task.loc[mask, "dataset_name"].eq(DATASET_B_NAME).sum()),
            "mean_label_cardinality": float(Y[mask].sum(axis=1).mean()),
        }
        for col, count in zip(label_cols, counts):
            row[f"positive_count__{col}"] = int(count)
        rows.append(row)
    return rows


def create_or_load_split(
    task: pd.DataFrame,
    Y: np.ndarray,
    label_cols: List[str],
    split_mode: str,
    split_seed: int,
    args,
) -> pd.DataFrame:
    path = split_file_path(args.split_dir, split_mode, split_seed)
    print(f"\nLoading audited {split_mode} split seed {split_seed}: {path}")
    result = assign_saved_split(task, path, split_mode, split_seed)
    validate_split(result, Y, label_cols, split_mode, split_seed)
    return result


def find_embedding_files(pattern: str, embedding_dir: str):
    embedding_dir = Path(embedding_dir)
    exact = embedding_dir / f"{pattern}.embeddings.npy"
    if exact.exists():
        embedding_path = exact
    else:
        matches = sorted(embedding_dir.glob(f"{pattern}*.embeddings.npy"))
        if not matches:
            raise FileNotFoundError(f"No embedding file for pattern: {pattern}")
        if len(matches) > 1:
            raise ValueError(f"Multiple embedding files for {pattern}: {matches}")
        embedding_path = matches[0]

    stem = embedding_path.name.replace(".embeddings.npy", "")
    metadata_path = embedding_dir / f"{stem}.metadata.tsv"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata: {metadata_path}")
    return stem, embedding_path, metadata_path


def fm_pattern_available(pattern: str, embedding_dir: str) -> Tuple[bool, str]:
    try:
        find_embedding_files(pattern, embedding_dir)
    except (FileNotFoundError, ValueError) as exc:
        return False, str(exc)
    return True, "ok"


def load_aligned_embedding(task: pd.DataFrame, pattern: str, embedding_dir: str):
    name, embedding_path, metadata_path = find_embedding_files(pattern, embedding_dir)
    X_all = np.load(embedding_path, mmap_mode="r")
    metadata = pd.read_csv(metadata_path, sep="\t", low_memory=False)
    if len(metadata) != X_all.shape[0]:
        raise ValueError(f"{name}: metadata and embedding row counts differ")
    if "inchikey" not in metadata.columns:
        raise ValueError(f"{name}: metadata lacks inchikey")

    metadata = metadata.copy()
    metadata["inchikey"] = metadata["inchikey"].astype(str)
    if metadata["inchikey"].duplicated().any():
        raise ValueError(f"{name}: duplicated metadata InChIKeys")

    metadata = metadata.reset_index().rename(columns={"index": "embedding_row"})
    merged = task[["inchikey"]].merge(
        metadata[["inchikey", "embedding_row"]],
        on="inchikey",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    missing = int(merged["embedding_row"].isna().sum())
    if missing:
        raise ValueError(f"{name}: missing embeddings for {missing} task compounds")

    rows = merged["embedding_row"].to_numpy(dtype=int)
    X = np.asarray(X_all[rows], dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError(f"{name}: aligned embedding contains non-finite values")
    print(f"{name}: aligned shape {X.shape}")
    return name, X


def load_fingerprint(path: str, expected_rows: int, feature_name: str):
    feature_path = Path(path)
    if not feature_path.exists():
        raise FileNotFoundError(feature_path)
    X = sparse.load_npz(feature_path).tocsr()
    if X.shape[0] != expected_rows:
        raise ValueError(
            f"{feature_name}: expected {expected_rows} rows, found {X.shape[0]}"
        )
    if X.shape[1] <= 0:
        raise ValueError(f"{feature_name}: invalid shape {X.shape}")
    print(f"{feature_name}: loaded shape {X.shape}")
    return X


def build_feature_specs(args):
    specs = [
        ("morgan_r2_2048", "fingerprint", ("fingerprint", args.morgan_r2_file)),
        ("morgan_r3_2048", "fingerprint", ("fingerprint", args.morgan_r3_file)),
    ]

    for pattern in args.fm_patterns:
        if args.skip_missing_fm:
            available, reason = fm_pattern_available(pattern, args.embedding_dir)
            if not available:
                print(f"Skipping FM pattern {pattern}: {reason}")
                continue
        specs.append((pattern, "dense_embedding", ("embedding", pattern)))

    if not specs:
        raise ValueError("No features selected")
    return specs


def load_feature_matrix(
    task: pd.DataFrame,
    args,
    requested_name: str,
    loader: Tuple[str, str],
):
    if loader[0] == "fingerprint":
        return requested_name, load_fingerprint(
            path=loader[1],
            expected_rows=len(task),
            feature_name=requested_name,
        )
    return load_aligned_embedding(task, loader[1], args.embedding_dir)


def build_model(
    feature_type: str,
    seed: int,
    C: float,
    max_iter: int,
    n_jobs: int,
):
    base = LogisticRegression(
        C=C,
        max_iter=max_iter,
        class_weight="balanced",
        solver="liblinear",
        random_state=seed,
    )
    classifier = OneVsRestClassifier(base, n_jobs=n_jobs)
    if feature_type == "dense_embedding":
        return Pipeline([("scaler", StandardScaler()), ("classifier", classifier)])
    if feature_type == "fingerprint":
        return classifier
    raise ValueError(f"Unknown feature type: {feature_type}")


def probability_metrics(y_true: np.ndarray, y_probability: np.ndarray):
    auprc_values = []
    auroc_values = []
    for label_idx in range(y_true.shape[1]):
        y_label = y_true[:, label_idx]
        p_label = y_probability[:, label_idx]
        valid = np.isfinite(p_label)
        y_label = y_label[valid]
        p_label = p_label[valid]
        if len(np.unique(y_label)) < 2:
            continue
        auprc_values.append(average_precision_score(y_label, p_label))
        auroc_values.append(roc_auc_score(y_label, p_label))
    return {
        "macro_auprc": float(np.mean(auprc_values)) if auprc_values else np.nan,
        "macro_auroc": float(np.mean(auroc_values)) if auroc_values else np.nan,
        "n_valid_auprc_labels": int(len(auprc_values)),
        "n_valid_auroc_labels": int(len(auroc_values)),
    }


def threshold_metrics(y_true: np.ndarray, y_probability: np.ndarray, threshold: float):
    y_pred = (y_probability >= threshold).astype(int)
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "sample_f1": f1_score(y_true, y_pred, average="samples", zero_division=0),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "exact_match_accuracy": accuracy_score(y_true, y_pred),
        "hamming_loss": hamming_loss(y_true, y_pred),
        "mean_true_labels": float(y_true.sum(axis=1).mean()),
        "mean_predicted_labels": float(y_pred.sum(axis=1).mean()),
    }


def compute_metrics(y_true: np.ndarray, y_probability: np.ndarray, threshold: float):
    metrics = threshold_metrics(y_true, y_probability, threshold)
    metrics.update(probability_metrics(y_true, y_probability))
    return metrics


def tune_threshold(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    threshold_grid: Iterable[float],
):
    best_threshold = None
    best_metrics = None
    best_score = -np.inf
    best_cardinality_gap = np.inf
    true_cardinality = float(y_true.sum(axis=1).mean())

    for threshold in threshold_grid:
        metrics = threshold_metrics(y_true, y_probability, threshold)
        score = metrics["macro_f1"]
        cardinality_gap = abs(metrics["mean_predicted_labels"] - true_cardinality)
        if (score > best_score) or (
            np.isclose(score, best_score) and cardinality_gap < best_cardinality_gap
        ):
            best_score = score
            best_threshold = float(threshold)
            best_metrics = metrics
            best_cardinality_gap = cardinality_gap

    return best_threshold, best_metrics


def fit_select_c_and_threshold(
    X,
    Y: np.ndarray,
    train_idx: np.ndarray,
    validation_mask: np.ndarray,
    feature_type: str,
    seed: int,
    C_grid: Iterable[float],
    max_iter: int,
    threshold_grid: Iterable[float],
    n_jobs: int,
):
    y_val = Y[validation_mask]
    best = None
    best_auroc = -np.inf
    best_auprc = -np.inf

    for C in C_grid:
        model = build_model(
            feature_type,
            seed=seed,
            C=float(C),
            max_iter=max_iter,
            n_jobs=n_jobs,
        )
        model.fit(X[train_idx], Y[train_idx])
        val_probability = np.asarray(model.predict_proba(X[validation_mask]), dtype=float)
        pmetrics = probability_metrics(y_val, val_probability)
        auroc = pmetrics["macro_auroc"]
        auprc = pmetrics["macro_auprc"]
        if (auroc > best_auroc) or (np.isclose(auroc, best_auroc) and auprc > best_auprc):
            best = {
                "model": model,
                "selected_C": float(C),
                "validation_probability": val_probability,
                "validation_macro_auprc_for_C": auprc,
                "validation_macro_auroc_for_C": auroc,
            }
            best_auroc = auroc
            best_auprc = auprc

    if best is None:
        raise RuntimeError("No valid model was selected from the C grid")

    tuned_threshold, threshold_val_metrics = tune_threshold(
        y_val, best["validation_probability"], threshold_grid
    )
    best["tuned_threshold"] = tuned_threshold
    best["validation_best_macro_f1_at_threshold"] = threshold_val_metrics["macro_f1"]
    return best


def evaluate_probability_row(
    feature: str,
    feature_type: str,
    model_name: str,
    split_mode: str,
    split_seed: int,
    eval_set: str,
    n_train: int,
    n_eval: int,
    n_labels: int,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    tuned_threshold: float,
    metadata: dict,
):
    row = {
        "task": TASK_NAME,
        "feature": feature,
        "feature_type": feature_type,
        "model": model_name,
        "split_mode": split_mode,
        "split_seed": split_seed,
        "eval_set": eval_set,
        "n_train": int(n_train),
        "n_eval": int(n_eval),
        "n_labels": int(n_labels),
        "threshold_strategy": metadata.get(
            "threshold_strategy",
            "global_threshold_tuned_on_validation_macro_f1",
        ),
        "tuned_threshold": float(tuned_threshold),
    }
    row.update(metadata)
    row.update(compute_metrics(y_true, probabilities, tuned_threshold))
    return row


def add_gain_columns(runs: pd.DataFrame, individual_features: List[str]) -> pd.DataFrame:
    result = runs.copy()
    for metric in ["macro_auprc", "macro_auroc", "macro_f1"]:
        result[f"gain_vs_morgan_r2_{metric}"] = np.nan
        result[f"gain_vs_best_individual_{metric}"] = np.nan

    for (split_mode, split_seed, eval_set), sub in result.groupby(
        ["split_mode", "split_seed", "eval_set"],
        dropna=False,
    ):
        for metric in ["macro_auprc", "macro_auroc", "macro_f1"]:
            morgan_rows = sub[sub["feature"] == "morgan_r2_2048"]
            if morgan_rows.empty:
                continue
            morgan_value = float(morgan_rows[metric].iloc[0])
            individual_values = sub.loc[
                sub["feature"].isin(individual_features), metric
            ].astype(float)
            best_individual = float(individual_values.max())
            mask = (
                result["split_mode"].eq(split_mode)
                & result["split_seed"].eq(split_seed)
                & result["eval_set"].eq(eval_set)
            )
            result.loc[mask, f"gain_vs_morgan_r2_{metric}"] = (
                result.loc[mask, metric] - morgan_value
            )
            result.loc[mask, f"gain_vs_best_individual_{metric}"] = (
                result.loc[mask, metric] - best_individual
            )
    return result


def aggregate_main_statistics(runs: pd.DataFrame) -> pd.DataFrame:
    test = runs[runs["eval_set"] == "test"].copy()
    group_cols = [
        "task",
        "feature",
        "feature_type",
        "model",
        "split_mode",
        "eval_set",
        "n_labels",
        "threshold_strategy",
    ]
    metric_cols = [column for column in PRIMARY_METRICS if column in test.columns]
    metric_cols += [column for column in test.columns if column.startswith("gain_vs_")]

    rows = []
    for keys, sub in test.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row["n_split_replicates"] = int(sub["split_seed"].nunique())
        for metric in metric_cols:
            values = sub[metric].astype(float).to_numpy()
            row[f"{metric}_mean"] = float(np.nanmean(values))
            row[f"{metric}_sd"] = (
                float(np.nanstd(values, ddof=1)) if len(values) > 1 else np.nan
            )
            row[f"{metric}_se"] = (
                row[f"{metric}_sd"] / np.sqrt(len(values))
                if len(values) > 1
                else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    if any(C <= 0 for C in args.C_grid):
        raise ValueError("All --C-grid values must be positive")
    if not all(0.0 < threshold < 1.0 for threshold in args.threshold_grid):
        raise ValueError("All --threshold-grid values must be between 0 and 1")

    task, label_cols, Y = load_task(
        args.metadata_file,
        args.labels_file,
        args.label_columns_file,
    )

    split_qc_rows = []
    experiments = []
    for split_mode in requested_modes(args.split_mode):
        for split_seed in args.split_seeds:
            split_task = create_or_load_split(
                task=task,
                Y=Y,
                label_cols=label_cols,
                split_mode=split_mode,
                split_seed=split_seed,
                args=args,
            )
            split_qc_rows.extend(
                split_qc_record(
                    split_task,
                    Y,
                    label_cols,
                    split_mode,
                    split_seed,
                )
            )
            experiments.append(
                {
                    "split_mode": split_mode,
                    "split_seed": split_seed,
                    "task": split_task,
                }
            )

    feature_specs = build_feature_specs(args)
    feature_matrices = {}
    feature_types = {}
    for requested_name, feature_type, loader in feature_specs:
        print(f"\n=== Loading feature: {requested_name} ===")
        feature_name, X = load_feature_matrix(task, args, requested_name, loader)
        if feature_name in feature_matrices:
            raise ValueError(f"Duplicated resolved feature name: {feature_name}")
        feature_matrices[feature_name] = X
        feature_types[feature_name] = feature_type

    individual_features = list(feature_matrices.keys())
    fm_features = [
        feature
        for feature in individual_features
        if feature not in {"morgan_r2_2048", "morgan_r3_2048"}
    ]

    rows = []
    prediction_payload = {
        "script_version": np.asarray([SCRIPT_VERSION], dtype=object),
        "task": np.asarray([TASK_NAME], dtype=object),
        "label_columns": np.asarray(label_cols, dtype=object),
        "feature_order": np.asarray(individual_features, dtype=object),
    }

    for experiment in experiments:
        split_mode = experiment["split_mode"]
        split_seed = experiment["split_seed"]
        split_task = experiment["task"]

        train_mask = split_task["split"].eq("train").to_numpy()
        validation_mask = split_task["split"].eq("validation").to_numpy()
        test_mask = split_task["split"].eq("test").to_numpy()
        train_idx = np.flatnonzero(train_mask)
        eval_masks = {
            "validation": validation_mask,
            "test": test_mask,
        }

        print(
            f"\n=== Evaluating split_mode={split_mode} "
            f"split_seed={split_seed} ==="
        )
        probability_store = {eval_set: {} for eval_set in eval_masks}

        for feature_name in individual_features:
            X = feature_matrices[feature_name]
            feature_type = feature_types[feature_name]
            selected = fit_select_c_and_threshold(
                X=X,
                Y=Y,
                train_idx=train_idx,
                validation_mask=validation_mask,
                feature_type=feature_type,
                seed=split_seed,
                C_grid=args.C_grid,
                max_iter=args.max_iter,
                threshold_grid=args.threshold_grid,
                n_jobs=args.n_jobs,
            )
            model = selected["model"]
            tuned_threshold = selected["tuned_threshold"]
            metadata = {
                "C_grid": "|".join(str(float(C)) for C in args.C_grid),
                "selected_C": selected["selected_C"],
                "C_selection_metric": "validation_macro_auroc",
                "validation_macro_auprc_for_selected_C": selected[
                    "validation_macro_auprc_for_C"
                ],
                "validation_macro_auroc_for_selected_C": selected[
                    "validation_macro_auroc_for_C"
                ],
                "threshold_strategy": (
                    "global_threshold_tuned_on_validation_macro_f1"
                ),
                "threshold_grid": "|".join(
                    str(float(threshold)) for threshold in args.threshold_grid
                ),
                "validation_best_macro_f1_at_tuned_threshold": selected[
                    "validation_best_macro_f1_at_threshold"
                ],
                "test_partition": "combined_Bao_A_B",
            }

            for eval_set, eval_mask in eval_masks.items():
                if eval_set == "validation":
                    probabilities = selected["validation_probability"]
                else:
                    probabilities = np.asarray(
                        model.predict_proba(X[eval_mask]),
                        dtype=float,
                    )
                probability_store[eval_set][feature_name] = probabilities
                row = evaluate_probability_row(
                    feature=feature_name,
                    feature_type=feature_type,
                    model_name="one_vs_rest_logistic_regression",
                    split_mode=split_mode,
                    split_seed=split_seed,
                    eval_set=eval_set,
                    n_train=int(train_mask.sum()),
                    n_eval=int(eval_mask.sum()),
                    n_labels=Y.shape[1],
                    y_true=Y[eval_mask],
                    probabilities=probabilities,
                    tuned_threshold=tuned_threshold,
                    metadata=metadata,
                )
                rows.append(row)
                print(
                    f"{feature_name:28s} {eval_set:20s} "
                    f"C={selected['selected_C']} thr={tuned_threshold:.2f} "
                    f"AUPRC={row['macro_auprc']:.4f} "
                    f"AUROC={row['macro_auroc']:.4f} "
                    f"macro-F1={row['macro_f1']:.4f}"
                )

        ensemble_specs = []
        if not args.skip_ensembles:
            ensemble_specs = [
                (f"ensemble_morgan_r2_plus_{fm}", ["morgan_r2_2048", fm])
                for fm in fm_features
            ]
            ensemble_specs.append(
                ("ensemble_all_equal_probability", individual_features)
            )

        for ensemble_name, members in ensemble_specs:
            val_probability = np.mean(
                np.stack(
                    [probability_store["validation"][member] for member in members],
                    axis=0,
                ),
                axis=0,
            )
            tuned_threshold, threshold_val_metrics = tune_threshold(
                Y[validation_mask],
                val_probability,
                args.threshold_grid,
            )
            metadata = {
                "C_grid": "base_models_independently_tuned",
                "selected_C": np.nan,
                "C_selection_metric": "base_models_validation_macro_auroc",
                "validation_macro_auprc_for_selected_C": np.nan,
                "validation_macro_auroc_for_selected_C": np.nan,
                "threshold_strategy": (
                    "global_threshold_tuned_on_validation_macro_f1"
                ),
                "threshold_grid": "|".join(
                    str(float(threshold)) for threshold in args.threshold_grid
                ),
                "validation_best_macro_f1_at_tuned_threshold": (
                    threshold_val_metrics["macro_f1"]
                ),
                "ensemble_members": "|".join(members),
                "test_partition": "combined_Bao_A_B",
            }

            for eval_set, eval_mask in eval_masks.items():
                ensemble_probability = np.mean(
                    np.stack(
                        [probability_store[eval_set][member] for member in members],
                        axis=0,
                    ),
                    axis=0,
                )
                row = evaluate_probability_row(
                    feature=ensemble_name,
                    feature_type="probability_ensemble",
                    model_name="equal_weight_probability_average",
                    split_mode=split_mode,
                    split_seed=split_seed,
                    eval_set=eval_set,
                    n_train=int(train_mask.sum()),
                    n_eval=int(eval_mask.sum()),
                    n_labels=Y.shape[1],
                    y_true=Y[eval_mask],
                    probabilities=ensemble_probability,
                    tuned_threshold=tuned_threshold,
                    metadata=metadata,
                )
                rows.append(row)
                probability_store[eval_set][ensemble_name] = ensemble_probability
                print(
                    f"{ensemble_name:48s} {eval_set:20s} "
                    f"thr={tuned_threshold:.2f} "
                    f"AUPRC={row['macro_auprc']:.4f} "
                    f"AUROC={row['macro_auroc']:.4f} "
                    f"macro-F1={row['macro_f1']:.4f}"
                )

        split_key = f"{split_mode}_seed{split_seed}"
        for eval_set, eval_mask in eval_masks.items():
            prediction_payload[f"{split_key}_{eval_set}_ids"] = (
                split_task.loc[eval_mask, ID_COL].astype(str).to_numpy()
            )
            prediction_payload[f"{split_key}_{eval_set}_y_true"] = Y[eval_mask]
            for feature_name, probabilities in probability_store[eval_set].items():
                prediction_payload[
                    f"{split_key}_{eval_set}_{feature_name}_probability"
                ] = probabilities.astype(np.float32)

        gc.collect()

    runs = pd.DataFrame(rows)
    runs = add_gain_columns(runs, individual_features)
    main_stats = aggregate_main_statistics(runs)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_out = output_dir / "pmn_combined_individual_models_repeated_runs.tsv"
    main_out = output_dir / "pmn_combined_individual_models_main_statistics.tsv"
    pred_out = output_dir / "pmn_combined_individual_models_predictions.npz"
    split_qc_out = output_dir / "pmn_combined_individual_models_split_qc.tsv"

    runs.to_csv(runs_out, sep="\t", index=False)
    main_stats.to_csv(main_out, sep="\t", index=False)
    np.savez_compressed(pred_out, **prediction_payload)
    pd.DataFrame(split_qc_rows).to_csv(split_qc_out, sep="\t", index=False)

    print("\nWrote:")
    print(runs_out)
    print(main_out)
    print(pred_out)
    print(split_qc_out)

    if not main_stats.empty:
        print("\n=== Combined-data held-out test statistics ===")
        display_cols = [
            "split_mode",
            "feature",
            "n_split_replicates",
            "macro_auroc_mean",
            "macro_auroc_sd",
            "macro_auroc_se",
            "macro_auprc_mean",
            "macro_f1_mean",
            "macro_f1_se",
        ]
        display_cols = [
            column for column in display_cols if column in main_stats.columns
        ]
        print(
            main_stats.sort_values(
                ["split_mode", "macro_auroc_mean"],
                ascending=[True, False],
            )[display_cols].to_string(index=False)
        )

    for X in feature_matrices.values():
        del X
    gc.collect()


if __name__ == "__main__":
    main()
