#!/usr/bin/env python3
"""E5 extension: rare-label sensitivity for combined-data PMN splits.

Expected inputs from the combined PMN evaluation runner:
  1) repeated-runs TSV with columns:
       split_mode, split_seed, eval_set, feature, macro_auroc
     where eval_set == "test".
  2) predictions NPZ containing:
       feature_order
       label_columns
       {mode}_seed{seed}_test_ids
       {mode}_seed{seed}_test_y_true
       {mode}_seed{seed}_test_{feature}_probability

For each split mode and seed, the script compares:
  - all evaluable pathways (primary 18-label analysis here)
  - pathways with >= min_positives in that seed's test set (E5 sensitivity)

Bootstrap resamples are paired across features within each seed.
The confidence intervals describe compound-level test-set resampling uncertainty;
they do not replace the across-split-seed variability reported by the benchmark.
No model fitting is performed.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--predictions", type=Path,
        default=Path("results/pmn_combined/full/pmn_combined_individual_models_predictions.npz"),
    )
    p.add_argument(
        "--runs", type=Path,
        default=Path("results/pmn_combined/full/pmn_combined_individual_models_repeated_runs.tsv"),
    )
    p.add_argument(
        "--output-dir", type=Path,
        default=Path("results/e5_pmn_combined_rare_labels"),
    )
    p.add_argument("--min-positives", type=int, default=5)
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


def weighted_bootstrap_auc(y, scores, bootstrap_counts):
    """Fast weighted bootstrap AUROC; one-class resamples return NaN."""
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    y_sorted = y[order].astype(np.float64)
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores) != 0) + 1]
    counts = bootstrap_counts[:, order]

    pos = np.add.reduceat(counts * y_sorted, starts, axis=1)
    neg = np.add.reduceat(counts * (1.0 - y_sorted), starts, axis=1)
    concordant = np.sum(
        pos * (np.cumsum(neg, axis=1) - 0.5 * neg), axis=1
    )
    denom = np.sum(pos, axis=1) * np.sum(neg, axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        return np.divide(
            concordant, denom,
            out=np.full(len(denom), np.nan),
            where=denom > 0,
        )


def nan_macro(matrix, mask):
    """Row-wise macro average over the selected pathway columns."""
    if not np.any(mask):
        raise ValueError("No pathways pass the requested support criterion")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(matrix[:, mask], axis=1)


def main():
    args = parse_args()
    if args.min_positives < 2 or args.n_bootstrap < 100:
        raise ValueError("Require --min-positives >= 2 and --n-bootstrap >= 100")

    runs = pd.read_csv(args.runs, sep="\t", low_memory=False)
    required = {"split_mode", "split_seed", "eval_set", "feature", "macro_auroc"}
    if not required.issubset(runs.columns):
        raise ValueError(f"Runs TSV missing columns: {sorted(required - set(runs.columns))}")

    runs = runs.loc[runs["eval_set"].astype(str).eq("test")].copy()
    if runs.empty:
        raise ValueError("No eval_set == 'test' rows found in runs TSV")
    runs["split_seed"] = runs["split_seed"].astype(int)

    key_cols = ["split_mode", "split_seed", "feature"]
    if runs.duplicated(key_cols).any():
        raise ValueError("Duplicate split_mode/split_seed/feature rows in runs TSV")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    with np.load(args.predictions, allow_pickle=True) as saved:
        features = [str(x) for x in saved["feature_order"].tolist()]
        labels = [str(x) for x in saved["label_columns"].tolist()]
        if len(labels) != 18:
            raise ValueError(f"Expected 18 PMN labels; found {len(labels)}")
        if len(features) != len(set(features)):
            raise ValueError("Duplicate feature names in feature_order")
        if any(x.startswith("ensemble_") for x in features):
            raise ValueError(
                "E5 is for standalone representations; remove probability ensembles"
            )
        if set(runs["feature"]) != set(features):
            raise ValueError(
                "Runs TSV feature set does not match NPZ feature_order. "
                f"runs={sorted(set(runs['feature']))}; npz={sorted(features)}"
            )

        support_rows = []
        result_rows = []
        rank_rows = []

        for mode in sorted(runs["split_mode"].astype(str).unique()):
            mode_runs = runs.loc[runs["split_mode"].astype(str).eq(mode)]
            seeds = sorted(mode_runs["split_seed"].unique().tolist())
            if len(seeds) < 2:
                raise ValueError(f"{mode}: expected repeated seeds, found {seeds}")

            # Store each seed's test labels, bootstrap weights, and support masks.
            seed_data = {}
            for seed in seeds:
                prefix = f"{mode}_seed{seed}_test"
                ids_key = f"{prefix}_ids"
                y_key = f"{prefix}_y_true"
                if ids_key not in saved or y_key not in saved:
                    raise KeyError(
                        f"Missing {ids_key} or {y_key} in predictions NPZ"
                    )

                ids = np.asarray(saved[ids_key]).astype(str)
                y = np.asarray(saved[y_key], dtype=int)
                if y.ndim != 2 or y.shape[1] != len(labels):
                    raise ValueError(f"Invalid y_true shape for {prefix}: {y.shape}")
                if len(ids) != len(y) or len(set(ids)) != len(ids):
                    raise ValueError(f"Invalid/duplicated test IDs for {prefix}")
                if not np.isin(y, [0, 1]).all():
                    raise ValueError(f"Non-binary labels in {prefix}")

                positive = y.sum(axis=0)
                negative = len(y) - positive
                full_mask = (positive > 0) & (negative > 0)
                min_mask = (positive >= args.min_positives) & (negative > 0)
                if not full_mask.any() or not min_mask.any():
                    raise ValueError(f"No evaluable pathways for {prefix}")

                rng = np.random.default_rng(args.seed + int(seed))
                weights = rng.multinomial(
                    len(y), np.full(len(y), 1.0 / len(y)),
                    size=args.n_bootstrap,
                )

                seed_data[seed] = {
                    "ids": ids, "y": y, "positive": positive,
                    "negative": negative, "full_mask": full_mask,
                    "min_mask": min_mask, "weights": weights,
                }

                for j, label in enumerate(labels):
                    support_rows.append({
                        "split_mode": mode,
                        "split_seed": seed,
                        "pathway": label,
                        "n_test": len(y),
                        "n_positive": int(positive[j]),
                        "n_negative": int(negative[j]),
                        "evaluable": bool(full_mask[j]),
                        f"retained_min{args.min_positives}": bool(min_mask[j]),
                    })

            for feature in features:
                per_seed = {"all_evaluable": [], "min_positive": []}
                per_seed_boot = {"all_evaluable": [], "min_positive": []}

                for seed in seeds:
                    data = seed_data[seed]
                    y = data["y"]
                    prefix = f"{mode}_seed{seed}_test"
                    pred_key = f"{prefix}_{feature}_probability"
                    if pred_key not in saved:
                        raise KeyError(f"Missing prediction array: {pred_key}")
                    pred = np.asarray(saved[pred_key], dtype=float)

                    if pred.shape != y.shape or not np.isfinite(pred).all():
                        raise ValueError(
                            f"Invalid prediction shape/values for {pred_key}: {pred.shape}"
                        )
                    if np.any((pred < 0) | (pred > 1)):
                        raise ValueError(f"Probabilities outside [0,1] in {pred_key}")

                    point_auc = np.full(len(labels), np.nan)
                    boot_auc = np.full((args.n_bootstrap, len(labels)), np.nan)
                    for j in np.flatnonzero(data["full_mask"]):
                        point_auc[j] = roc_auc_score(y[:, j], pred[:, j])
                        boot_auc[:, j] = weighted_bootstrap_auc(
                            y[:, j], pred[:, j], data["weights"]
                        )

                    # Validate the full-label macro against the benchmark output.
                    point_full = float(np.mean(point_auc[data["full_mask"]]))
                    row = mode_runs.loc[
                        mode_runs["split_seed"].eq(seed)
                        & mode_runs["feature"].eq(feature)
                    ]
                    if len(row) != 1:
                        raise ValueError(
                            f"Expected one run row for {mode}/{seed}/{feature}"
                        )
                    saved_macro = float(row.iloc[0]["macro_auroc"])
                    if not np.isclose(point_full, saved_macro, atol=1e-3, rtol=0):
                        raise ValueError(
                            f"AUROC mismatch for {pred_key}: recomputed={point_full:.6f}, "
                            f"saved={saved_macro:.6f}"
                        )

                    for scenario, mask in [
                        ("all_evaluable", data["full_mask"]),
                        ("min_positive", data["min_mask"]),
                    ]:
                        per_seed[scenario].append(
                            float(np.mean(point_auc[mask]))
                        )
                        per_seed_boot[scenario].append(
                            nan_macro(boot_auc, mask)
                        )

                for scenario in ("all_evaluable", "min_positive"):
                    observed = float(np.mean(per_seed[scenario]))
                    # Each seed has its own held-out compounds; bootstrap within
                    # each test set, then average the five seed-level estimates.
                    boot_by_seed = np.stack(per_seed_boot[scenario], axis=0)
                    boot_mean = np.nanmean(boot_by_seed, axis=0)
                    boot_mean = boot_mean[np.isfinite(boot_mean)]
                    if len(boot_mean) < args.n_bootstrap * 0.95:
                        raise ValueError(
                            f"Too many degenerate bootstrap samples: {mode}/{feature}/{scenario}"
                        )
                    lo, hi = np.percentile(boot_mean, [2.5, 97.5])

                    if scenario == "all_evaluable":
                        n_pathways_min = min(
                            int(d["full_mask"].sum()) for d in seed_data.values()
                        )
                        n_pathways_max = max(
                            int(d["full_mask"].sum()) for d in seed_data.values()
                        )
                    else:
                        n_pathways_min = min(
                            int(d["min_mask"].sum()) for d in seed_data.values()
                        )
                        n_pathways_max = max(
                            int(d["min_mask"].sum()) for d in seed_data.values()
                        )

                    result_rows.append({
                        "split_mode": mode,
                        "feature": feature,
                        "scenario": scenario,
                        "n_seeds": len(seeds),
                        "min_pathways_across_seeds": n_pathways_min,
                        "max_pathways_across_seeds": n_pathways_max,
                        "mean_macro_auroc": observed,
                        "bootstrap_ci95_low": float(lo),
                        "bootstrap_ci95_high": float(hi),
                    })

        support_df = pd.DataFrame(support_rows)
        result_df = pd.DataFrame(result_rows)

        # Compare feature rankings before and after rare-label filtering.
        for mode in sorted(result_df["split_mode"].unique()):
            subset = result_df[result_df["split_mode"].eq(mode)]
            full = subset[subset["scenario"].eq("all_evaluable")].set_index("feature")
            filt = subset[subset["scenario"].eq("min_positive")].set_index("feature")
            joined = full[["mean_macro_auroc"]].join(
                filt[["mean_macro_auroc"]], lsuffix="_all", rsuffix="_min"
            )
            joined["rank_all"] = joined["mean_macro_auroc_all"].rank(
                ascending=False, method="average"
            )
            joined["rank_min_positive"] = joined["mean_macro_auroc_min"].rank(
                ascending=False, method="average"
            )
            joined["rank_change"] = (
                joined["rank_min_positive"] - joined["rank_all"]
            )
            rho = spearmanr(
                joined["mean_macro_auroc_all"],
                joined["mean_macro_auroc_min"],
            ).statistic
            joined["spearman_rank_correlation_with_all_labels"] = rho
            joined["split_mode"] = mode
            rank_rows.append(joined.reset_index())

    support_df.to_csv(
        args.output_dir / "pmn_combined_test_label_support.tsv",
        sep="\t", index=False,
    )
    result_df.to_csv(
        args.output_dir / "pmn_combined_rare_label_sensitivity.tsv",
        sep="\t", index=False, float_format="%.6f",
    )
    pd.concat(rank_rows, ignore_index=True).to_csv(
        args.output_dir / "pmn_combined_rare_label_rank_sensitivity.tsv",
        sep="\t", index=False, float_format="%.6f",
    )

    print("Wrote:")
    print(args.output_dir / "pmn_combined_test_label_support.tsv")
    print(args.output_dir / "pmn_combined_rare_label_sensitivity.tsv")
    print(args.output_dir / "pmn_combined_rare_label_rank_sensitivity.tsv")
    print(
        "Bootstrap CI: 2.5th–97.5th percentiles from 1,000 compound-level "
        "resamples within each seed's test set, averaged across seeds."
    )


if __name__ == "__main__":
    main()
