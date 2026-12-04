
#!/usr/bin/env python3
"""Compare original and property-matched NP-likeness results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAT_NAME = "np_likeness_full_ensemble_main_statistics.tsv"

MODEL_NAMES = {
    "chemberta_100m_mlm": "ChemBERTa-100M",
    "chemberta_77m_mlm": "ChemBERTa-77M",
    "molformer_c3_1_1b": "MoLFormer",
    "nafm_graph_mean": "NaFM",
    "molclr_gcn": "MolCLR-GCN",
    "molclr_gin": "MolCLR-GIN",
    "graphmvp_gin": "GraphMVP-GIN",
    "molebert_gin": "Mole-BERT",
    "morgan_r2_2048": "Morgan (r=2)",
    "morgan_r3_2048": "Morgan (r=3)",
    "chemeleon": "CheMeleon",
    "moljepa_cls": "Mol-JEPA",
    "mw_logp_rings": "MW + logP + rings",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--original",
        default=f"results/np_likeness/full/{STAT_NAME}",
    )
    p.add_argument(
        "--original-descriptors",
        default=f"results/np_likeness/original_descriptors/{STAT_NAME}",
    )
    p.add_argument(
        "--matched",
        default=f"results/np_likeness/matched/full/{STAT_NAME}",
    )
    p.add_argument("--original-e6", default=f"results/e6/np_likeness/full/{STAT_NAME}")
    p.add_argument("--matched-e6", default=f"results/e6/np_likeness/matched/full/{STAT_NAME}")
    p.add_argument(
        "--output",
        default="results/np_likeness/matched/original_vs_matched_metrics.tsv",
    )
    p.add_argument(
        "--figure",
        default=None,
        help="Optional legacy comparison-only plot; the manuscript uses make_e1_np_likeness_figure.py.",
    )
    return p.parse_args()


def load(path):
    df = pd.read_csv(path, sep="\t")
    df = df[df["feature_type"].ne("probability_ensemble")].copy()
    df = df[df["eval_set"].eq("test")].copy()
    if df.duplicated(["feature", "split_mode"]).any():
        raise ValueError(f"Duplicate E1 statistics: {path}")
    if not df["n_split_replicates"].eq(5).all():
        raise ValueError(f"Incomplete split replicates: {path}")
    return df[["feature", "split_mode", "auroc_mean", "auprc_mean"]]



NEW_FMS = {"chemeleon", "moljepa_cls"}
SEEDS = set(range(2026, 2031))


def load_extension(path):
    d = load(path)
    d = d[d.feature.isin(NEW_FMS)].copy()
    expected = {(f, mode) for f in NEW_FMS for mode in ("random", "scaffold")}
    if len(d) != len(expected) or set(zip(d.feature, d.split_mode)) != expected:
        raise ValueError(f"Incomplete E6 E1 statistics: {path}")
    return d


def check_matched_extension(old_stats, new_stats):
    old_dir, new_dir = Path(old_stats).parent, Path(new_stats).parent
    config_name = "np_likeness_full_ensemble_config.json"
    qc_name = "np_likeness_full_ensemble_split_qc.tsv"
    runs_name = "np_likeness_full_ensemble_repeated_runs.tsv"
    old, new = (json.loads((d / config_name).read_text()) for d in (old_dir, new_dir))
    for k in ("script_version", "task_file", "split_dir", "split_modes", "split_seeds",
              "C_grid", "threshold_grid", "max_iter", "tol", "class_weight"):
        if old[k] != new[k]:
            raise ValueError(f"E1 protocol mismatch: {k}: {old[k]} != {new[k]}")
    if set(new["individual_features"]) != NEW_FMS:
        raise ValueError("E1 extension must contain only CheMeleon and Mol-JEPA")
    a, b = (pd.read_csv(d / qc_name, sep="\t") for d in (old_dir, new_dir))
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    r = pd.read_csv(new_dir / runs_name, sep="\t")
    expected = {(f, mode, seed, part) for f in NEW_FMS
                for mode in ("random", "scaffold") for seed in SEEDS
                for part in ("validation", "test")}
    keys = ["feature", "split_mode", "split_seed", "eval_set"]
    if len(r) != len(expected) or set(r[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Missing, duplicate, or unexpected E1 extension runs")
    if not np.isfinite(r[["auroc", "auprc"]].to_numpy()).all():
        raise ValueError("Nonfinite E1 metrics")
    print("PASS E1 extension: 20 test and 20 validation runs; original matched split QC identical")


def main():
    args = parse_args()

    original = load(args.original)

    if Path(args.original_descriptors).exists():
        desc = load(args.original_descriptors)
        desc = desc[desc["feature"].eq("mw_logp_rings")]
        original = pd.concat(
            [original, desc], ignore_index=True
        ).drop_duplicates(
            ["feature", "split_mode"], keep="last"
        )

    check_matched_extension(args.matched, args.matched_e6)
    original = pd.concat([original, load_extension(args.original_e6)], ignore_index=True)
    matched = pd.concat([load(args.matched), load_extension(args.matched_e6)], ignore_index=True)
    expected = {(f, mode) for f in MODEL_NAMES for mode in ("random", "scaffold")}
    for table in (original, matched):
        if len(table) != len(expected) or set(zip(table.feature, table.split_mode)) != expected:
            raise ValueError("E1 comparison must contain all 13 representations including the three-descriptor control")

    comparison = original.merge(
        matched,
        on=["feature", "split_mode"],
        how="inner",
        suffixes=("_original", "_matched"),
        validate="one_to_one",
    )

    if comparison.empty:
        raise RuntimeError("No features in common.")

    for metric in ("auroc", "auprc"):
        comparison[f"{metric}_difference"] = (
            comparison[f"{metric}_mean_matched"]
            - comparison[f"{metric}_mean_original"]
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    comparison.sort_values(
        ["split_mode", "feature"]
    ).to_csv(output, sep="\t", index=False)

    print("Wrote", output)

    print(
        comparison[
            [
                "feature",
                "split_mode",
                "auroc_mean_original",
                "auroc_mean_matched",
            ]
        ].to_string(index=False)
    )

    if args.figure is None:
        return

    # Optional legacy AUROC-only figure, two vertically stacked panels.
    n_models = comparison["feature"].nunique()

    fig, axs = plt.subplots(
        2, 1,
        figsize=(9.5, max(8, n_models * 0.85 + 3)),
        sharex=True,
        constrained_layout=True,
    )

    for ax, mode in zip(axs, ("random", "scaffold")):
        sub = comparison[
            comparison["split_mode"].eq(mode)
        ].sort_values(
            "auroc_mean_matched", ascending=False
        )

        y = np.arange(len(sub))
        labels = [
            MODEL_NAMES.get(f, f)
            for f in sub["feature"]
        ]

        ax.scatter(
            sub["auroc_mean_original"],
            y - 0.13,
            s=48,
            marker="o",
            color="tab:blue",
            label="Original",
            zorder=3,
        )

        ax.scatter(
            sub["auroc_mean_matched"],
            y + 0.13,
            s=55,
            marker="x",
            linewidths=1.8,
            color="tab:orange",
            label="Property-matched",
            zorder=3,
        )

        ax.axvline(
            0.5,
            linestyle="--",
            linewidth=1,
            color="gray",
            alpha=0.7,
        )

        ax.set_yticks(y, labels=labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.set_xlabel("AUROC")
        ax.set_title(f"{mode.title()} split", fontsize=13)

        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)

    axs[0].tick_params(axis="x", labelbottom=True)
    axs[0].legend(loc="upper left", frameon=False)

    fig_path = Path(args.figure)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Wrote", fig_path)




if __name__ == "__main__":
    main()
