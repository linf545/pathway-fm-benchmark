#!/usr/bin/env python3
"""Plot PlantCyc reaction-neighbor sample-efficiency results after E6 consolidation.

The consolidated E6 learning-curve table contains the original ten benchmark
representations plus CheMeleon and Mol-JEPA. For each model, negative-set
variant, split scheme, and training size, AUROC is averaged across sampling
replicates within each split seed; the plotted 95% Student-t interval is then
calculated across the five independent split seeds.

By default, generate the mixed-negative figure used in the main manuscript.
Use --variants easy hard to generate the corresponding supplementary plots.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (
    assert_finite,
    assert_unique,
    configure_matplotlib,
    feature_style,
    ordered_features,
    read_tsv,
    save_figure,
    uncertainty_half_width,
)

EXPECTED_FEATURES = {
    "morgan_r2_2048",
    "morgan_r3_2048",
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
}
EXPECTED_VARIANTS = {"easy", "mixed", "hard"}
EXPECTED_SPLITS = {"random", "scaffold_pair"}
EXPECTED_SIZES = {10, 30, 100, 300, 1000, 3000}

DISPLAY_NAME = {
    "morgan_r2_2048": "Morgan r2",
    "morgan_r3_2048": "Morgan r3",
    "chemberta_77m_mlm": "ChemBERTa-77M",
    "chemberta_100m_mlm": "ChemBERTa-100M",
    "molformer_c3_1_1b": "MolFormer",
    "nafm_graph_mean": "NaFM",
    "molclr_gcn": "MolCLR-GCN",
    "molclr_gin": "MolCLR-GIN",
    "graphmvp_gin": "GraphMVP-GIN",
    "molebert_gin": "Mole-BERT-GIN",
    "chemeleon": "CheMeleon",
    "moljepa_cls": "Mol-JEPA",
}

SPLIT_LABEL = {
    "random": "Random split",
    "scaffold_pair": "Scaffold-pair split",
}

VARIANT_LABEL = {
    "easy": "Easy negatives",
    "mixed": "Mixed negatives",
    "hard": "Hard negatives",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-tsv",
        type=Path,
        default=Path("results/e6/sample_efficiency_consolidated/e6_efficiency_learning_curves.tsv"),
    )
    parser.add_argument(
        "--qc-tsv",
        type=Path,
        default=Path("results/e6/sample_efficiency_consolidated/e6_efficiency_qc.tsv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures/main"))
    parser.add_argument("--source-data-dir", type=Path, default=Path("results/figures/source_data"))
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["mixed"],
        choices=["easy", "mixed", "hard"],
        help="Negative variants to plot. Defaults to mixed for the main manuscript.",
    )
    parser.add_argument(
        "--metric",
        default="auroc",
        choices=["auroc", "auprc"],
        help="Metric to plot; AUROC is the default manuscript view.",
    )
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"])
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--xscale", default="log", choices=["log", "linear"])
    parser.add_argument("--legend-columns", type=int, default=3)
    return parser.parse_args()


def load_summary(path: Path, qc_path: Path) -> pd.DataFrame:
    qc = read_tsv(qc_path, ["task", "status", "original_models", "e6_models", "n_split_seeds"])
    task_qc = qc.loc[qc["task"].eq("plantcyc")]
    if len(task_qc) != 1 or task_qc.iloc[0]["status"] != "PASS":
        raise ValueError("E6 PlantCyc sample-efficiency QC is missing or did not pass")
    record = task_qc.iloc[0]
    if int(record["original_models"]) != 10 or int(record["e6_models"]) != 2 or int(record["n_split_seeds"]) != 5:
        raise ValueError("E6 PlantCyc sample-efficiency QC does not match the expected 10+2 models and five split seeds")

    frame = read_tsv(
        path,
        [
            "task", "split", "condition", "requested_n", "feature", "n_units",
            "auroc_mean", "auroc_sd", "auprc_mean", "auprc_sd",
            "n_convergence_warnings",
        ],
    )
    frame = frame.loc[frame["task"].eq("plantcyc")].copy()
    if frame.empty:
        raise ValueError(f"No PlantCyc rows found in {path}")

    frame["requested_n"] = pd.to_numeric(frame["requested_n"], errors="raise").astype(int)
    frame["n_units"] = pd.to_numeric(frame["n_units"], errors="raise").astype(int)
    frame["n_convergence_warnings"] = pd.to_numeric(frame["n_convergence_warnings"], errors="raise").astype(int)
    for metric in ("auroc", "auprc"):
        frame[f"{metric}_mean"] = pd.to_numeric(frame[f"{metric}_mean"], errors="raise")
        frame[f"{metric}_sd"] = pd.to_numeric(frame[f"{metric}_sd"], errors="raise")
        assert_finite(frame, [f"{metric}_mean", f"{metric}_sd"], f"PlantCyc sample-efficiency {metric}")

    features = set(frame["feature"].astype(str))
    missing_features = EXPECTED_FEATURES - features
    if missing_features:
        raise ValueError(f"E6 PlantCyc sample-efficiency results are missing representations: {sorted(missing_features)}")
    if not EXPECTED_VARIANTS.issubset(set(frame["condition"])):
        raise ValueError("E6 PlantCyc sample-efficiency results are missing a negative-set variant")
    if not EXPECTED_SPLITS.issubset(set(frame["split"])):
        raise ValueError("E6 PlantCyc sample-efficiency results are missing a split scheme")
    if set(frame["requested_n"]) != EXPECTED_SIZES:
        raise ValueError(f"Unexpected PlantCyc training sizes: {sorted(set(frame['requested_n']))}")
    if not frame["n_units"].eq(5).all():
        raise ValueError("PlantCyc learning curves must summarize five independent split seeds")
    if not frame["n_convergence_warnings"].eq(0).all():
        raise ValueError("PlantCyc sample-efficiency results contain convergence warnings")

    assert_unique(
        frame,
        ["feature", "split", "condition", "requested_n"],
        "E6 PlantCyc sample-efficiency summary",
    )
    expected_rows = len(EXPECTED_FEATURES) * len(EXPECTED_VARIANTS) * len(EXPECTED_SPLITS) * len(EXPECTED_SIZES)
    if len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows} PlantCyc learning-curve rows, found {len(frame)}")
    return frame


def filter_plot_table(frame: pd.DataFrame, variant: str, metric: str) -> pd.DataFrame:
    plot = frame.loc[
        frame["condition"].astype(str).eq(variant)
        & frame["split"].astype(str).isin(EXPECTED_SPLITS)
    ].copy()
    if plot.empty:
        raise ValueError(f"No rows found for negative variant '{variant}'")

    mean_col = f"{metric}_mean"
    sd_col = f"{metric}_sd"
    plot[f"{metric}_se"] = plot[sd_col] / np.sqrt(plot["n_units"])
    half_width = uncertainty_half_width(
        pd.DataFrame(
            {
                "sd": plot[sd_col].to_numpy(dtype=float),
                "se": plot[f"{metric}_se"].to_numpy(dtype=float),
                "n": plot["n_units"].to_numpy(dtype=float),
            }
        ),
        "ci95",
    )
    plot[f"{metric}_ci95_low"] = np.clip(plot[mean_col].to_numpy(dtype=float) - half_width, 0.0, 1.0)
    plot[f"{metric}_ci95_high"] = np.clip(plot[mean_col].to_numpy(dtype=float) + half_width, 0.0, 1.0)
    plot["split_scheme"] = plot["split"]
    plot["negative_variant"] = plot["condition"]
    plot["requested_n_train"] = plot["requested_n"]
    return plot.sort_values(["feature", "split_scheme", "requested_n_train"])


def export_source_data(plot: pd.DataFrame, metric: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "feature", "split_scheme", "negative_variant", "requested_n_train",
        f"{metric}_mean", f"{metric}_sd", f"{metric}_se",
        f"{metric}_ci95_low", f"{metric}_ci95_high",
        "n_units", "n_convergence_warnings",
    ]
    out = plot[cols].copy()
    out.insert(1, "feature_display_name", out["feature"].map(lambda x: DISPLAY_NAME.get(x, x)))
    out.insert(3, "split_display_name", out["split_scheme"].map(lambda x: SPLIT_LABEL.get(x, x)))
    out.insert(5, "negative_variant_display_name", out["negative_variant"].map(lambda x: VARIANT_LABEL.get(x, x)))
    out.to_csv(path, sep="\t", index=False)


def plot_metric_panel(ax, subset: pd.DataFrame, feature_order: list[str], metric: str, xscale: str) -> None:
    for feature in feature_order:
        one = subset[subset["feature"].astype(str).eq(feature)].copy()
        if one.empty:
            continue
        x = one["requested_n_train"].to_numpy(dtype=float)
        y = one[f"{metric}_mean"].to_numpy(dtype=float)
        y_low = one[f"{metric}_ci95_low"].to_numpy(dtype=float)
        y_high = one[f"{metric}_ci95_high"].to_numpy(dtype=float)
        style = feature_style(feature)
        color = style["color"]
        marker = style["marker"]
        label = DISPLAY_NAME.get(feature, feature)
        ax.plot(
            x, y, marker=marker, label=label,
            linewidth=1.7, markersize=5.0, color=color,
            linestyle=style["linestyle"],
        )
        if np.all(np.isfinite(y_low)) and np.all(np.isfinite(y_high)):
            ax.fill_between(x, y_low, y_high, alpha=0.15, linewidth=0, color=color)

    ax.set_xscale(xscale)
    ax.set_xlabel("Training pairs")
    ax.set_ylabel({"auroc": "AUROC", "auprc": "AUPRC"}[metric])
    ax.grid(True, which="major", alpha=0.25, linewidth=0.6)
    ax.grid(True, which="minor", alpha=0.12, linewidth=0.4)
    ax.set_axisbelow(True)

    finite = pd.concat([subset[f"{metric}_ci95_low"], subset[f"{metric}_ci95_high"]], ignore_index=True)
    finite = pd.to_numeric(finite, errors="coerce")
    finite = finite[np.isfinite(finite.to_numpy())]
    if len(finite) > 0:
        ymin = max(0.0, float(finite.min()) - 0.03)
        ymax = min(1.0, float(finite.max()) + 0.03)
        if ymax - ymin < 0.15:
            midpoint = 0.5 * (ymin + ymax)
            ymin = max(0.0, midpoint - 0.08)
            ymax = min(1.0, midpoint + 0.08)
        ax.set_ylim(ymin, ymax)


def make_variant_figure(plot: pd.DataFrame, variant: str, args: argparse.Namespace):
    feature_order = ordered_features(plot["feature"])
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), sharey=True, constrained_layout=False)
    split_order = ["random", "scaffold_pair"]
    panel_labels = ["A", "B"]
    for ax, split_scheme, panel_label in zip(axes, split_order, panel_labels):
        subset = plot[plot["split_scheme"].astype(str).eq(split_scheme)].copy()
        if subset.empty:
            raise ValueError(f"No rows found for split scheme {split_scheme} in variant {variant}")
        plot_metric_panel(ax, subset, feature_order, args.metric, args.xscale)
        ax.text(0.02, 0.98, panel_label, transform=ax.transAxes, ha="left", va="top", fontsize=11, fontweight="bold")
        ax.text(0.5, -0.28, SPLIT_LABEL[split_scheme], transform=ax.transAxes, ha="center", va="top", fontsize=10)
        if args.xscale == "log":
            ticks = sorted(subset["requested_n_train"].astype(int).unique())
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(v) for v in ticks])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03),
        ncol=args.legend_columns, frameon=False, fontsize=8.5,
        handlelength=2.0, columnspacing=1.0,
    )
    fig.subplots_adjust(left=0.08, right=0.995, bottom=0.27, top=0.75, wspace=0.15)
    return fig


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    summary = load_summary(args.summary_tsv, args.qc_tsv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.source_data_dir.mkdir(parents=True, exist_ok=True)

    for variant in args.variants:
        plot = filter_plot_table(summary, variant=variant, metric=args.metric)
        fig = make_variant_figure(plot, variant, args)
        # Keep the existing manuscript filename for the mixed-negative figure.
        stem_name = (
            "plantcyc_reaction_neighbor_sample_efficiency"
            if variant == "mixed"
            else f"plantcyc_reaction_neighbor_sample_efficiency_{variant}"
        )
        if args.metric != "auroc":
            stem_name = f"{stem_name}_{args.metric}"
        output_stem = args.output_dir / stem_name
        outputs = save_figure(fig, output_stem, args.formats, args.dpi)
        for output in outputs:
            print(f"Saved figure: {output}")

        source_suffix = "" if args.metric == "auroc" else f"_{args.metric}"
        source_path = args.source_data_dir / f"plantcyc_reaction_neighbor_sample_efficiency_{variant}{source_suffix}_source_data.tsv"
        export_source_data(plot, metric=args.metric, path=source_path)
        print(f"Saved source data: {source_path}")
        plt.close(fig)


if __name__ == "__main__":
    main()
