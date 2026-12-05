#!/usr/bin/env python3
"""Generate the main PlantCyc reaction-neighbor figure from E6-consolidated results.

The input combines the original benchmark representations with CheMeleon and
Mol-JEPA after the E6 split/protocol QC. It contains test AUROCs for five
independent split seeds, three negative-set variants, and two split schemes.
Sample-efficiency curves are generated separately.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    NEGATIVE_LABELS,
    SPLIT_LABELS,
    assert_finite,
    assert_unique,
    configure_matplotlib,
    feature_label,
    ordered_features,
    parse_formats,
    read_tsv,
    resolve_paths,
    save_figure,
    set_panel_label,
    stable_jitter,
    uncertainty_half_width,
    write_source_data,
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
EXPECTED_SEEDS = {2026, 2027, 2028, 2029, 2030}
EXPECTED_VARIANTS = {"easy", "mixed", "hard"}
EXPECTED_SPLITS = {"random", "scaffold_pair"}


def load_full_results(project_root: Path) -> pd.DataFrame:
    result_path = project_root / "results/e6/consolidated/e6_all_models_per_seed.tsv"
    qc_path = project_root / "results/e6/consolidated/e6_qc.tsv"

    qc = read_tsv(qc_path, ["task", "conditions", "status"])
    task_qc = qc.loc[qc["task"].eq("plantcyc_reaction_neighbor")]
    if len(task_qc) != 1 or task_qc.iloc[0]["status"] != "PASS":
        raise ValueError("E6 PlantCyc full-data QC is missing or did not pass")
    if int(task_qc.iloc[0]["conditions"]) != 6:
        raise ValueError("E6 PlantCyc QC does not report all six split/variant conditions")

    data = read_tsv(
        result_path,
        ["task", "split", "condition", "split_seed", "feature", "auroc"],
    )
    data = data.loc[data["task"].eq("plantcyc_reaction_neighbor")].copy()
    if data.empty:
        raise ValueError(f"No PlantCyc rows found in {result_path}")

    data["split_seed"] = pd.to_numeric(data["split_seed"], errors="raise").astype(int)
    data["auroc"] = pd.to_numeric(data["auroc"], errors="raise")
    data = data.rename(columns={"split": "split_scheme", "condition": "negative_variant"})
    data["eval_set"] = "test"  # E6 consolidated per-seed table contains test-set metrics only.

    features = set(data["feature"].astype(str))
    missing_features = EXPECTED_FEATURES - features
    if missing_features:
        raise ValueError(f"E6 PlantCyc results are missing representations: {sorted(missing_features)}")
    if not EXPECTED_VARIANTS.issubset(set(data["negative_variant"])):
        raise ValueError("E6 PlantCyc results are missing a negative-set variant")
    if not EXPECTED_SPLITS.issubset(set(data["split_scheme"])):
        raise ValueError("E6 PlantCyc results are missing a split scheme")

    assert_unique(
        data,
        ["feature", "negative_variant", "split_scheme", "split_seed"],
        "E6 PlantCyc full-data test results",
    )
    assert_finite(data, ["auroc"], "E6 PlantCyc full-data test results")

    observed_seeds = set(data["split_seed"])
    if observed_seeds != EXPECTED_SEEDS:
        raise ValueError(f"Unexpected PlantCyc split seeds: {sorted(observed_seeds)}")
    counts = data.groupby(["feature", "negative_variant", "split_scheme"]).size()
    if not counts.eq(len(EXPECTED_SEEDS)).all():
        raise ValueError("Each PlantCyc representation/variant/split must have exactly five seeds")

    expected_rows = len(EXPECTED_FEATURES) * len(EXPECTED_VARIANTS) * len(EXPECTED_SPLITS) * len(EXPECTED_SEEDS)
    if len(data) != expected_rows:
        raise ValueError(f"Expected {expected_rows} PlantCyc rows, found {len(data)}")
    return data


def plot_negative_panel(
    ax,
    data: pd.DataFrame,
    feature_order: list[str],
    negative_variant: str,
) -> pd.DataFrame:
    subset = data[data["negative_variant"] == negative_variant].copy()
    split_order = ("random", "scaffold_pair")
    split_colors = {"random": "0.15", "scaffold_pair": "0.60"}
    offsets = {"random": -0.10, "scaffold_pair": 0.10}
    rows: list[dict] = []

    for y_index, feature in enumerate(feature_order):
        for split in split_order:
            current = subset[(subset["feature"] == feature) & (subset["split_scheme"] == split)]
            if current.empty:
                continue
            y_center = y_index + offsets[split]
            jitter = stable_jitter(current["split_seed"].tolist(), width=0.035)
            ax.scatter(
                current["auroc"],
                np.full(len(current), y_center) + jitter,
                s=12,
                facecolors="none",
                edgecolors=split_colors[split],
                linewidths=0.65,
                alpha=0.8,
                zorder=2,
            )
            mean = float(current["auroc"].mean())
            sd = float(current["auroc"].std(ddof=1)) if len(current) > 1 else 0.0
            n = int(len(current))
            se = sd / np.sqrt(n) if n else 0.0
            half_width = float(
                uncertainty_half_width(
                    pd.DataFrame({"sd": [sd], "se": [se], "n": [n]}), "ci95"
                )[0]
            )
            ax.errorbar(
                mean,
                y_center,
                xerr=half_width,
                fmt="o",
                color=split_colors[split],
                markerfacecolor=split_colors[split],
                markeredgecolor="white",
                markeredgewidth=0.4,
                capsize=2.2,
                linewidth=1.0,
                markersize=4.5,
                label=SPLIT_LABELS[split] if y_index == 0 else None,
                zorder=3,
            )
            rows.append(
                {
                    "feature": feature,
                    "feature_label": feature_label(feature),
                    "negative_variant": negative_variant,
                    "split_scheme": split,
                    "metric": "auroc",
                    "mean": mean,
                    "sd": sd,
                    "se": se,
                    "n": n,
                    "uncertainty": "ci95",
                    "uncertainty_half_width": half_width,
                }
            )

    ax.axvline(0.5, color="0.65", linestyle=":", linewidth=0.8)
    ax.set_yticks(range(len(feature_order)))
    ax.set_yticklabels([feature_label(feature) for feature in feature_order])
    ax.invert_yaxis()
    ax.set_xlabel("AUROC")
    ax.set_title(NEGATIVE_LABELS[negative_variant])
    ax.grid(axis="x", color="0.90", linewidth=0.6)
    ax.set_axisbelow(True)
    return pd.DataFrame(rows)


def make_figure(
    project_root: Path,
    output_dir: Path | None = None,
    formats: tuple[str, ...] = ("pdf", "png"),
    dpi: int = 600,
) -> list[Path]:
    paths = resolve_paths(__file__, project_root, output_dir)
    configure_matplotlib()
    data = load_full_results(paths.project_root)
    features = ordered_features(data["feature"])
    variants = [variant for variant in ("easy", "mixed", "hard") if variant in set(data["negative_variant"])]

    fig, axes = plt.subplots(
        1,
        len(variants),
        figsize=(7.35, 5.2),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    if len(variants) == 1:
        axes = [axes]

    sources: list[pd.DataFrame] = []
    for panel_index, (ax, variant) in enumerate(zip(axes, variants)):
        sources.append(plot_negative_panel(ax, data, features, variant))
        set_panel_label(ax, chr(ord("A") + panel_index))
        if panel_index > 0:
            ax.tick_params(labelleft=False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)

    source = pd.concat(sources, ignore_index=True)
    write_source_data(source, paths.source_data_dir / "plantcyc_reaction_neighbor_main_source_data.tsv")
    write_source_data(data, paths.source_data_dir / "plantcyc_reaction_neighbor_raw.tsv")
    return save_figure(fig, paths.output_dir / "plantcyc_reaction_neighbor_main", formats, dpi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--formats", default="pdf,png")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    project_root = args.project_root or Path(__file__).resolve().parents[3]
    outputs = make_figure(project_root, args.output_dir, parse_formats(args.formats), args.dpi)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
