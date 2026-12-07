#!/usr/bin/env python3
"""E8: Natural-product-specific CheMeleon continued pretraining."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TASKS = {
    "np_classification": "NP chemical class",
    "kegg_pathway": "KEGG",
    "pmn_secondary_pathway": "PMN",
}

SPLITS = ["random", "scaffold"]
CORPORA = ["coconut", "pubchem"]

COLORS = {
    "coconut": "#0072B2",
    "pubchem": "#D55E00",
}

LABELS = {
    "coconut": "COCONUT",
    "pubchem": "PubChem",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()

    root = args.project_root.resolve()
    result_dir = root / "results/e8"

    out = args.output_dir or root / "results/figures/supplementary"
    source = out / "source_data"

    out.mkdir(parents=True, exist_ok=True)
    source.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Load downstream replicate-level AUROC results
    # --------------------------------------------------------
    raw = pd.read_csv(
        result_dir / "e8_per_run.tsv",
        sep="\t",
    )

    keys = [
        "task", "split", "corpus",
        "pretrain_seed", "split_seed",
    ]

    assert not raw.duplicated(keys).any()
    assert np.isfinite(raw["auroc"]).all()
    assert raw["auroc"].between(0, 1).all()

    # Check expected experimental coverage.
    expected = {
        (task, split, corpus, pretrain_seed, split_seed)
        for task in TASKS
        for split in SPLITS
        for corpus, seeds in [
            ("original", [-1]),
            ("coconut", [8301, 8302, 8303]),
            ("pubchem", [8301, 8302, 8303]),
        ]
        for pretrain_seed in seeds
        for split_seed in range(2026, 2031)
    }

    assert set(map(tuple, raw[keys].to_numpy())) == expected, \
        "Unexpected E8 experimental coverage"

    # Average downstream seeds within each pretraining seed.
    per_seed = (
        raw.groupby(
            ["task", "split", "corpus", "pretrain_seed"],
            as_index=False,
        )["auroc"]
        .mean()
    )

    assert len(per_seed) == 42

    original = (
        per_seed[per_seed.corpus == "original"]
        [["task", "split", "auroc"]]
        .rename(columns={"auroc": "original_auroc"})
    )

    continued = (
        per_seed[per_seed.corpus.isin(CORPORA)]
        .merge(
            original,
            on=["task", "split"],
            validate="many_to_one",
        )
    )

    # --------------------------------------------------------
    # Panel A: continued pretraining vs original
    # --------------------------------------------------------
    continued["delta_auroc"] = (
        continued["auroc"] - continued["original_auroc"]
    )

    summary_a = (
        continued.groupby(
            ["task", "split", "corpus"],
            as_index=False,
        )
        .agg(
            mean_auroc=("auroc", "mean"),
            original_auroc=("original_auroc", "first"),
            mean=("delta_auroc", "mean"),
            sd=("delta_auroc", "std"),
            n=("delta_auroc", "count"),
        )
    )

    assert summary_a["n"].eq(3).all()

    # --------------------------------------------------------
    # Panel B: paired COCONUT minus PubChem
    # --------------------------------------------------------
    paired = (
        continued.pivot(
            index=["task", "split", "pretrain_seed"],
            columns="corpus",
            values="auroc",
        )
        .reset_index()
    )

    paired.columns.name = None
    paired["delta_auroc"] = (
        paired["coconut"] - paired["pubchem"]
    )

    summary_b = (
        paired.groupby(
            ["task", "split"],
            as_index=False,
        )
        .agg(
            mean=("delta_auroc", "mean"),
            sd=("delta_auroc", "std"),
            n=("delta_auroc", "count"),
        )
    )

    assert summary_b["n"].eq(3).all()

    # Independent QC against existing consolidated results.
    reference = pd.read_csv(
        result_dir / "e8_primary_comparison.tsv",
        sep="\t",
    )

    qc = summary_b.merge(
        reference,
        on=["task", "split"],
        validate="one_to_one",
    )

    assert len(qc) == 6

    np.testing.assert_allclose(
        qc["mean"],
        qc["delta_auroc_mean"],
        atol=1e-10,
        rtol=0,
    )

    np.testing.assert_allclose(
        qc["sd"],
        qc["delta_auroc_sd"],
        atol=1e-10,
        rtol=0,
    )

    # --------------------------------------------------------
    # Publication figure
    # --------------------------------------------------------
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2,
        figsize=(10.0, 4.2),
        sharey=True,
        gridspec_kw={"width_ratios": [1.2, 1]},
    )

    fig.subplots_adjust(
        left=0.21,
        right=0.98,
        top=0.79,
        bottom=0.18,
        wspace=0.18,
    )

    order = [
        (task, split)
        for task in TASKS
        for split in SPLITS
    ]

    y = np.array([0, 1, 2.4, 3.4, 4.8, 5.8])

    tick_labels = [
        f"{TASKS[task]} ({split})"
        for task, split in order
    ]

    # Panel A
    for corpus, offset in zip(CORPORA, [-0.17, 0.17]):
        d = (
            summary_a[summary_a.corpus == corpus]
            .set_index(["task", "split"])
            .loc[order]
        )

        ax_a.barh(
            y + offset,
            d["mean"],
            height=0.29,
            color=COLORS[corpus],
            alpha=0.85,
            label=LABELS[corpus],
            zorder=3,
        )

        ax_a.errorbar(
            d["mean"],
            y + offset,
            xerr=d["sd"],
            fmt="none",
            ecolor=COLORS[corpus],
            capsize=2.5,
            linewidth=1.0,
            zorder=4,
        )

    ax_a.set_title(
        "Continued pretraining",
        fontweight="medium",
    )
    ax_a.set_xlabel(
        r"$\Delta$ macro-AUROC vs. original"
    )
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(tick_labels)

    # Panel B
    d = summary_b.set_index(["task", "split"]).loc[order]

    ax_b.errorbar(
        d["mean"],
        y,
        xerr=d["sd"],
        fmt="o",
        color="#0072B2",
        markersize=5,
        capsize=3,
        linewidth=1.2,
        zorder=4,
    )

    ax_b.set_title(
        "NP-specific vs. general corpus",
        fontweight="medium",
    )

    ax_b.set_xlabel(
        r"$\Delta$ macro-AUROC (COCONUT $-$ PubChem)"
    )

    # Keep the zero line visible in both panels.
    for ax in (ax_a, ax_b):
        ax.axvline(
            0,
            color="0.35",
            linestyle="--",
            linewidth=0.9,
            zorder=1,
        )
        ax.grid(
            axis="x",
            color="0.90",
            linewidth=0.6,
            zorder=0,
        )
        ax.set_axisbelow(True)

        for separator in [1.7, 4.1]:
            ax.axhline(
                separator,
                color="0.85",
                linewidth=0.6,
            )

    ax_a.set_xlim(-0.01, 0.095)
    ax_b.set_xlim(-0.037, 0.007)

    ax_a.set_ylim(y[-1] + 0.6, y[0] - 0.6)
    ax_b.tick_params(axis="y", labelleft=False, length=0)

    # Panel labels
    for ax, label in zip([ax_a, ax_b], ["A", "B"]):
        ax.text(
            -0.04, 1.09,
            label,
            transform=ax.transAxes,
            fontsize=12,
            fontweight="bold",
            va="bottom",
        )

    handles, labels = ax_a.get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.40, 0.98),
        ncol=2,
        frameon=False,
    )

    # --------------------------------------------------------
    # Export figure and source data
    # --------------------------------------------------------
    stem = "chemeleon_continued_pretraining_e8"

    for ext in ["pdf", "png"]:
        path = out / f"{stem}.{ext}"
        fig.savefig(
            path,
            dpi=args.dpi,
            bbox_inches="tight",
            pad_inches=0.1,
        )
        print("Saved:", path)

    tables = {
        "per_pretraining_seed": per_seed,
        "panel_a_per_seed": continued,
        "panel_a_summary": summary_a,
        "panel_b_per_seed": paired,
        "panel_b_summary": summary_b,
    }

    for name, table in tables.items():
        path = source / f"e8_{name}.tsv"
        table.to_csv(path, sep="\t", index=False)
        print("Saved:", path)

    plt.close(fig)

    print("\nPanel A: Continued pretraining vs. original")
    print(summary_a.to_string(index=False))

    print("\nPanel B: COCONUT vs. PubChem")
    print(summary_b.to_string(index=False))

    print("\nPASS: E8 figure generation and numerical QC")


if __name__ == "__main__":
    main()
