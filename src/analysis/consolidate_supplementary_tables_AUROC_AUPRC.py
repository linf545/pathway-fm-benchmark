from pathlib import Path
import pandas as pd

ROOT = Path("results/e6")
OUT = Path("results/supplementary_data")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = {2026, 2027, 2028, 2029, 2030}

TASK_ORDER = {
    "np_likeness": 0,
    "np_classification": 1,
    "pmn_secondary_pathway": 2,
    "kegg_pathway": 3,
    "plantcyc_reaction_neighbor": 4,
}

MODEL_NAMES = {
    "morgan_r2_2048": "Morgan r2",
    "morgan_r3_2048": "Morgan r3",
    "chemberta_77m_mlm": "ChemBERTa-77M",
    "chemberta_100m_mlm": "ChemBERTa-100M",
    "molformer_c3_1_1b": "MolFormer",
    "molclr_gcn": "MolCLR-GCN",
    "molclr_gin": "MolCLR-GIN",
    "graphmvp_gin": "GraphMVP-GIN",
    "molebert_gin": "Mole-BERT-GIN",
    "nafm_graph_mean": "NaFM",
    "chemeleon": "CheMeleon",
    "moljepa_cls": "Mol-JEPA",
}

# ============================================================
# Table 1: Numerical benchmark performance
# ============================================================

performance = pd.read_csv(
    ROOT / "consolidated/e6_all_models_summary.tsv",
    sep="\t"
)

keys = ["task", "split", "condition", "feature"]

assert len(performance) == 168
assert performance["feature"].nunique() == 12
assert not performance.duplicated(keys).any()
assert (performance["n_seeds"] == 5).all()

metrics = [
    "auroc_mean", "auroc_sd",
    "auprc_mean", "auprc_sd"
]

assert performance[metrics].notna().all().all()

for col in metrics:
    assert performance[col].between(0, 1).all()

performance["representation"] = (
    performance["feature"]
    .map(MODEL_NAMES)
    .fillna(performance["feature"])
)

performance["_task_order"] = performance["task"].map(TASK_ORDER)

performance = performance.sort_values(
    ["_task_order", "split", "condition", "auroc_mean"],
    ascending=[True, True, True, False]
)

performance = performance[
    [
        "task", "split", "condition",
        "representation", "feature", "n_seeds",
        "auroc_mean", "auroc_sd",
        "auprc_mean", "auprc_sd",
    ]
]

performance_export = performance.copy()

mask = performance_export["task"].eq(
    "plantcyc_reaction_neighbor"
)

performance_export.loc[mask, "task"] = (
    performance_export.loc[mask, "task"] + "_" +
    performance_export.loc[mask, "condition"]
)

performance_export = performance_export.drop(
    columns=["condition", "n_seeds"]
)

performance_export.to_csv(
    OUT / "benchmark_performance.tsv",
    sep="\t",
    index=False,
    float_format="%.6f"
)

print("Performance table:", len(performance), "rows")

# ============================================================
# Table 2: Class prevalence
# ============================================================

records = []


def add(task, mode, condition, seed, partition,
        label, n, positive):

    n = int(n)
    positive = int(positive)

    assert n > 0
    assert 0 <= positive <= n

    records.append({
        "task": task,
        "split_mode": mode,
        "condition": condition,
        "split_seed": int(seed),
        "partition": partition,
        "label": label,
        "n_samples": n,
        "n_positive": positive,
        "n_negative": n - positive,
    })


# ------------------------------------------------------------
# NP-likeness
# ------------------------------------------------------------

df = pd.read_csv(
    ROOT / "np_likeness/full/"
           "np_likeness_full_ensemble_split_qc.tsv",
    sep="\t"
)

for _, r in df.iterrows():
    for label, col in [
        ("Natural product", "n_positive"),
        ("Synthetic compound", "n_negative"),
    ]:
        add(
            "np_likeness",
            r["split_mode"],
            "all",
            r["split_seed"],
            r["split"],
            label,
            r["n_compounds"],
            r[col],
        )


# ------------------------------------------------------------
# NP chemical-class prediction
# Class counts follow the numeric label-column order.
# ------------------------------------------------------------

df = pd.read_csv(
    ROOT / "np_classification/full/"
           "npclassification_split_qc.tsv",
    sep="\t"
)

for _, r in df.iterrows():
    counts = [int(x) for x in r["class_counts"].split("|")]

    assert len(counts) == 7
    assert sum(counts) == r["n_rows"]

    for i, count in enumerate(counts, start=1):
        add(
            "np_classification",
            r["split"],
            "all",
            r["split_seed"],
            r["eval_set"],
            f"label_{i}",
            r["n_rows"],
            count,
        )


# ------------------------------------------------------------
# PMN and KEGG multilabel pathway prediction
# ------------------------------------------------------------

for task in ["pmn_secondary_pathway", "kegg_pathway"]:

    df = pd.read_csv(
        ROOT / task / "full" /
        f"{task}_full_ensemble_split_qc.tsv",
        sep="\t"
    )

    label_cols = [
        c for c in df.columns
        if c.startswith("positive_count__")
    ]

    expected = 18 if task == "pmn_secondary_pathway" else 11
    assert len(label_cols) == expected

    for _, r in df.iterrows():
        for col in label_cols:
            add(
                task,
                r["split_mode"],
                "all",
                r["split_seed"],
                r["split"],
                col.removeprefix("positive_count__"),
                r["n_compounds"],
                r[col],
            )


# ------------------------------------------------------------
# PlantCyc reaction-neighbor prediction
# The sample unit is a molecular pair, not a molecule.
# ------------------------------------------------------------

df = pd.read_csv(
    ROOT / "plantcyc_reaction_neighbor/full/"
           "reaction_neighbor_split_qc.tsv",
    sep="\t"
)

# Exclude rows describing overlap between partitions.
df = df[df["n_pairs"].notna()]

for _, r in df.iterrows():
    for label, col in [
        ("Reaction neighbor", "n_positive"),
        ("Non-neighbor", "n_negative"),
    ]:
        add(
            "plantcyc_reaction_neighbor",
            r["split_scheme"],
            r["negative_variant"],
            r["split_seed"],
            r["split"],
            label,
            r["n_pairs"],
            r[col],
        )


# ============================================================
# Consolidate and validate prevalence
# ============================================================

prevalence = pd.DataFrame(records)

prevalence["partition"] = prevalence["partition"].replace(
    {"val": "validation"}
)

group_cols = [
    "task", "split_mode", "condition", "split_seed", "label"
]

assert set(prevalence["split_seed"]) == SEEDS

assert not prevalence.duplicated(
    group_cols + ["partition"]
).any()

# Calculate full-dataset counts independently for every split.
overall = (
    prevalence.groupby(group_cols, as_index=False)
    [["n_samples", "n_positive", "n_negative"]]
    .sum()
)

overall["partition"] = "all"

# Verify dataset counts agree across repeated splits.
invariance = (
    overall.groupby(["task", "condition", "label"])
    [["n_samples", "n_positive", "n_negative"]]
    .nunique()
)

if (invariance > 1).any().any():
    print("WARNING: Some overall counts vary across splits.")
    print(invariance[(invariance > 1).any(axis=1)])

prevalence = pd.concat(
    [overall, prevalence], ignore_index=True
)

prevalence["prevalence"] = (
    prevalence["n_positive"] / prevalence["n_samples"]
)

prevalence["prevalence_pct"] = (
    100 * prevalence["prevalence"]
)

prevalence["sample_unit"] = "molecule"

prevalence.loc[
    prevalence["task"] == "plantcyc_reaction_neighbor",
    "sample_unit"
] = "molecular pair"

prevalence["_task_order"] = prevalence["task"].map(TASK_ORDER)

prevalence = prevalence.sort_values(
    [
        "_task_order", "condition", "split_mode",
        "split_seed", "partition", "label"
    ]
).drop(columns="_task_order")

prevalence_export = prevalence.copy()

mask = prevalence_export["task"].eq(
    "plantcyc_reaction_neighbor"
)

prevalence_export.loc[mask, "task"] = (
    prevalence_export.loc[mask, "task"] + "_" +
    prevalence_export.loc[mask, "condition"]
)

prevalence_export = prevalence_export.drop(
    columns=["condition", "prevalence", "sample_unit"]
)

prevalence_export.to_csv(
    OUT / "benchmark_class_prevalence.tsv",
    sep="\t",
    index=False,
    float_format="%.6f"
)

print("Prevalence table:", len(prevalence), "rows")

# ============================================================
# Summary for manual review
# ============================================================

print("\n=== PERFORMANCE COVERAGE ===")

print(
    performance.groupby(
        ["task", "split", "condition"]
    ).size().to_string()
)

print("\n=== OVERALL CLASS PREVALENCE ===")

print(
    prevalence.loc[
        prevalence["partition"] == "all",
        [
            "task", "condition", "label",
            "n_samples", "n_positive", "prevalence_pct"
        ]
    ].drop_duplicates().to_string(index=False)
)

print("\nPASS: Supplementary tables generated.")
print("Output directory:", OUT)

