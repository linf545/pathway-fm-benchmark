from pathlib import Path
import numpy as np
import pandas as pd

from run_main_result_paired_t_tests import paired_t_test

ROOT = Path("results")
E6 = ROOT / "e6"
OUT = ROOT / "statistics/main_result_holm_tests"
OUT.mkdir(parents=True, exist_ok=True)

BASELINE = "morgan_r2_2048"
ALPHA = 0.05


def read(path):
    return pd.read_csv(path, sep="\t", low_memory=False)


def holm_adjust(p):
    p = np.asarray(p, dtype=float)

    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()

    order = np.argsort(p)
    ranked = p[order]
    m = len(p)

    adjusted = np.minimum(
        1.0,
        np.maximum.accumulate(
            ranked * np.arange(m, 0, -1)
        )
    )

    result = np.empty(m)
    result[order] = adjusted
    return result


def compare_family(df, metadata, expected_models):

    assert not df.duplicated(["replicate", "feature"]).any()

    pivot = df.pivot(
        index="replicate",
        columns="feature",
        values="auroc"
    )

    assert len(pivot) == 5
    assert BASELINE in pivot.columns
    assert pivot.notna().all().all()

    models = [
        c for c in pivot.columns
        if c not in [BASELINE, "morgan_r3_2048"]
    ]

    assert len(models) == expected_models, (
        metadata, models
    )

    results = []

    for model in models:
        meta = {
            **metadata,
            "comparison_id": (
                f"{metadata['task']}_"
                f"{metadata['regime']}_"
                f"{metadata['split']}_"
                f"{metadata['condition']}_"
                f"{metadata['training_level']}_"
                f"{model}"
            ),
            "model_1": model,
            "model_2": BASELINE,
        }

        pair = pivot[[model, BASELINE]].copy()
        pair.index = pair.index.astype(str)

        result, _ = paired_t_test(
            pair,
            meta,
            alpha=ALPHA
        )

        results.append(result)

    result = pd.DataFrame(results)

    result["family_size"] = len(result)
    result["p_holm"] = holm_adjust(result["p_value"])
    result["multiplicity_adjustment"] = "Holm"

    return result


frames = []

# ============================================================
# 1. Full-data frozen representation benchmark
# ============================================================

full = read(
    E6 / "consolidated/e6_all_models_per_seed.tsv"
)

full["replicate"] = full["split_seed"]

for (task, split, condition), df in full.groupby(
    ["task", "split", "condition"]
):
    metadata = {
        "task": task,
        "regime": "full_data",
        "split": split,
        "condition": condition,
        "training_level": np.nan,
    }

    frames.append(
        compare_family(df, metadata, expected_models=10)
    )


# ============================================================
# 2. Sample-efficiency comparisons
# Use existing independent-unit summaries.
# ============================================================

eff = read(
    E6 / "sample_efficiency_consolidated/"
         "e6_efficiency_independent_units.tsv"
)

eff = eff[
    eff["task"].isin(["np_classification", "pmn"])
].copy()

eff["replicate"] = eff["split_seed"].fillna(
    eff["sampling_seed"]
)

assert eff["replicate"].notna().all()

eff["task"] = eff["task"].replace({
    "pmn": "pmn_secondary_pathway"
})

for (task, split, condition, n), df in eff.groupby(
    ["task", "split", "condition", "requested_n"]
):
    metadata = {
        "task": task,
        "regime": "sample_efficiency",
        "split": split,
        "condition": condition,
        "training_level": int(n),
    }

    frames.append(
        compare_family(df, metadata, expected_models=10)
    )


# ============================================================
# 3. PMN ensemble comparisons
# Combine original and E6 ensemble candidates.
# ============================================================

filename = (
    "pmn_secondary_pathway/full/"
    "pmn_secondary_pathway_full_ensemble_repeated_runs.tsv"
)

old = read(ROOT / filename)
new = read(E6 / filename)

old = old[old["eval_set"] == "bao_B_external_test"].copy()
new = new[new["eval_set"] == "bao_B_external_test"].copy()

# Check that the reference results agree.
baseline_keys = ["split_mode", "split_seed"]

b_old = (
    old[old["feature"] == BASELINE]
    .sort_values(baseline_keys)
    .reset_index(drop=True)
)

b_new = (
    new[new["feature"] == BASELINE]
    .sort_values(baseline_keys)
    .reset_index(drop=True)
)

assert b_old[baseline_keys].equals(b_new[baseline_keys])

assert np.allclose(
    b_old["macro_auroc"],
    b_new["macro_auroc"],
    rtol=0,
    atol=1e-10
)

old = old[
    old["feature"].str.startswith("ensemble_")
    | old["feature"].eq(BASELINE)
].copy()

new = new[
    new["feature"].str.startswith("ensemble_")
].copy()

# These two ensembles have different model memberships.
old["feature"] = old["feature"].replace({
    "ensemble_all_equal_probability":
        "ensemble_all_original"
})

new["feature"] = new["feature"].replace({
    "ensemble_all_equal_probability":
        "ensemble_all_e6"
})

ens = pd.concat([old, new], ignore_index=True)

ens["auroc"] = ens["macro_auroc"]
ens["replicate"] = ens["split_seed"]

for split, df in ens.groupby("split_mode"):

    metadata = {
        "task": "pmn_secondary_pathway",
        "regime": "full_data_ensemble",
        "split": split,
        "condition": "all",
        "training_level": np.nan,
    }

    frames.append(
        compare_family(df, metadata, expected_models=12)
    )


# ============================================================
# 4. Consolidate corrected results
# ============================================================

results = pd.concat(frames, ignore_index=True)

assert len(results) == 344

results["significant_raw"] = (
    results["p_value"] < ALPHA
)

results["significant_holm"] = (
    results["p_holm"] < ALPHA
)

results["significant_improvement"] = (
    results["significant_holm"]
    & (results["mean_difference"] > 0)
)

# Additional sensitivity analysis:
# correct across models and training sizes.

results["p_holm_across_training_levels"] = np.nan

sample_eff = results[
    results["regime"] == "sample_efficiency"
]

for _, df in sample_eff.groupby(
    ["task", "split", "condition"]
):
    results.loc[
        df.index, "p_holm_across_training_levels"
    ] = holm_adjust(df["p_value"])


columns = [
    "task",
    "regime",
    "split",
    "condition",
    "training_level",
    "model_1",
    "model_2",
    "n_pairs",
    "family_size",
    "model_1_mean",
    "model_2_mean",
    "mean_difference",
    "ci_low",
    "ci_high",
    "p_value",
    "p_holm",
    "p_holm_across_training_levels",
    "significant_raw",
    "significant_holm",
    "significant_improvement",
]

results = results[columns]

results.drop(columns=[
    "mean_difference",
    "p_holm_across_training_levels",
    "significant_improvement",
]).to_csv(
    OUT / "main_result_holm_tests.tsv",
    sep="\t",
    index=False,
    float_format="%.10g"
)


# ============================================================
# 5. Extract the eight focal comparisons
# ============================================================

focal = results[
    (
        (results["task"] == "np_likeness")
        & (results["regime"] == "full_data")
        & (results["model_1"] == "chemeleon")
    )
    |
    (
        (results["task"] == "np_classification")
        & (results["regime"] == "sample_efficiency")
        & (results["training_level"] == 10)
        & (results["model_1"] == "chemberta_77m_mlm")
    )
    |
    (
        (results["task"] == "pmn_secondary_pathway")
        & (results["regime"] == "sample_efficiency")
        & (results["training_level"] == 1)
        & (results["model_1"] == "graphmvp_gin")
    )
    |
    (
        (results["regime"] == "full_data_ensemble")
        & (
            results["model_1"]
            == "ensemble_morgan_r2_plus_graphmvp_gin"
        )
    )
].copy()

assert len(focal) == 8

focal.drop(columns=[
    "mean_difference",
    "p_holm_across_training_levels",
    "significant_improvement",
]).to_csv(
    OUT / "focal_comparisons_holm.tsv",
    sep="\t",
    index=False,
    float_format="%.10g"
)

print("\n=== COVERAGE ===")
print(results.groupby(["regime", "task"]).size())

print("\n=== FOCAL COMPARISONS ===")
print(focal[[
    "task", "regime", "split", "model_1",
    "mean_difference", "ci_low", "ci_high",
    "p_value", "p_holm",
    "p_holm_across_training_levels",
]].to_string(index=False))

print("\n=== SIGNIFICANT IMPROVEMENTS ===")
print(results.loc[
    results["significant_improvement"],
    [
        "task", "regime", "split", "training_level",
        "model_1", "mean_difference", "p_holm"
    ]
].to_string(index=False))

print("\nPASS:", len(results), "comparisons")
print("Output:", OUT)

