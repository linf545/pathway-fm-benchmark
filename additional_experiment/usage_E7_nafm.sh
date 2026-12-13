#!/usr/bin/env bash
set -euo pipefail
cd /private/vina/FM_bench

ENV=/private/vina/conda_envs/plantfm_nafm
LOG=logs/e7/nafm
SEEDS=(2026 2027 2028 2029 2030)

mkdir -p "$LOG"

exec 9>"$LOG/launch.lock"
flock -n 9 || { echo "NaFM launcher already running"; exit 1; }

export PYTHONPATH="/private/vina/FM_bench:/private/vina/FM_bench/src/modeling/e7:/private/vina/model_repos/NaFM/NaFM-Official${PYTHONPATH:+:$PYTHONPATH}"

run_task() {
    local task="$1" gpu="$2" split="$3" stage="$4"
    local module root
    local extra=()
    local epochs=20
    local min_epochs=5
    local seeds=("${SEEDS[@]}")

    case "$task" in
        kegg_pathway)
            module=finetune_kegg_nafm
            ;;
        np_classification)
            module=finetune_npclass_20ep_nafm
            extra+=(--eval-batch-size 128 --num-workers 2)
            ;;
        np_likeness)
            module=finetune_np_likeness_nafm
            extra+=(
                --task-file data/tasks/np_likeness/np_likeness_task.tsv
                --split-dir data/splits/np_likeness
                --eval-batch-size 128
                --num-workers 2
            )
            ;;
        *) return 2 ;;
    esac

    root="results/e7/${task}_20ep"

    if [[ "$stage" == smoke ]]; then
        root="${root}_smoke"
        epochs=1
        min_epochs=1
        seeds=(2026)

        case "$task" in
            np_classification) extra+=(--smoke-limit 12) ;;
            np_likeness) extra+=(--smoke-limit 512) ;;
        esac
    fi

    echo "START $(date -Is) $task $split $stage GPU=$gpu"

    CUDA_VISIBLE_DEVICES="$gpu" \
    conda run --no-capture-output -p "$ENV" \
        python -c '
import sys
import importlib

module = importlib.import_module(sys.argv.pop(1))

# Defer shared summary generation until both GPUs finish.
for name in ("summarize", "write_summary"):
    if hasattr(module, name):
        setattr(module, name, lambda *a, **kw: None)

module.main()
' "$module" \
        --split-mode "$split" \
        --split-seeds "${seeds[@]}" \
        --output-root "$root" \
        --epochs "$epochs" \
        --min-epochs "$min_epochs" \
        --early-stopping-patience 3 \
        --min-delta 0.001 \
        --batch-size 32 \
        --encoder-lr 2e-5 \
        --head-lr 1e-3 \
        --resume \
        "${extra[@]}" \
        2>&1 | tee "$LOG/${task}_${split}_${stage}.log"
}

# Remaining smoke tests. KEGG has already passed.
READY=(kegg_pathway)

for task in np_classification np_likeness; do
    if run_task "$task" 0 random smoke; then
        READY+=("$task")
    else
        echo "SMOKE FAILED: $task"
    fi
done

run_queue() {
    local gpu="$1" split="$2"
    local failed=0

    for task in "${READY[@]}"; do
        if run_task "$task" "$gpu" "$split" full; then
            echo "COMPLETE: $task $split"
        else
            echo "FAILED: $task $split"
            failed=1
        fi
    done

    return "$failed"
}

# Independent GPU queues.
run_queue 0 random &
PID0=$!

run_queue 1 scaffold &
PID1=$!

STATUS0=0
STATUS1=0

wait "$PID0" || STATUS0=$?
wait "$PID1" || STATUS1=$?

echo "GPU 0 exit status: $STATUS0"
echo "GPU 1 exit status: $STATUS1"

# Consolidate and validate all NaFM runs.
conda run --no-capture-output -p "$ENV" python - <<'PY'
from argparse import Namespace
from pathlib import Path
import json

import kegg_ft_common
import npclass_ft_common
import np_likeness_ft_common

feature = "nafm_graph_mean"
seeds = list(range(2026, 2031))

base = Path("results/e7")

kegg_ft_common.summarize(
    Namespace(
        output_root=str(base / "kegg_pathway_20ep"),
        split_seeds=seeds,
    ),
    feature,
)

npclass_ft_common.summarize(
    Namespace(
        output_root=str(base / "np_classification_20ep")
    ),
    feature,
)

np_likeness_ft_common.write_summary(
    str(base / "np_likeness_20ep"),
    feature,
)

print("\n=== NAFM E7 COMPLETENESS ===")

total = 0

for task in (
    "kegg_pathway",
    "np_classification",
    "np_likeness",
):
    count = 0
    for split in ("random", "scaffold"):
        for seed in seeds:
            path = (
                base / f"{task}_20ep" / feature /
                "full" / split / f"seed{seed}"
            )

            required = [
                "run_metadata.json",
                "epoch_history.tsv",
                "predictions.npz",
                "best.pt",
            ]

            if all((path / f).is_file() for f in required):
                d = json.loads(
                    (path / "run_metadata.json").read_text()
                )

                assert d["feature"] == feature
                assert d["epochs_requested"] == 20
                assert d["split_seed"] == seed
                assert d["split_mode"] == split
                count += 1
            else:
                print("MISSING:", path)

    total += count
    print(task, f"{count}/10")

print(f"TOTAL: {total}/30")

if total != 30:
    raise SystemExit("NAFM E7 INCOMPLETE")

print("PASS: ALL 30 NAFM RUNS COMPLETE")
PY

if (( STATUS0 != 0 || STATUS1 != 0 )); then
    exit 1
fi

echo "NAFM E7 COMPLETE $(date -Is)"
