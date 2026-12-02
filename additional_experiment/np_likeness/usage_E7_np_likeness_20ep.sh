#!/usr/bin/env bash
# E7 NP-likeness ORIGINAL COCONUT-vs-ZINC task, frozen-compatible splits.
# H100 dual queues; full FT/LoRA; 20 epochs max; patience=3; min_delta=0.001.
set -euo pipefail
cd /private/vina/FM_bench

ACTION="${1:-help}"
GPU="${2:-1}"
ROOT=results/e7/np_likeness_20ep
SMOKE=results/e7/np_likeness_20ep_smoke
LOG=logs/e7/np_likeness_20ep
TASK=data/tasks/np_likeness/np_likeness_task.tsv
SPLITS=data/splits/np_likeness
TF=src/modeling/e7/finetune_np_likeness_transformer.py
MOL=src/modeling/e7/finetune_np_likeness_molclr.py
CHEM=src/modeling/e7/finetune_np_likeness_chemeleon.py
COMMON=src/modeling/e7/np_likeness_ft_common.py
ENV_TF=/private/vina/conda_envs/plantfm_chemberta_hf
ENV_MOL=/private/vina/conda_envs/plantfm_molclr
ENV_CHEM=/private/vina/conda_envs/plantfm_chemeleon_moljepa
SEEDS=(2026 2027 2028 2029 2030)
mkdir -p "$ROOT" "$SMOKE" "$LOG"

check_source() {
  for file in "$COMMON" "$TF" "$MOL" "$CHEM"; do
    test -s "$file" || { echo "MISSING SOURCE: $file" >&2; exit 1; }
  done
  python -m py_compile "$COMMON" "$TF" "$MOL" "$CHEM"
  test -s "$TASK" || { echo "MISSING ORIGINAL DATA: $TASK" >&2; exit 1; }
}

# Model, GPU, output, split, epochs, min-epochs, smoke-limit, seeds...
run_tf() {
  local model="$1" gpu="$2" output="$3" split="$4" epochs="$5" minepoch="$6" limit="$7"
  shift 7
  local ckpt maxlen extra=()
  case "$model" in
    chemberta_77m_mlm)
      ckpt=/private/vina/model_repos/ChemBERTa-77M-MLM; maxlen=256 ;;
    molformer_c3_1_1b)
      ckpt=/private/vina/model_repos/molformer_c3_1_1b_e7; maxlen=202
      extra=(--trust-remote-code) ;;
    *) echo "Unknown transformer: $model" >&2; return 2 ;;
  esac
  CUDA_VISIBLE_DEVICES="$gpu" \
  PYTHONPATH="/private/vina/FM_bench${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -p "$ENV_TF" python "$TF" \
    --task-file "$TASK" --split-dir "$SPLITS" \
    --model-name-or-path "$ckpt" --feature-name "$model" \
    --adaptation-modes full lora --split-mode "$split" --split-seeds "$@" \
    --output-root "$output" --epochs "$epochs" --min-epochs "$minepoch" \
    --early-stopping-patience 3 --min-delta 0.001 \
    --train-batch-size 16 --eval-batch-size 64 --gradient-accumulation-steps 4 \
    --full-learning-rate 2e-5 --lora-learning-rate 1e-4 --head-learning-rate 1e-3 \
    --lora-r 8 --lora-alpha 16 --lora-dropout 0.1 \
    --max-length "$maxlen" --precision bf16 --num-workers 2 \
    --smoke-limit "$limit" --local-files-only --resume "${extra[@]}"
}

run_mol() {
  local gpu="$1" output="$2" split="$3" epochs="$4" minepoch="$5" limit="$6"
  shift 6
  CUDA_VISIBLE_DEVICES="$gpu" \
  PYTHONPATH="/private/vina/FM_bench:/private/vina/model_repos/MolCLR${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -p "$ENV_MOL" python "$MOL" \
    --task-file "$TASK" --split-dir "$SPLITS" \
    --split-mode "$split" --split-seeds "$@" \
    --output-root "$output" --epochs "$epochs" --min-epochs "$minepoch" \
    --early-stopping-patience 3 --min-delta 0.001 \
    --batch-size 32 --eval-batch-size 128 --encoder-lr 2e-5 --head-lr 1e-3 \
    --num-workers 2 --smoke-limit "$limit" --resume
}

run_chem() {
  local gpu="$1" output="$2" split="$3" epochs="$4" minepoch="$5" limit="$6"
  shift 6
  CUDA_VISIBLE_DEVICES="$gpu" \
  PYTHONPATH="/private/vina/FM_bench${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -p "$ENV_CHEM" python "$CHEM" \
    --task-file "$TASK" --split-dir "$SPLITS" \
    --split-mode "$split" --split-seeds "$@" \
    --output-root "$output" --epochs "$epochs" --min-epochs "$minepoch" \
    --early-stopping-patience 3 --min-delta 0.001 \
    --batch-size 16 --eval-batch-size 64 --encoder-lr 2e-5 --head-lr 1e-3 \
    --num-workers 2 --smoke-limit "$limit" --resume
}

require_smokes() {
  python - <<'PY'
from pathlib import Path
import json
root=Path('results/e7/np_likeness_20ep_smoke')
for model,mode in (
    ('chemberta_77m_mlm','full'),('chemberta_77m_mlm','lora'),
    ('molformer_c3_1_1b','full'),('molformer_c3_1_1b','lora'),
    ('molclr_gin','full'),('chemeleon','full')):
    path=root/model/mode/'random'/'seed2026'/'run_metadata.json'
    if not path.is_file():raise SystemExit(f'Missing smoke test {path}')
    j=json.loads(path.read_text())
    if (j.get('script_version')!='e7_np_likeness_20ep_auc_v1'
        or j.get('epochs_trained')!=1
        or j.get('early_stopping_patience')!=3
        or j.get('early_stopping_min_delta')!=0.001
        or j.get('smoke_limit')!=512
        or j.get('selected_by')!='validation_auroc_then_auprc'):
        raise SystemExit(f'Incorrect smoke-test metadata {path}')
print('PASS: all six NP-likeness smoke tests',flush=True)
PY
}

check_source
case "$ACTION" in
  audit)
    # Full saved-split/QC audit; no model loaded; no GPU training.
    CUDA_VISIBLE_DEVICES='' \
    PYTHONPATH="/private/vina/FM_bench${PYTHONPATH:+:$PYTHONPATH}" \
    conda run --no-capture-output -p "$ENV_TF" python "$TF" \
      --task-file "$TASK" --split-dir "$SPLITS" \
      --feature-name chemberta_77m_mlm \
      --model-name-or-path /private/vina/model_repos/ChemBERTa-77M-MLM \
      --data-check-only
    ;;
  smoke-all)
    echo 'Smoke: random split 2026; 512 examples per partition; one epoch'
    run_tf chemberta_77m_mlm "$GPU" "$SMOKE" random 1 1 512 2026 2>&1 | tee "$LOG/smoke_chemberta.log"
    run_tf molformer_c3_1_1b "$GPU" "$SMOKE" random 1 1 512 2026 2>&1 | tee "$LOG/smoke_molformer.log"
    run_mol "$GPU" "$SMOKE" random 1 1 512 2026 2>&1 | tee "$LOG/smoke_molclr.log"
    run_chem "$GPU" "$SMOKE" random 1 1 512 2026 2>&1 | tee "$LOG/smoke_chemeleon.log"
    require_smokes
    ;;
  queue0|queue1)
    require_smokes
    lock="$LOG/${ACTION}.lock"
    mkdir "$lock" 2>/dev/null || { echo "Queue already running or stale lock: $lock" >&2; exit 1; }
    trap 'rmdir "$lock" 2>/dev/null || true' EXIT
    if [[ "$ACTION" == queue0 ]]; then
      echo 'GPU 0: MolFormer full+LoRA (20 runs)'
      run_tf molformer_c3_1_1b "$GPU" "$ROOT" both 20 5 0 "${SEEDS[@]}" 2>&1 | tee "$LOG/molformer.log"
    else
      echo 'GPU 1: ChemBERTa full+LoRA then MolCLR-GIN then CheMeleon (40 runs)'
      run_tf chemberta_77m_mlm "$GPU" "$ROOT" both 20 5 0 "${SEEDS[@]}" 2>&1 | tee "$LOG/chemberta.log"
      run_mol "$GPU" "$ROOT" both 20 5 0 "${SEEDS[@]}" 2>&1 | tee "$LOG/molclr.log"
      run_chem "$GPU" "$ROOT" both 20 5 0 "${SEEDS[@]}" 2>&1 | tee "$LOG/chemeleon.log"
    fi
    echo "PASS: ${ACTION} finished"
    ;;
  launch-dual)
    require_smokes
    for gpu in 0 1; do
      test ! -d "$LOG/queue${gpu}.lock" || { echo "Queue $gpu already active" >&2; exit 1; }
    done
    nohup bash "$0" queue0 0 > "$LOG/queue_gpu0.log" 2>&1 < /dev/null &
    echo "GPU 0 queue PID: $!"
    nohup bash "$0" queue1 1 > "$LOG/queue_gpu1.log" 2>&1 < /dev/null &
    echo "GPU 1 queue PID: $!"
    echo 'Two queues submitted. Logs under' "$LOG"
    ;;
  summary)
    python - <<'PY'
import pandas as pd
from pathlib import Path
root=Path('results/e7/np_likeness_20ep')
files=[root/m/'e7_np_likeness_repeated_runs.tsv' for m in
 ('chemberta_77m_mlm','molformer_c3_1_1b','molclr_gin','chemeleon')]
for path in files:
    if not path.is_file():raise SystemExit(f'MISSING: {path}')
df=pd.concat([pd.read_csv(f,sep='\t') for f in files],ignore_index=True)
keys=['feature','adaptation_mode','split_mode','split_seed']
assert len(df)==60,f'Expected 60 runs, found {len(df)}'
assert not df.duplicated(keys).any(),'Duplicate runs'
assert (df['epochs_requested']==20).all(),'Wrong epoch budget'
assert df['test_auroc'].between(0,1).all(),'Invalid test AUROC'
summary=df.groupby(['feature','adaptation_mode','split_mode'])['test_auroc'].agg(['mean','std','count'])
assert len(summary)==12 and (summary['count']==5).all()
summary.to_csv(root/'e7_np_likeness_20ep_summary.tsv',sep='\t')
print(summary.to_string(float_format=lambda n:f'{n:.4f}'))
print('PASS: 60 runs, 12 configurations, five seeds each')
PY
    ;;
  *)
    echo 'Usage: bash additional_experiment/np_likeness/usage_E7_np_likeness_20ep.sh {audit|smoke-all|launch-dual|queue0|queue1|summary} [gpu_id]' >&2
    exit 2
    ;;
esac
