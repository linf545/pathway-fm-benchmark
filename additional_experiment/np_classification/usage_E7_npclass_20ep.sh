#!/usr/bin/env bash
# E7 NP-classification: max 20 epochs, AUROC checkpoint, meaningful-gain stopping.
# Install as additional_experiment/np_classification/usage_E7_npclass_20ep.sh
set -euo pipefail
cd /private/vina/FM_bench

MODE="${1:-}"; GPU="${2:-1}"
ROOT=results/e7/np_classification_20ep
SMOKE=results/e7/np_classification_20ep_smoke
LOG=logs/e7/np_classification_20ep
SEEDS=(2026 2027 2028 2029 2030)
EPOCHS=20; MIN_EPOCHS=5; PATIENCE=3; MIN_DELTA=0.001
COMMON=src/modeling/e7/npclass_ft_common.py
TF=src/modeling/e7/finetune_npclass_20ep_transformer.py
MOL=src/modeling/e7/finetune_npclass_20ep_molclr.py
CHEM=src/modeling/e7/finetune_npclass_20ep_chemeleon.py
ENV_TF=/private/vina/conda_envs/plantfm_chemberta_hf
ENV_MOL=/private/vina/conda_envs/plantfm_molclr
ENV_CHEM=/private/vina/conda_envs/plantfm_chemeleon_moljepa
ENV_DATA=/private/vina/conda_envs/plantfm_data
mkdir -p "$ROOT" "$SMOKE" "$LOG"

usage() {
  echo 'Usage: bash additional_experiment/np_classification/usage_E7_npclass_20ep.sh {audit|smoke-chemberta|smoke-molformer|smoke-molclr|smoke-chemeleon|smoke-all|chemberta|molformer|molclr|chemeleon|queue-gpu0|queue-gpu1|launch-dual|status|verify} [gpu_id]' >&2
  exit 2
}

python -m py_compile "$COMMON" "$TF" "$MOL" "$CHEM"

run_transformer() {
  local model="$1" out="$2" split="$3" epochs="$4" minepochs="$5" smoke="$6"; shift 6
  local checkpoint maxlen extra=()
  case "$model" in
    chemberta_77m_mlm) checkpoint=/private/vina/model_repos/ChemBERTa-77M-MLM; maxlen=256;;
    molformer_c3_1_1b) checkpoint=/private/vina/model_repos/molformer_c3_1_1b_e7; maxlen=202; extra+=(--trust-remote-code);;
    *) echo "Unknown transformer model $model" >&2; return 2;;
  esac
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="/private/vina/FM_bench${PYTHONPATH:+:$PYTHONPATH}" \
    conda run --no-capture-output -p "$ENV_TF" \
    python "$TF" --model-name-or-path "$checkpoint" --feature-name "$model" \
      --adaptation-modes full lora --split-mode "$split" --split-seeds "$@" \
      --output-root "$out" --smoke-limit "$smoke" \
      --epochs "$epochs" --min-epochs "$minepochs" \
      --early-stopping-patience "$PATIENCE" --min-delta "$MIN_DELTA" \
      --train-batch-size 16 --eval-batch-size 64 --gradient-accumulation-steps 4 \
      --full-learning-rate 2e-5 --lora-learning-rate 1e-4 --head-learning-rate 1e-3 \
      --lora-r 8 --lora-alpha 16 --lora-dropout .1 --lora-target-modules query value \
      --max-length "$maxlen" --precision bf16 --num-workers 2 --local-files-only --resume "${extra[@]}"
}

run_molclr() {
  local out="$1" split="$2" epochs="$3" minepochs="$4" smoke="$5"; shift 5
  CUDA_VISIBLE_DEVICES="$GPU" \
    PYTHONPATH="/private/vina/FM_bench:/private/vina/model_repos/MolCLR${PYTHONPATH:+:$PYTHONPATH}" \
    conda run --no-capture-output -p "$ENV_MOL" python "$MOL" \
      --split-mode "$split" --split-seeds "$@" --output-root "$out" --smoke-limit "$smoke" \
      --epochs "$epochs" --min-epochs "$minepochs" \
      --early-stopping-patience "$PATIENCE" --min-delta "$MIN_DELTA" \
      --batch-size 32 --eval-batch-size 128 --encoder-lr 2e-5 --head-lr 1e-3 --resume
}

run_chemeleon() {
  local out="$1" split="$2" epochs="$3" minepochs="$4" smoke="$5"; shift 5
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="/private/vina/FM_bench${PYTHONPATH:+:$PYTHONPATH}" \
    conda run --no-capture-output -p "$ENV_CHEM" python "$CHEM" \
      --split-mode "$split" --split-seeds "$@" --output-root "$out" --smoke-limit "$smoke" \
      --epochs "$epochs" --min-epochs "$minepochs" \
      --early-stopping-patience "$PATIENCE" --min-delta "$MIN_DELTA" \
      --batch-size 16 --eval-batch-size 64 --encoder-lr 2e-5 --head-lr 1e-3 --resume
}

require_smokes() {
  CUDA_VISIBLE_DEVICES= \
  PYTHONPATH="/private/vina/FM_bench/src/modeling/e7${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -p "$ENV_DATA" python - <<'PY'
import json
from pathlib import Path
root=Path('results/e7/np_classification_20ep_smoke')
checks=[('chemberta_77m_mlm','full'),('chemberta_77m_mlm','lora'),
        ('molformer_c3_1_1b','full'),('molformer_c3_1_1b','lora'),
        ('molclr_gin','full'),('chemeleon','full')]
for feature, adaptation in checks:
    p=root/feature/adaptation/'random'/'seed2026'/'run_metadata.json'
    if not p.is_file():
        raise SystemExit(f'Missing revised smoke: {p}')
    d=json.loads(p.read_text())
    if (d.get('script_version')!='e7_npclass_20ep_auc_earlystop_v1'
        or d.get('selected_epoch')!=1 or d.get('epochs_trained')!=1
        or d.get('early_stopping_patience')!=3
        or d.get('early_stopping_min_delta')!=0.001
        or d.get('checkpoint_selection_metric')!='validation_macro_auroc_then_macro_auprc'):
        raise SystemExit(f'Smoke metadata incompatible: {p}')
print('PASS: six NP-classification 20-epoch protocol smoke configurations')
PY
}

verify() {
  PYTHONPATH="/private/vina/FM_bench/src/modeling/e7${PYTHONPATH:+:$PYTHONPATH}" \
  conda run --no-capture-output -p "$ENV_DATA" python - <<'PY'
import json
from pathlib import Path
from collections import Counter
import pandas as pd
r=Path('results/e7/np_classification_20ep')
expected={('chemberta_77m_mlm','full'):10,('chemberta_77m_mlm','lora'):10,
          ('molformer_c3_1_1b','full'):10,('molformer_c3_1_1b','lora'):10,
          ('molclr_gin','full'):10,('chemeleon','full'):10}
found=Counter()
for fp in r.glob('**/run_metadata.json'):
    d=json.loads(fp.read_text())
    assert d['script_version']=='e7_npclass_20ep_auc_earlystop_v1',fp
    assert d['checkpoint_selection_metric']=='validation_macro_auroc_then_macro_auprc',fp
    hist=pd.read_csv(fp.parent/'epoch_history.tsv',sep='\t')
    best=hist.sort_values(['validation_macro_auroc','validation_macro_auprc','epoch'],ascending=[False,False,True]).iloc[0]
    assert int(best.epoch)==int(d['selected_epoch']),fp
    assert (fp.parent/'best.pt').is_file(),fp
    found[(d['feature'],d['adaptation_mode'])]+=1
for k,n in expected.items():print('CHECK',k,found[k],'/',n)
if dict(found)!=expected:
    raise SystemExit('NOT YET COMPLETE')
print('PASS all 60 revised NP-classification runs / checkpoint selection validated')
PY
}

case "$MODE" in
  audit)
    PYTHONPATH="/private/vina/FM_bench/src/modeling/e7${PYTHONPATH:+:$PYTHONPATH}" \
    conda run --no-capture-output -p "$ENV_TF" python - <<'PY'
from argparse import Namespace
from npclass_ft_common import load_task,get_split
args=Namespace(task_file='data/tasks/np_classification/npclassifier_label_task.tsv',expected_compounds=78331)
task,y,ids,task_hash=load_task(args)
for mode in ('random','scaffold'):
    for seed in range(2026,2031):
        get_split(task,y,mode,seed)
print('PASS: ten original NP-classification splits; original data not modified')
PY
    ;;
  smoke-chemberta) run_transformer chemberta_77m_mlm "$SMOKE" random 1 1 12 2026 2>&1 | tee "$LOG/smoke_chemberta.log";;
  smoke-molformer) run_transformer molformer_c3_1_1b "$SMOKE" random 1 1 12 2026 2>&1 | tee "$LOG/smoke_molformer.log";;
  smoke-molclr) run_molclr "$SMOKE" random 1 1 12 2026 2>&1 | tee "$LOG/smoke_molclr.log";;
  smoke-chemeleon) run_chemeleon "$SMOKE" random 1 1 12 2026 2>&1 | tee "$LOG/smoke_chemeleon.log";;
  smoke-all)
    run_transformer chemberta_77m_mlm "$SMOKE" random 1 1 12 2026 2>&1 | tee "$LOG/smoke_chemberta.log"
    run_transformer molformer_c3_1_1b "$SMOKE" random 1 1 12 2026 2>&1 | tee "$LOG/smoke_molformer.log"
    run_molclr "$SMOKE" random 1 1 12 2026 2>&1 | tee "$LOG/smoke_molclr.log"
    run_chemeleon "$SMOKE" random 1 1 12 2026 2>&1 | tee "$LOG/smoke_chemeleon.log"
    require_smokes
    ;;
  chemberta) run_transformer chemberta_77m_mlm "$ROOT" both "$EPOCHS" "$MIN_EPOCHS" 0 "${SEEDS[@]}" 2>&1 | tee "$LOG/chemberta.log";;
  molformer) run_transformer molformer_c3_1_1b "$ROOT" both "$EPOCHS" "$MIN_EPOCHS" 0 "${SEEDS[@]}" 2>&1 | tee "$LOG/molformer.log";;
  molclr) run_molclr "$ROOT" both "$EPOCHS" "$MIN_EPOCHS" 0 "${SEEDS[@]}" 2>&1 | tee "$LOG/molclr.log";;
  chemeleon) run_chemeleon "$ROOT" both "$EPOCHS" "$MIN_EPOCHS" 0 "${SEEDS[@]}" 2>&1 | tee "$LOG/chemeleon.log";;
  queue-gpu0)
    run_transformer molformer_c3_1_1b "$ROOT" both "$EPOCHS" "$MIN_EPOCHS" 0 "${SEEDS[@]}"
    ;;
  queue-gpu1)
    run_transformer chemberta_77m_mlm "$ROOT" both "$EPOCHS" "$MIN_EPOCHS" 0 "${SEEDS[@]}"
    run_molclr "$ROOT" both "$EPOCHS" "$MIN_EPOCHS" 0 "${SEEDS[@]}"
    run_chemeleon "$ROOT" both "$EPOCHS" "$MIN_EPOCHS" 0 "${SEEDS[@]}"
    ;;
  launch-dual)
    require_smokes
    NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
    if (( NGPU < 2 )); then echo 'Need two physical GPUs' >&2;exit 1;fi
    if nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -Eq '[0-9]'; then
      echo 'GPU compute processes detected. Finish NP-likeness before starting a new E7 dual queue.' >&2
      exit 1
    fi
    nohup bash "$0" queue-gpu0 0 > "$LOG/queue_gpu0.log" 2>&1 < /dev/null &
    echo "GPU0 MolFormer queue PID $!"
    nohup bash "$0" queue-gpu1 1 > "$LOG/queue_gpu1.log" 2>&1 < /dev/null &
    echo "GPU1 ChemBERTa -> MolCLR -> CheMeleon queue PID $!"
    ;;
  status)
    for feature in chemberta_77m_mlm molformer_c3_1_1b molclr_gin chemeleon; do
      echo "=== $feature ==="
      find "$ROOT/$feature" -name run_metadata.json 2>/dev/null | wc -l || true
    done
    for gpu in 0 1;do echo "=== GPU$gpu queue ===";tail -n 8 "$LOG/queue_gpu${gpu}.log" 2>/dev/null || true;done
    nvidia-smi
    ;;
  verify)verify;;
  *)usage;;
esac
