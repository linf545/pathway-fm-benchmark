#!/bin/bash
set -euo pipefail

cd /private/vina/FM_bench

PY=/private/vina/conda_envs/plantfm_chemeleon_moljepa/bin/python
DATA_PY=/private/vina/conda_envs/plantfm_data/bin/python
SCRIPT=src/modeling/e8/e8_chemeleon.py

export E8_CPU_WORKERS=4
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)"

# Verify original CheMeleon dataset
echo "1228db3fab5f6dc93ae652eaffa889c1  /private/vina/Data/pubchem/chemeleon_original_pubchem_1MM.smiles" | md5sum -c -

# Prepare data and reuse completed caches
"$PY" -u "$SCRIPT" prepare

# Wait for GPU 1 only
stable=0

while (( stable < 3 )); do
    read -r used util <<< "$(nvidia-smi -i 1 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr ',' ' ')"

    if (( used < 2048 && util < 10 )); then
        stable=$((stable + 1))
    else
        stable=0
    fi

    echo "$(date): GPU 1 memory=${used} MiB utilization=${util}% idle_checks=$stable"

    if (( stable < 3 )); then
        sleep 30
    fi
done

# GPU profiling
if [[ ! -s results/e8/batch_selection.json ]]; then
    "$PY" -u "$SCRIPT" profile --corpus coconut
    "$PY" -u "$SCRIPT" profile --corpus pubchem
    "$PY" -u "$SCRIPT" choose-batch
fi

# Embedding compatibility
if [[ ! -s results/e8/original_embedding_parity.json ]]; then
    "$PY" -u "$SCRIPT" parity
fi

# Train and extract embeddings
for corpus in coconut pubchem; do
    "$PY" -u "$SCRIPT" train --corpus "$corpus"
    "$PY" -u "$SCRIPT" embed --corpus "$corpus"
done

# Downstream evaluation
CUDA_VISIBLE_DEVICES="" "$DATA_PY" -u "$SCRIPT" evaluate

echo "E8 COMPLETE"
