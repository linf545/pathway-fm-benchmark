# E7 NP-classification: extended fine-tuning (20-epoch cap)

## Scientific protocol

This replaces the earlier **five-epoch NP-classification** experiment, without deleting or overwriting it. It uses the **same original 78,331-compound dataset**, seven mutually exclusive class labels (`label_1`–`label_7`), and the ten **original** random/scaffold splits (five seeds each). Do **not** substitute NP-likeness data or generate new split assignments.

| Model | Adaptations | Runs | Pretrained checkpoint |
|---|---|---:|---|
| ChemBERTa-77M | Full, LoRA | 20 | `/private/vina/model_repos/ChemBERTa-77M-MLM` |
| MolFormer | Full, LoRA | 20 | `/private/vina/model_repos/molformer_c3_1_1b_e7` |
| MolCLR-GIN | Full | 10 | `/private/vina/model_repos/MolCLR/ckpt/pretrained_gin/checkpoints/model.pth` |
| CheMeleon | Full | 10 | `~/.chemprop/chemeleon_mp.pt` |

Total: **60 runs**.

- Optimizer: AdamW; encoder LR `2e-5` (full FT), adapter LR `1e-4` (LoRA), head LR `1e-3` (all models); match KEGG's current protocol.
- Transformers: train batch 16, evaluation 64, accumulation 4, BF16, linear decay + 6% warmup. MolFormer max length 202; ChemBERTa max length 256.
- Graph models: MolCLR train batch 32; CheMeleon train batch 16; no LR scheduler, as in revised KEGG graph runs. Native pretrained encoders are fully trainable.
- Loss: **balanced multiclass cross entropy**, with training-split-only weights `N_train / (7 * N_class)` and **one class per molecule**. Not multilabel BCE.
- Checkpoint: maximum **validation macro one-vs-rest AUROC**; macro AUPRC breaks exact AUROC ties. Any positive AUROC gain can update the checkpoint.
- Early stopping: **maximum 20 epochs**, `patience=3`, `min_delta=0.001`, `min_epochs=5`. The early-stopping reference updates only after a meaningful gain; this is *separate from checkpoint selection*.
- Test predictions and metrics are computed **only after** restoring the selected validation checkpoint. Final report AUROC, AUPRC, macro F1, per-class AUROC/AUPRC/F1, actual epoch count, training time, and peak GPU memory.
- Strict resume checks include script version, hyperparameters, original task SHA256, completed artifact files, and per-run checkpoint correctness. The output root is separate: `results/e7/np_classification_20ep/`.

## Code review and why the new code exists

The original `finetune_np_classification.py` had duplicate checkpoint-value assignments and lacked the common `min_delta`/`min_epochs` stopping protocol; the original `finetune_molclr_npclass.py` selected validation AUROC but had no meaningful-gain stopping. The original CheMeleon CLI selected checkpoints with `val_loss` and used a low classification-head LR. The revised code uses a native seven-class CheMeleon classifier, based on the same pretrained message-passing encoder as E7 KEGG and NP-likeness, and selects using macro AUROC.

The revised transformer imports utility functions/classes from the existing `src/modeling/e7/finetune_np_classification.py` (pretrained encoder, PEFT setup, mean pooling, tokenizer, prediction code). **Do not delete that original file.** These new modules do not alter any old output directory or the running NP-likeness jobs.

## Install

Download `install_E7_npclass_20ep.sh`, copy it to the server, and run:

```bash
bash install_E7_npclass_20ep.sh /private/vina/FM_bench
cd /private/vina/FM_bench
LAUNCHER=additional_experiment/np_classification/usage_E7_npclass_20ep.sh
bash "$LAUNCHER" audit
```

## Smoke tests (requires available GPU)

**Do not run the smoke tests or full experiment concurrently with ongoing NP-likeness GPU jobs.**

```bash
bash "$LAUNCHER" smoke-all 1
```

The launcher tests all six (model, adaptation) configurations with a small class-stratified subset and checks all smoke-run metadata. If one fails, fix the underlying issue before launching the entire batch.

## Full experiment (only after smoke tests pass and GPUs idle)

```bash
bash "$LAUNCHER" launch-dual
bash "$LAUNCHER" status
```

This launches two **background GPU queues** independently:
- GPU 0: MolFormer full + LoRA, random then scaffold, seeds 2026–2030.
- GPU 1: ChemBERTa full + LoRA, then MolCLR-GIN, then CheMeleon.

It refuses to launch if running GPU compute processes are detected. Logs go to `logs/e7/np_classification_20ep/queue_gpu{0,1}.log`. Resume with the same `launch-dual` command after an interruption (provided GPU processes have ended).

When completed:

```bash
bash "$LAUNCHER" verify
```

## Commit files (only these files)

```bash
cd /private/vina/FM_bench
git add src/modeling/e7/npclass_ft_common.py \
        src/modeling/e7/finetune_npclass_20ep_transformer.py \
        src/modeling/e7/finetune_npclass_20ep_molclr.py \
        src/modeling/e7/finetune_npclass_20ep_chemeleon.py \
        additional_experiment/np_classification/usage_E7_npclass_20ep.sh \
        additional_experiment/np_classification/README_E7_NPCLASS_20EP.md
git diff --cached --check
git diff --cached --stat
git commit -m 'Add E7 NP classification 20-epoch fine tuning protocol'
git push origin main
```

## Verification status

Verified outside the training server: all Python syntax, shell syntax, seven-class evaluation, training-only balanced weights, stopping semantics, selection/serialization consistency, resume behavior, and split loading on synthetic seven-class data. Not yet verified here: pretrained model forward/backward passes, actual 78,331-compound task and original split files, or GPU-specific package compatibility. The server `audit` and six smoke tests are required before full training.
