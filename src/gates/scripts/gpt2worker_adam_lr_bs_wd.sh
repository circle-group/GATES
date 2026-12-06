#!/bin/bash
set -euo pipefail

hostname
nvidia-smi --list-gpus

LRS=(1e-4 3e-4 1e-3 3e-3 1e-2)
WDS=(0.0 1e-3 1e-2)
GAS=(2 4 8)

TASK_ID=${SLURM_PROCID}

NUM_WD=${#WDS[@]}
NUM_GA=${#GAS[@]}
NUM_PER_LR=$((NUM_WD * NUM_GA))

LR_IDX=$((TASK_ID / NUM_PER_LR))
REM=$((TASK_ID % NUM_PER_LR))
WD_IDX=$((REM / NUM_GA))
GA_IDX=$((REM % NUM_GA))

LR=${LRS[$LR_IDX]}
WD=${WDS[$WD_IDX]}
GA=${GAS[$GA_IDX]}

BS=8
EBS=$((BS * GA))

OUTDIR="./runs/gpt2small_adam_lr_bs_wd/job${SLURM_JOB_ID}/lr_${LR}_wd_${WD}_ebs_${EBS}_task${TASK_ID}"
mkdir -p "${OUTDIR}"

echo "TASK_ID=${TASK_ID} LR=${LR} WD=${WD} GA=${GA} EBS=${EBS}"
echo "OUTDIR=${OUTDIR}"

python -m gates.run_clm \
  --output_dir "${OUTDIR}" \
  --do_train \
  --do_eval \
  --do_predict \
  --dataset_name wikitext \
  --dataset_config_name wikitext-2-raw-v1 \
  --model_type gpt2 \
  --tokenizer_name openai-community/gpt2 \
  --optim adamw_torch \
  --learning_rate "${LR}" \
  --weight_decay "${WD}" \
  --adam_beta1 0.9 \
  --adam_beta2 0.999 \
  --adam_epsilon 1e-8 \
  --lr_scheduler_type constant_with_warmup \
  --warmup_steps 500 \
  --per_device_train_batch_size "${BS}" \
  --per_device_eval_batch_size 8 \
  --gradient_accumulation_steps "${GA}" \
  --block_size 256 \
  --num_train_epochs 50 \
  --logging_strategy epoch \
  --eval_strategy epoch \
  --save_strategy epoch \
  --load_best_model_at_end true \
  --metric_for_best_model eval_loss \
  --greater_is_better false \
  --save_total_limit 3 \
  --max_grad_norm 1.0 \
  --seed 42 \
  --report_to none \
  > "${OUTDIR}/stdout.txt" \
  2> "${OUTDIR}/stderr.txt"