#!/bin/bash
set -euo pipefail

hostname
nvidia-smi --list-gpus

LRS=(
  1e-4
  2e-4
  5e-4
  1e-3
  2e-3
)
GRAD_ACCUMS=(1 2 4 8 16)

TASK_ID=${SLURM_PROCID}

NUM_GA=${#GRAD_ACCUMS[@]}
LR_IDX=$((TASK_ID / NUM_GA))
GA_IDX=$((TASK_ID % NUM_GA))

LR=${LRS[$LR_IDX]}
GA=${GRAD_ACCUMS[$GA_IDX]}
BS=8
EBS=$((BS * GA))

OUTDIR="./runs/gpt2small_lr_bs_mom/job${SLURM_JOB_ID}/lr_${LR}_ebs_${EBS}_task${TASK_ID}"
mkdir -p "${OUTDIR}"

echo "TASK_ID=${TASK_ID} LR=${LR} GA=${GA} EBS=${EBS} MOMENTUM=0.9"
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
  --optim sgd \
  --learning_rate "${LR}" \
  --optim_args "momentum=0.9" \
  --weight_decay 0.0 \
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