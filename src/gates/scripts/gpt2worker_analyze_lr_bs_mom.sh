#!/bin/bash
set -euo pipefail

hostname
nvidia-smi --list-gpus

: "${BASE_DIR:?Set BASE_DIR to the training job directory containing the checkpoints}"

if [ ! -d "${BASE_DIR}" ]; then
  echo "BASE_DIR does not exist: ${BASE_DIR}" >&2
  exit 1
fi

LRS=(
  "1e-4"
  "2e-4"
  "5e-4"
  "1e-3"
  "2e-3"
)

TASK_ID=${SLURM_PROCID}
NUM_LR=${#LRS[@]}

BS=8

run_analysis() {
  local lr="$1"
  local ga="$2"
  local num_vectors="$3"
  local sharpness_restarts="$4"

  local ebs=$((BS * ga))
  local model_dir

  mapfile -t MODEL_MATCHES < <(compgen -G "${BASE_DIR}/lr_${lr}_ebs_${ebs}_task*")
  if [ "${#MODEL_MATCHES[@]}" -ne 1 ]; then
    echo "Expected exactly one model dir for lr=${lr}, ebs=${ebs}; found ${#MODEL_MATCHES[@]}" >&2
    printf '%s\n' "${MODEL_MATCHES[@]}" >&2
    exit 1
  fi
  model_dir=${MODEL_MATCHES[0]}

  echo "Starting analysis for LR=${lr} GA=${ga} EBS=${ebs} MOMENTUM=0.9"
  echo "MODEL_DIR=${model_dir}"
  echo "HESSIAN_NUM_RANDOM_VECTORS=${num_vectors}"
  echo "SHARPNESS_NUM_RESTARTS=${sharpness_restarts}"

  python -m gates.analyze_clm \
    --output_dir "${model_dir}" \
    --model_name_or_path "${model_dir}" \
    --do_train \
    --do_eval \
    --do_predict \
    --dataset_name wikitext \
    --dataset_config_name wikitext-2-raw-v1 \
    --learning_rate "${lr}" \
    --per_device_train_batch_size "${BS}" \
    --per_device_eval_batch_size 8 \
    --gradient_accumulation_steps "${ga}" \
    --block_size 256 \
    --seed 42 \
    --report_to none \
    --hessian_batch_size "${BS}" \
    --hessian_accumulation_steps "${ga}" \
    --hessian_max_train_samples 4096 \
    --hessian_num_random_vectors "${num_vectors}" \
    --hessian_lanczos_steps 100 \
    --hessian_num_hist_bins 512 \
    --hessian_num_grid_points 1024 \
    --hessian_broadening 0.03 \
    --sharpness_lanczos_steps 128 \
    --sharpness_num_restarts "${sharpness_restarts}" \
    > "${model_dir}/analysis_stdout.txt" \
    2> "${model_dir}/analysis_stderr.txt"
}

if [ "${TASK_ID}" -lt "${NUM_LR}" ]; then
  LR=${LRS[$TASK_ID]}
  for GA in 1 2 4; do
    run_analysis "${LR}" "${GA}" 64 8
  done
elif [ "${TASK_ID}" -lt $((2 * NUM_LR)) ]; then
  LR=${LRS[$((TASK_ID - NUM_LR))]}
  run_analysis "${LR}" 8 64 8
else
  LR=${LRS[$((TASK_ID - 2 * NUM_LR))]}
  run_analysis "${LR}" 16 32 4
fi
