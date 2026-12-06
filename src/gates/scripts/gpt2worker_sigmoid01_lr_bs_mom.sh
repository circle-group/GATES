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

run_eval() {
  local lr="$1"
  local ga="$2"

  local ebs=$((BS * ga))
  local model_dir

  mapfile -t MODEL_MATCHES < <(compgen -G "${BASE_DIR}/lr_${lr}_ebs_${ebs}_task*")
  if [ "${#MODEL_MATCHES[@]}" -ne 1 ]; then
    echo "Expected exactly one model dir for lr=${lr}, ebs=${ebs}; found ${#MODEL_MATCHES[@]}" >&2
    printf '%s\n' "${MODEL_MATCHES[@]}" >&2
    exit 1
  fi
  model_dir=${MODEL_MATCHES[0]}

  echo "Starting sigmoid01 eval for LR=${lr} GA=${ga} EBS=${ebs} MOMENTUM=0.9"
  echo "MODEL_DIR=${model_dir}"

  python -m gates.analyze_sigmoid01_clm \
    --output_dir "${model_dir}" \
    --model_name_or_path "${model_dir}" \
    --dataset_name wikitext \
    --dataset_config_name wikitext-2-raw-v1 \
    --per_device_eval_batch_size 8 \
    --block_size 256 \
    --seed 42 \
    --sigmoid01_precision 1.0 \
    --overwrite_all_results true \
    > "${model_dir}/sigmoid01_stdout.txt" \
    2> "${model_dir}/sigmoid01_stderr.txt"
}

if [ "${TASK_ID}" -lt "${NUM_LR}" ]; then
  LR=${LRS[$TASK_ID]}
  for GA in 1 2 4; do
    run_eval "${LR}" "${GA}"
  done
elif [ "${TASK_ID}" -lt $((2 * NUM_LR)) ]; then
  LR=${LRS[$((TASK_ID - NUM_LR))]}
  run_eval "${LR}" 8
else
  LR=${LRS[$((TASK_ID - 2 * NUM_LR))]}
  run_eval "${LR}" 16
fi
