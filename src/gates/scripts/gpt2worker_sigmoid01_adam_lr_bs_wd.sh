#!/bin/bash
set -euo pipefail

hostname
nvidia-smi --list-gpus

: "${BASE_DIR:?Set BASE_DIR to the training job directory containing the checkpoints}"

if [ ! -d "${BASE_DIR}" ]; then
  echo "BASE_DIR does not exist: ${BASE_DIR}" >&2
  exit 1
fi

LRS=("1e-4" "3e-4" "1e-3" "3e-3" "1e-2")
WDS=("0.0" "1e-3" "1e-2")

TASK_ID=${SLURM_PROCID}
NUM_LR=${#LRS[@]}
NUM_WD=${#WDS[@]}
NUM_COMBOS=$((NUM_LR * NUM_WD))

BS=8

run_eval() {
  local lr="$1"
  local wd="$2"
  local ga="$3"

  local ebs=$((BS * ga))
  local model_dir

  mapfile -t MODEL_MATCHES < <(compgen -G "${BASE_DIR}/lr_${lr}_wd_${wd}_ebs_${ebs}_task*")
  if [ "${#MODEL_MATCHES[@]}" -ne 1 ]; then
    echo "Expected exactly one model dir for lr=${lr}, wd=${wd}, ebs=${ebs}; found ${#MODEL_MATCHES[@]}" >&2
    printf '%s\n' "${MODEL_MATCHES[@]}" >&2
    exit 1
  fi
  model_dir=${MODEL_MATCHES[0]}

  echo "Starting sigmoid01 eval for LR=${lr} WD=${wd} GA=${ga} EBS=${ebs}"
  echo "MODEL_DIR=${model_dir}"

  if python -m gates.analyze_sigmoid01_clm \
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
    2> "${model_dir}/sigmoid01_stderr.txt"; then
    :
  else
    local status=$?
    echo "Sigmoid01 eval failed for LR=${lr} WD=${wd} GA=${ga} EBS=${ebs} with exit code ${status}" >&2
    return 0
  fi
}

combo_to_lr_wd() {
  local combo_idx="$1"
  local lr_idx=$((combo_idx / NUM_WD))
  local wd_idx=$((combo_idx % NUM_WD))
  echo "${LRS[$lr_idx]} ${WDS[$wd_idx]}"
}

if [ "${TASK_ID}" -lt "${NUM_COMBOS}" ]; then
  read -r LR WD < <(combo_to_lr_wd "${TASK_ID}")
  for GA in 2 4; do
    run_eval "${LR}" "${WD}" "${GA}"
  done
else
  read -r LR WD < <(combo_to_lr_wd "$((TASK_ID - NUM_COMBOS))")
  run_eval "${LR}" "${WD}" 8
fi
