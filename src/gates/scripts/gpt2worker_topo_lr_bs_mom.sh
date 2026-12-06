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

TOPO_MODE="${TOPO_MODE:-dd}"
case "${TOPO_MODE}" in
  dd)
    TOPO_ENABLE_DD=true
    TOPO_ENABLE_EUC=false
    TOPO_NUM_POINTS=256
    ;;
  euc)
    TOPO_ENABLE_DD=false
    TOPO_ENABLE_EUC=true
    TOPO_NUM_POINTS=96
    ;;
  both)
    TOPO_ENABLE_DD=true
    TOPO_ENABLE_EUC=true
    TOPO_NUM_POINTS=96
    ;;
  *)
    echo "Unknown TOPO_MODE='${TOPO_MODE}'. Expected dd, euc, or both." >&2
    exit 1
    ;;
esac

GRAD_ACCUMS=(1 2 4 8 16)

TASK_ID=${SLURM_PROCID}
NUM_LR=${#LRS[@]}
NUM_GA=${#GRAD_ACCUMS[@]}
NUM_TASKS=$((NUM_LR * NUM_GA))

if [ "${TASK_ID}" -lt 0 ] || [ "${TASK_ID}" -ge "${NUM_TASKS}" ]; then
  echo "Expected ${NUM_TASKS} tasks with TASK_ID in [0, $((NUM_TASKS - 1))], got ${TASK_ID}" >&2
  exit 1
fi

BS=8

run_topo() {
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

  echo "Starting topo analysis for LR=${lr} GA=${ga} EBS=${ebs} MOMENTUM=0.9"
  echo "MODEL_DIR=${model_dir}"
  echo "TOPO_MODE=${TOPO_MODE}"
  echo "TOPO_NUM_POINTS=${TOPO_NUM_POINTS}"
  echo "Host memory before topo run:"
  free -h
  grep -E 'MemTotal|MemAvailable|SwapTotal|SwapFree' /proc/meminfo

  if python -m gates.analyze_clm_topo \
    --output_dir "${model_dir}" \
    --model_name_or_path "${model_dir}" \
    --do_train \
    --dataset_name wikitext \
    --dataset_config_name wikitext-2-raw-v1 \
    --learning_rate "${lr}" \
    --per_device_train_batch_size "${BS}" \
    --per_device_eval_batch_size 8 \
    --gradient_accumulation_steps "${ga}" \
    --block_size 256 \
    --seed 42 \
    --report_to none \
    --topo_enable_dd "${TOPO_ENABLE_DD}" \
    --topo_enable_euc "${TOPO_ENABLE_EUC}" \
    --topo_enable_e_alpha true \
    --topo_enable_phdim true \
    --topo_num_points "${TOPO_NUM_POINTS}" \
    --topo_record_every 1 \
    --topo_alpha 1.0 \
    --topo_dd_num_examples 4096 \
    --topo_phdim_min_points 16 \
    --topo_phdim_point_jump 8 \
    > "${model_dir}/topo_stdout.txt" \
    2> "${model_dir}/topo_stderr.txt"; then
    :
  else
    local status=$?
    echo "Topo analysis failed for LR=${lr} GA=${ga} EBS=${ebs} with exit code ${status}" >&2
    return 0
  fi
}

LR_IDX=$((TASK_ID / NUM_GA))
GA_IDX=$((TASK_ID % NUM_GA))
LR=${LRS[$LR_IDX]}
GA=${GRAD_ACCUMS[$GA_IDX]}

run_topo "${LR}" "${GA}"
