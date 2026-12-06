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
GRAD_ACCUMS=(2 4 8)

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

TASK_ID=${SLURM_PROCID}
NUM_LR=${#LRS[@]}
NUM_WD=${#WDS[@]}
NUM_GA=${#GRAD_ACCUMS[@]}
NUM_TASKS=$((NUM_LR * NUM_WD * NUM_GA))

BS=8

run_topo() {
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

  echo "Starting topo analysis for LR=${lr} WD=${wd} GA=${ga} EBS=${ebs}"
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
    echo "Topo analysis failed for LR=${lr} WD=${wd} GA=${ga} EBS=${ebs} with exit code ${status}" >&2
    return 0
  fi
}

COMBO_STRIDE=$((NUM_WD * NUM_GA))
LR_IDX=$((TASK_ID / COMBO_STRIDE))
WD_GA_IDX=$((TASK_ID % COMBO_STRIDE))
WD_IDX=$((WD_GA_IDX / NUM_GA))
GA_IDX=$((WD_GA_IDX % NUM_GA))

LR=${LRS[$LR_IDX]}
WD=${WDS[$WD_IDX]}
GA=${GRAD_ACCUMS[$GA_IDX]}

run_topo "${LR}" "${WD}" "${GA}"
