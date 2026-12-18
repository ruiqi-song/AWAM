#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

: "${CKPT_PATH:?Set CKPT_PATH to a WAM weights checkpoint.}"
: "${DATASET_STATS_PATH:?Set DATASET_STATS_PATH to dataset_stats.json.}"

PYTHON_BIN="${AWAM_ROBOTWIN_PYTHON:-${REPO_ROOT}/.venvs/robotwin/bin/python}"
ROBOTWIN_SOURCE_DIR="${REPO_ROOT}/third_party/RoboTwin"
if [ ! -x "${PYTHON_BIN}" ]; then
  echo "RoboTwin Python is not executable: ${PYTHON_BIN}" >&2
  exit 1
fi
if [ ! -d "${ROBOTWIN_SOURCE_DIR}" ]; then
  echo "RoboTwin source is missing: ${ROBOTWIN_SOURCE_DIR}" >&2
  exit 1
fi
NUM_GPUS="${NUM_GPUS:-8}"
MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-2}"
REPLAN_STEPS="${REPLAN_STEPS:-28}"
TASK_NAME="${TASK_NAME:-robotwin_wam_3cam_384_1e-4}"
MODEL_BASE="${MODEL_BASE:-ckpts}"
WAN_MODEL_PATH="${WAN_MODEL_PATH:-${MODEL_BASE}/Wan2.2-TI2V-5B}"
WAN_TOKENIZER_PATH="${WAN_TOKENIZER_PATH:-${MODEL_BASE}/Wan2.1-T2V-1.3B}"

if [ ! -d "${WAN_MODEL_PATH}" ]; then
  echo "Wan model directory is missing: ${WAN_MODEL_PATH}" >&2
  exit 1
fi
if [ ! -d "${WAN_TOKENIZER_PATH}" ]; then
  echo "Wan tokenizer directory is missing: ${WAN_TOKENIZER_PATH}" >&2
  exit 1
fi

export MPLCONFIGDIR="${MPLCONFIGDIR:-${REPO_ROOT}/.runtime/matplotlib/robotwin}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${REPO_ROOT}/.runtime/numba/robotwin}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if [ -z "${VK_ICD_FILENAMES:-}" ] && [ -f /etc/vulkan/icd.d/nvidia_icd.json ]; then
  export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
fi
if [ -z "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" ]; then
  SAPIEN_SITE="$(${PYTHON_BIN} -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  export __EGL_VENDOR_LIBRARY_FILENAMES="${SAPIEN_SITE}/sapien/vulkan_library/10_nvidia.json"
fi
mkdir -p "${MPLCONFIGDIR}" "${NUMBA_CACHE_DIR}"

if ! command -v ffmpeg >/dev/null 2>&1; then
  IMAGEIO_FFMPEG="$(${PYTHON_BIN} -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
  if [ ! -x "${IMAGEIO_FFMPEG}" ]; then
    echo "ffmpeg is unavailable (including imageio-ffmpeg fallback)." >&2
    exit 1
  fi
  FFMPEG_SHIM_DIR="${REPO_ROOT}/.runtime/bin"
  mkdir -p "${FFMPEG_SHIM_DIR}"
  ln -sfn "${IMAGEIO_FFMPEG}" "${FFMPEG_SHIM_DIR}/ffmpeg"
  export PATH="${FFMPEG_SHIM_DIR}:${PATH}"
fi

# eval_robotwin_single installs/refreshes the policy symlink atomically.

"${PYTHON_BIN}" experiments/robotwin/run_robotwin_manager.py \
  "task=${TASK_NAME}" \
  "ckpt=${CKPT_PATH}" \
  "EVALUATION.dataset_stats_path=${DATASET_STATS_PATH}" \
  "EVALUATION.replan_steps=${REPLAN_STEPS}" \
  "EVALUATION.robotwin_root=${ROBOTWIN_SOURCE_DIR}" \
  "model.model_id=${WAN_MODEL_PATH}" \
  "model.tokenizer_model_id=${WAN_TOKENIZER_PATH}" \
  "model.redirect_common_files=false" \
  "MULTIRUN.num_gpus=${NUM_GPUS}" \
  "MULTIRUN.max_tasks_per_gpu=${MAX_TASKS_PER_GPU}" \
  "$@"
