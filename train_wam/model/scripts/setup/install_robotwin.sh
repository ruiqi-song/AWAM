#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"
UV_BIN="$(wam_find_uv)"
ROBOTWIN_SOURCE_DIR="${WAM_ROOT}/third_party/RoboTwin"
ROBOTWIN_ENV="${WAM_ROOT}/.venvs/robotwin"
if [ ! -d "${ROBOTWIN_SOURCE_DIR}" ]; then
  echo "RoboTwin source is missing: ${ROBOTWIN_SOURCE_DIR}" >&2
  exit 1
fi

wam_prepare_benchmark_env \
  "${WAM_ROOT}/environments/robotwin" "${ROBOTWIN_ENV}" "${UV_BIN}"
"${ROBOTWIN_ENV}/bin/python" "${WAM_ROOT}/scripts/setup/patch_robotwin_env.py"

CUROBO_ROOT="${ROBOTWIN_SOURCE_DIR}/envs/curobo"
wam_clone_pinned \
  "https://github.com/NVlabs/curobo.git" \
  "v0.7.8" \
  "${CUROBO_ROOT}"
if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ] && \
   ! "${ROBOTWIN_ENV}/bin/python" -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)'; then
  echo "No build GPU is visible. Set TORCH_CUDA_ARCH_LIST for the target GPU architecture." >&2
  exit 1
fi
MAX_JOBS="${MAX_JOBS:-8}" CMAKE_BUILD_PARALLEL_LEVEL="${MAX_JOBS:-8}" \
  "${UV_BIN}" pip install --python "${ROBOTWIN_ENV}/bin/python" \
  --no-deps --no-build-isolation -e "${CUROBO_ROOT}"

if [ ! -d "${ROBOTWIN_SOURCE_DIR}/assets/background_texture" ] || \
   [ ! -d "${ROBOTWIN_SOURCE_DIR}/assets/embodiments" ] || \
   [ ! -d "${ROBOTWIN_SOURCE_DIR}/assets/objects" ]; then
  (cd "${ROBOTWIN_SOURCE_DIR}" && \
    PATH="${ROBOTWIN_ENV}/bin:${PATH}" bash script/_download_assets.sh)
fi

ln -sfn "${WAM_ROOT}/experiments/robotwin/wam_policy" \
  "${ROBOTWIN_SOURCE_DIR}/policy/wam_policy"
echo "ROBOTWIN_PYTHON=${ROBOTWIN_ENV}/bin/python"
echo "ROBOTWIN_SOURCE_DIR=${ROBOTWIN_SOURCE_DIR}"
