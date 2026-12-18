#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
source "${SCRIPT_DIR}/_common.sh"
UV_BIN="$(wam_find_uv)"
LIBERO_PLUS_SOURCE_DIR="${WAM_ROOT}/third_party/LIBERO-plus"
LIBERO_PLUS_ENV="${WAM_ROOT}/.venvs/libero-plus"
wam_clone_pinned \
  "https://github.com/sylvestf/LIBERO-plus.git" \
  "4976dc3" \
  "${LIBERO_PLUS_SOURCE_DIR}"
wam_prepare_benchmark_env \
  "${WAM_ROOT}/environments/libero-plus" "${LIBERO_PLUS_ENV}" "${UV_BIN}"
"${UV_BIN}" pip install --python "${LIBERO_PLUS_ENV}/bin/python" \
  --no-deps -e "${LIBERO_PLUS_SOURCE_DIR}"

ASSETS_DIR="${LIBERO_PLUS_SOURCE_DIR}/libero/libero/assets"
NESTED_ASSETS_DIR="${LIBERO_PLUS_SOURCE_DIR}/libero/libero/inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets"
if [ ! -d "${ASSETS_DIR}" ]; then
  ARCHIVE="${LIBERO_PLUS_SOURCE_DIR}/libero/libero/assets.zip"
  if [ ! -f "${ARCHIVE}" ]; then
    "${LIBERO_PLUS_ENV}/bin/huggingface-cli" download Sylvest/LIBERO-plus \
      assets.zip --repo-type dataset --local-dir "${LIBERO_PLUS_SOURCE_DIR}/libero/libero"
  fi
  unzip -q -o "${ARCHIVE}" -d "${LIBERO_PLUS_SOURCE_DIR}/libero/libero"
  if [ -d "${NESTED_ASSETS_DIR}" ]; then
    mv "${NESTED_ASSETS_DIR}" "${ASSETS_DIR}"
  fi
fi

"${LIBERO_PLUS_ENV}/bin/python" "${WAM_ROOT}/scripts/setup/configure_libero.py" \
  --source-root "${LIBERO_PLUS_SOURCE_DIR}" \
  --config-dir "${WAM_ROOT}/.runtime/libero-plus"
echo "LIBERO_PLUS_PYTHON=${LIBERO_PLUS_ENV}/bin/python"
echo "LIBERO_PLUS_SOURCE_DIR=${LIBERO_PLUS_SOURCE_DIR}"
