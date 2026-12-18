#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

for argument in "$@"; do
  if [[ "${argument}" == "--help" || "${argument}" == "-h" ]]; then
    exec "${AWAM_PY:-python}" -m train_wam.train "$@"
  fi
done

exec "${AWAM_PY:-python}" -m accelerate.commands.launch \
  --config_file "${PROJECT_ROOT}/train_wam/configs/accelerate.yaml" \
  --num_processes "${WAM_NUM_PROCESSES:-1}" \
  -m train_wam.train "$@"
