#!/usr/bin/env bash
# Relay the official launcher's Python invocation, adding only Kit force-report
# observation at app startup. The official launcher still owns retries and args.
set -euo pipefail
arguments=("$@")
audit_entry=false
for argument in "${arguments[@]}"; do
  if [[ "$argument" == "src/eval_client/main.py" ]]; then audit_entry=true; fi
done
if [[ "$audit_entry" == true ]]; then
  for ((index=0; index<${#arguments[@]}; index++)); do
    if [[ "${arguments[index]}" == "--kit_args" ]]; then
      value_index=$((index+1))
      arguments[value_index]+=" --exec ${AWAM_GT_SENSOR_BOOTSTRAP:?}"
      break
    fi
  done
fi
exec "${AWAM_GT_REAL_PYTHON:?}" "${arguments[@]}"
