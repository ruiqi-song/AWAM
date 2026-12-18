#!/usr/bin/env bash
# The selected Python environment owns dependencies; never patch official sources.
set -euo pipefail
repository_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
official_root="${ROBODOJO_OFFICIAL_ROOT:-${repository_root}/outputs/robodojo_official/source}"
if [[ $# -lt 1 ]]; then
  echo "usage: $0 policy [XPolicyLab server args...] | evaluate <official eval_policy.sh args...>" >&2
  exit 2
fi
mode="$1"
shift
if [[ "$mode" == "suite" ]]; then
  cd "$repository_root"
  exec python -m awam.evaluation.robodojo_official "$@"
fi
cd "$repository_root"
# Verify the frozen evaluator, including its submodules, before either process.
python - "$official_root" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]).resolve()
manifest=json.loads((root/'official_source_manifest.json').read_text())
for name,expected in manifest['files_sha256'].items():
    file=root/name
    if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
        raise RuntimeError('official source changed: '+name)
if (root/'XPolicyLab/policy/AWAM').resolve()!=Path('awam/adapters/robodojo').resolve():
    raise RuntimeError('AWAM policy overlay differs from owned adapter')
PY
export PYTHONPATH="${official_root}:${official_root}/XPolicyLab:${repository_root}:${repository_root}/third_party/RPent:${repository_root}/train_wam/model/src:${PYTHONPATH:-}"
case "$mode" in
  policy)
    exec python "$official_root/XPolicyLab/setup_policy_server.py" \
      --config_path "$repository_root/awam/adapters/robodojo/deploy.yml" "$@"
    ;;
  evaluate)
    # Editable installs may point at a mutable worktree. Pin simulator imports
    # to the same exported submodule trees checked above.
    for package_root in "$official_root"/third_party/IsaacLab/source/*; do
      if [[ -d "$package_root" ]]; then
        export PYTHONPATH="$package_root:$PYTHONPATH"
      fi
    done
    export PYTHONPATH="$official_root/third_party/curobo:$PYTHONPATH"
    python - "$official_root" <<'PYCODE'
import importlib.util,json,sys
from pathlib import Path
root=Path(sys.argv[1]).resolve()
origins={}
for name in ('isaaclab','isaaclab_assets','isaaclab_tasks','isaaclab_rl','isaaclab_mimic','curobo'):
    spec=importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        raise RuntimeError('official dependency is missing: '+name)
    path=Path(spec.origin).resolve()
    if not path.is_relative_to(root/'third_party'):
        raise RuntimeError('simulator import escapes frozen official source: '+name)
    origins[name]=str(path.relative_to(root))
print('[AWAM official dependency origins] '+json.dumps(origins))
PYCODE
    export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
    # Pass all task/seed/device arguments to the original launcher unchanged.
    exec bash "$official_root/scripts/eval_policy.sh" --root_dir "$official_root" "$@"
    ;;
  *) echo "unknown mode: $mode" >&2; exit 2 ;;
esac
