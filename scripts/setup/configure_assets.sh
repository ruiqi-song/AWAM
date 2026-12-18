#!/usr/bin/env bash
# Configure canonical simulator asset paths.

# Validate and normalize files inside the one canonical RoboTwin data root.
# This script never creates asset copies or symbolic links.

set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'USAGE'
Usage: scripts/setup/configure_assets.sh [DATA_ROOT]

Normalize the CuRobo URDF and collision paths under DATA_ROOT/assets.
DATA_ROOT defaults to EVOENV_DATA_ROOT or the repository's data/datasets.
PYTHON_BIN selects the Python interpreter.
USAGE
  exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATA_ROOT="${1:-${EVOENV_DATA_ROOT:-${PROJECT_ROOT}/data/datasets}}"
DATA_ROOT="$(readlink -f "${DATA_ROOT}")"
DATA_ASSETS="${DATA_ROOT}/assets"

for required in "${DATA_ASSETS}/embodiments" "${DATA_ASSETS}/objects"; do
  [[ -d "${required}" ]] || { echo "Missing required data directory: ${required}" >&2; exit 1; }
done

PYTHON_BIN="${PYTHON_BIN:-python}"
EVOENV_ROBOTWIN_ASSETS="${DATA_ASSETS}" "${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path

assets = Path(os.environ["EVOENV_ROBOTWIN_ASSETS"]).resolve()
aloha = assets / "embodiments" / "aloha-agilex"
for side in ("left", "right"):
    path = aloha / f"curobo_{side}.yml"
    if not path.is_file():
        raise SystemExit(f"Missing CuRobo configuration: {path}")
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        prefix = line[: len(line) - len(line.lstrip())]
        if line.lstrip().startswith("urdf_path:"):
            line = prefix + "urdf_path: " + str(
                aloha / "urdf" / "arx5_description_isaac.urdf")
        elif line.lstrip().startswith("collision_spheres:"):
            line = prefix + "collision_spheres: " + str(
                aloha / f"collision_aloha_{side}.yml")
        lines.append(line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"normalized: {path}")
PY

echo "Canonical RoboTwin data root: ${DATA_ROOT}"
echo "No asset copy or symbolic link was created."
