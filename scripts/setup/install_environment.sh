#!/usr/bin/env bash
# Install or restore the project awam environment.

# Install the shared WAM SFT and RPent Planner runtime.
#
# Usage:
#   bash scripts/setup/install_environment.sh source
#   bash scripts/setup/install_environment.sh archive
#   EVOENV_CONDA_ENV=myenv bash scripts/setup/install_environment.sh source
#   EVOENV_ARCHIVE=/path/to/awam.tar.gz bash scripts/setup/install_environment.sh archive
#
# With no argument, the script keeps the historical behavior and installs from
# package indexes (source mode). Archive mode restores a conda-pack bundle and
# then re-registers the repository's editable packages at their local paths.
#
# The environment keeps the Hopper-safe Torch 2.6/cu126 stack used by
# RoboTwin and the Transformers 5.3 stack used by this environment. The
# vendored projects are installed with --no-deps because their metadata pins
# mutually incompatible Torch/Transformers versions.

set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'USAGE'
Usage: scripts/setup/install_environment.sh [source|archive]

Install the WAM and RPent runtime into the selected Conda environment.
source (default): install packages and register the local projects.
archive: restore EVOENV_ARCHIVE, then register the local projects.

EVOENV_CONDA_EXE and EVOENV_CONDA_ENV select Conda and the environment.
EVOENV_INSTALL_CUDA_EXTENSIONS=0 skips CUDA extensions.
USAGE
  exit 0
fi

# Reach Nanjing University's mirrors directly while retaining the system proxy
# for GitHub and upstream-only artifacts. Override the list when required by a
# site-specific network policy.
MIRROR_NO_PROXY="${EVOENV_NO_PROXY_HOSTS:-mirror.nju.edu.cn}"
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}${MIRROR_NO_PROXY}"
export no_proxy="${no_proxy:+${no_proxy},}${MIRROR_NO_PROXY}"

# Use Nanjing University for regular Python, Conda, and PyTorch CUDA packages.
# openai-codex prereleases keep their upstream index because they are not
# available from the mirror.
export PIP_INDEX_URL="${EVOENV_PIP_INDEX_URL:-https://mirror.nju.edu.cn/pypi/web/simple}"
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-180}"

ENV_NAME="${EVOENV_CONDA_ENV:-awam}"
CONDA_EXE="${EVOENV_CONDA_EXE:-conda}"
INSTALL_METHOD="${1:-${EVOENV_INSTALL_METHOD:-source}}"
PYTHON_VERSION="${EVOENV_PYTHON_VERSION:-3.10}"
REQUIRE_CUDA="${EVOENV_REQUIRE_CUDA:-0}"
INSTALL_CUDA_EXTENSIONS="${EVOENV_INSTALL_CUDA_EXTENSIONS:-1}"
CONDA_MAIN_CHANNEL="${EVOENV_CONDA_MAIN_CHANNEL:-https://mirror.nju.edu.cn/anaconda/pkgs/main}"
LIBXCRYPT_PACKAGE="${EVOENV_LIBXCRYPT_PACKAGE:-libxcrypt-devel-el8-x86_64}"
TORCH_INDEX_URL="${EVOENV_TORCH_INDEX_URL:-https://mirror.nju.edu.cn/pytorch/whl/cu126}"
CODEX_INDEX_URL="${EVOENV_CODEX_INDEX_URL:-https://pypi.org/simple}"
CUROBO_SOURCE="${EVOENV_CUROBO_SOURCE:-git+https://github.com/NVlabs/curobo.git@d64c4b005459db10c5dd867d8b30a87d5bda9bdb}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ROBOTWIN_ROOT="${PROJECT_ROOT}/third_party/RoboTwin"
WAM_MODEL_ROOT="${PROJECT_ROOT}/train_wam/model"
RPENT_ROOT="${PROJECT_ROOT}/third_party/RPent"
ENV_ARCHIVE="${EVOENV_ARCHIVE:-${PROJECT_ROOT}/data/environments/awam.tar.gz}"
GIT_PROXY="${EVOENV_GIT_PROXY:-${HTTPS_PROXY:-${https_proxy:-}}}"

die() {
  echo "ERROR: $*" >&2
  exit 1
}

command -v "${CONDA_EXE}" >/dev/null 2>&1 || die "Conda is required; set EVOENV_CONDA_EXE if it is not on PATH."
[[ $# -le 1 ]] || die "Usage: $0 [source|archive]"
case "${INSTALL_METHOD}" in
  source|archive) ;;
  *) die "Unknown install method '${INSTALL_METHOD}'; expected 'source' or 'archive'." ;;
esac

for required_path in \
  "${ROBOTWIN_ROOT}/scripts/requirements.txt" \
  "${PROJECT_ROOT}/third_party/BiCoord-Bench/envs/_base_task.py" \
  "${PROJECT_ROOT}/scripts/setup/requirements_planner.lock.txt" \
  "${WAM_MODEL_ROOT}/pyproject.toml" \
  "${RPENT_ROOT}/pyproject.toml"; do
  [[ -e "${required_path}" ]] || die "Missing vendored dependency file: ${required_path}"
done

if [[ "${INSTALL_METHOD}" == "source" ]]; then
  if ! "${CONDA_EXE}" run -n "${ENV_NAME}" python -c 'import sys' >/dev/null 2>&1; then
    echo "Creating Conda environment '${ENV_NAME}' (Python ${PYTHON_VERSION})..."
    "${CONDA_EXE}" create -y -n "${ENV_NAME}" --override-channels \
      -c "${CONDA_MAIN_CHANNEL}" "python=${PYTHON_VERSION}" pip
  else
    echo "Reusing existing Conda environment '${ENV_NAME}'."
  fi
  ENV_PREFIX="$("${CONDA_EXE}" run -n "${ENV_NAME}" python -c 'import sys; print(sys.prefix)')"
else
  [[ -f "${ENV_ARCHIVE}" ]] || die "Environment archive not found: ${ENV_ARCHIVE}"
  CONDA_BASE="$("${CONDA_EXE}" info --base)"
  ENV_PREFIX="${EVOENV_PREFIX:-${CONDA_BASE}/envs/${ENV_NAME}}"
  if [[ -e "${ENV_PREFIX}" ]]; then
    [[ -d "${ENV_PREFIX}" ]] || die "Archive target exists and is not a directory: ${ENV_PREFIX}"
    [[ -z "$(find "${ENV_PREFIX}" -mindepth 1 -maxdepth 1 -print -quit)" ]] || \
      die "Archive target is not empty; refusing to overwrite: ${ENV_PREFIX}"
  fi

  CHECKSUM_FILE="${ENV_ARCHIVE}.sha256"
  if [[ -f "${CHECKSUM_FILE}" ]]; then
    echo "Verifying archive checksum..."
    (
      cd "$(dirname "${ENV_ARCHIVE}")"
      sha256sum -c "$(basename "${CHECKSUM_FILE}")"
    )
  else
    echo "WARNING: No checksum file found at ${CHECKSUM_FILE}; continuing without SHA-256 verification." >&2
  fi

  echo "Restoring '${ENV_NAME}' from ${ENV_ARCHIVE} to ${ENV_PREFIX}..."
  mkdir -p "${ENV_PREFIX}"
  tar -xzf "${ENV_ARCHIVE}" -C "${ENV_PREFIX}"
  [[ -x "${ENV_PREFIX}/bin/conda-unpack" ]] || die "Archive does not contain bin/conda-unpack."
  "${ENV_PREFIX}/bin/conda-unpack"
fi

run_python() {
  "${CONDA_EXE}" run --no-capture-output -p "${ENV_PREFIX}" python "$@"
}

run_pip() {
  if [[ -n "${GIT_PROXY}" ]]; then
    GIT_CONFIG_COUNT=2 \
      GIT_CONFIG_KEY_0=http.proxy GIT_CONFIG_VALUE_0="${GIT_PROXY}" \
      GIT_CONFIG_KEY_1=https.proxy GIT_CONFIG_VALUE_1="${GIT_PROXY}" \
      run_python -m pip "$@"
  else
    run_python -m pip "$@"
  fi
}

echo "Using environment: ${ENV_NAME}"
run_python --version

if [[ "${INSTALL_METHOD}" == "source" ]]; then
run_pip install --upgrade 'pip<27' wheel setuptools==69.5.1 packaging ninja

if [[ "${INSTALL_CUDA_EXTENSIONS}" == "1" ]]; then
echo "Installing the CUDA 12.6 build toolchain required by cuRobo..."
"${CONDA_EXE}" install -y -n "${ENV_NAME}" --override-channels \
  -c https://conda.anaconda.org/nvidia \
  -c "${CONDA_MAIN_CHANNEL}" \
  cuda-nvcc=12.6 cuda-cudart-dev=12.6 cuda-cccl=12.6 \
  cuda-libraries-dev=12.6 "${LIBXCRYPT_PACKAGE}"
CUDA_HOME="$("${CONDA_EXE}" run -n "${ENV_NAME}" python -c 'import sys; print(sys.prefix)')"
CUDA_TARGET_DIR="${CUDA_HOME}/targets/x86_64-linux"
export CUDA_HOME
export CUB_HOME="${CUDA_TARGET_DIR}/include"
export PATH="${CUDA_HOME}/bin:${PATH}"
export CPATH="${CUDA_TARGET_DIR}/include:${CPATH:-}"
export LIBRARY_PATH="${CUDA_TARGET_DIR}/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${CUDA_TARGET_DIR}/lib:${CUDA_HOME}/lib:${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export MAX_JOBS="${MAX_JOBS:-32}"
nvcc --version | grep -q 'release 12.6' || die "CUDA 12.6 nvcc is required for cuRobo."
fi

echo "Removing CUDA extensions compiled against another Torch build..."
run_pip uninstall -y flash-attn pytorch3d nvidia-curobo || true

echo "Installing the Hopper-safe Torch 2.6.0 + CUDA 12.6 stack..."
run_pip install \
  torch==2.6.0 torchvision==0.21.0 \
  --index-url "${TORCH_INDEX_URL}"

echo "Installing RoboTwin, project, and test dependencies..."
run_pip install \
  numpy==1.26.4 scipy==1.10.1 \
  scikit-image==0.21.0 yourdfpy==0.0.60 'setuptools-scm>=6.2' \
  opencv-python==4.10.0.84 opencv-python-headless==4.10.0.84 \
  transforms3d==0.4.2 sapien==3.0.0b1 mplib==0.2.1 \
  gymnasium==0.29.1 trimesh==4.4.3 open3d==0.18.0 \
  imageio==2.34.2 imageio-ffmpeg==0.6.0 pillow==11.3.0 \
  'pydantic>=2.5' 'PyYAML>=6' 'h5py>=3.8' 'rich>=13.7' \
  wandb==0.23.1 termcolor av==17.1.0 matplotlib \
  toppra==0.6.9 pycollada numpy-quaternion 'pytest>=8,<9'

echo "Installing WAM dataset, SFT and inference dependencies..."
run_pip install \
  accelerate==1.12.0 deepspeed==0.18.5 hydra-core==1.3.2 \
  datasets==2.19.1 pyarrow==15.0.2 einops jsonlines \
  sentencepiece==0.1.99 transformers==5.3.0 safetensors \
  boto3==1.35.99 ftfy==6.3.1 gitpython modelscope \
  omegaconf==2.3.1 pandas

echo "Installing the locked RPent/PydanticAI planner boundary..."
run_pip install -r "${PROJECT_ROOT}/scripts/setup/requirements_planner.lock.txt" \
  --extra-index-url "${CODEX_INDEX_URL}"

if [[ "${INSTALL_CUDA_EXTENSIONS}" == "1" ]]; then
  command -v nvcc >/dev/null 2>&1 || die \
    "nvcc is required to build CUDA extensions; set EVOENV_INSTALL_CUDA_EXTENSIONS=0 to skip them."
  # One installer supports both Hopper and L20; an explicit override still wins.
  if [[ -z "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
    TORCH_CUDA_ARCH_LIST="$(run_python - <<'ARCH_PY'
import torch
arches = sorted({f"{major}.{minor}" for major, minor in (
    torch.cuda.get_device_capability(index)
    for index in range(torch.cuda.device_count())
)})
print(";".join(arches) if arches else "9.0")
ARCH_PY
)"
  fi
  export TORCH_CUDA_ARCH_LIST
  echo "Building CUDA extensions for ${TORCH_CUDA_ARCH_LIST} against Torch 2.6.0/cu126..."
  FLASH_ATTENTION_FORCE_BUILD=TRUE run_pip install \
    flash-attn==2.8.3.post1 --no-build-isolation --no-cache-dir --force-reinstall --no-deps
  run_pip install \
    'git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47' \
    --no-build-isolation
  # RoboTwin's vendored snapshot does not include cuRobo. Install the exact
  # upstream v0.7.8 commit used by RoboTwin instead of assuming an untracked
  # checkout exists below third_party/RoboTwin/envs.
  run_pip install "${CUROBO_SOURCE}" --no-build-isolation --no-deps
  run_pip install warp-lang==1.12.0 setuptools==69.5.1
else
  echo "Skipping flash-attn, PyTorch3D, and CuRobo (EVOENV_INSTALL_CUDA_EXTENSIONS=0)."
fi

fi

echo "Registering the current vendored WAM and Planner packages..."
run_pip install -e "${WAM_MODEL_ROOT}" --no-deps
run_pip install -e "${RPENT_ROOT}" --no-deps

echo "Applying idempotent RoboTwin compatibility edits..."
run_python "${SCRIPT_DIR}/patch_robotwin_dependencies.py"

DATA_ROOT="${EVOENV_DATA_ROOT:-${PROJECT_ROOT}/data/datasets}"
if [[ -d "${DATA_ROOT}/assets/embodiments" && -d "${DATA_ROOT}/assets/objects" ]]; then
  echo "Validating the canonical RoboTwin data root at ${DATA_ROOT}/assets..."
  PYTHON_BIN="${ENV_PREFIX}/bin/python" \
    "${SCRIPT_DIR}/configure_assets.sh" "${DATA_ROOT}"
else
  echo "RoboTwin data assets are not present at ${DATA_ROOT}; skipping data validation."
  echo "After transferring data, run: scripts/setup/configure_assets.sh /path/to/data"
fi

echo "Registering the repository root on Python's import path..."
EVOENV_PROJECT_ROOT="${PROJECT_ROOT}" run_python - <<'PY'
import os
import site
from pathlib import Path

root = Path(os.environ["EVOENV_PROJECT_ROOT"]).resolve()
target = Path(site.getsitepackages()[0]) / "awam_project.pth"
target.write_text(str(root) + "\n", encoding="utf-8")
print(target)
PY

echo "Validating the unified environment..."
EVOENV_REQUIRE_CUDA="${REQUIRE_CUDA}" \
EVOENV_CHECK_CUDA_EXTENSIONS="${INSTALL_CUDA_EXTENSIONS}" \
run_python - <<'PY'
import importlib
import os
import sys

import torch

print("python:", sys.version.split()[0])
print("torch:", torch.__version__)
print("torch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

required = [
    "awam", "awam.contracts", "awam.simulation", "train_wam.data", "train_awam",
    "hydra", "transformers", "accelerate", "deepspeed", "pyarrow", "av",
    "sapien", "mplib", "wam", "rpent", "pydantic_ai",
]
if os.environ.get("EVOENV_CHECK_CUDA_EXTENSIONS") == "1":
    required += ["flash_attn", "pytorch3d", "curobo"]

failed = []
for name in required:
    try:
        module = importlib.import_module(name)
        print(f"{name}: OK ({getattr(module, '__version__', 'unknown')})")
    except Exception as exc:
        failed.append(name)
        print(f"{name}: FAIL ({type(exc).__name__}: {exc})")

if torch.__version__.split("+")[0] != "2.6.0":
    raise SystemExit(f"Unexpected Torch version: {torch.__version__}")
if torch.version.cuda != "12.6":
    raise SystemExit(f"Unexpected Torch CUDA version: {torch.version.cuda}")
if os.environ.get("EVOENV_REQUIRE_CUDA") == "1" and not torch.cuda.is_available():
    raise SystemExit("CUDA is required but unavailable")
if (os.environ.get("EVOENV_CHECK_CUDA_EXTENSIONS") == "1" and
        torch.cuda.is_available()):
    from curobo.curobolib.ls import update_best

    count, width = 200, 7
    best_cost = torch.full((count, 1), 10.0, device="cuda")
    best_q = torch.zeros((count, width), device="cuda")
    best_iteration = torch.zeros((count, 1), device="cuda", dtype=torch.int16)
    current_iteration = torch.zeros((1,), device="cuda", dtype=torch.int16)
    cost = torch.full((count, 1), 5.0, device="cuda")
    q = torch.arange(count * width, device="cuda", dtype=torch.float32).reshape(count, width)
    result = update_best(
        best_cost, best_q, best_iteration, current_iteration, cost, q, width, 0)
    torch.cuda.synchronize()
    if not torch.equal(result[0], cost) or not torch.equal(result[1], q):
        raise SystemExit("cuRobo line_search_cu.update_best returned invalid results")
    print("cuRobo line_search_cu.update_best: OK")

if failed:
    raise SystemExit("Import validation failed: " + ", ".join(failed))
PY

echo
echo "Environment '${ENV_NAME}' is ready at ${ENV_PREFIX}."
echo "Activate it with: conda activate ${ENV_PREFIX}"
echo "Datasets and assets: ${DATA_ROOT}; configure run-specific models through the owning CLI."
