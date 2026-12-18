"""Official BiCoord environment construction for AWAM evaluation workers."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from functools import lru_cache
import hashlib
import os
import sys
import tempfile
import subprocess
import xml.etree.ElementTree as ET

import yaml

from awam.simulation.environments.robotwin import (
    RoboTwinEnvironment,
    configure_sapien_egl,
)
from awam.simulation.environments.factory import build_env_factory

OFFICIAL_SOURCE = Path(__file__).resolve().parents[3] / "third_party" / "BiCoord-Bench"
BENCHMARK_REVISION = "c4577b8808e45c15836945ee23f01f89c8a056c3"
VENDORED_RUNTIME_SHA256 = (
    "66b8b524b54f24d0d2427b8d4eb849d9746630fd585bf84641b44be06ed654fe"
)
CAMERA_URDF = Path("embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf")
CAMERA_CONTRACT = {
    "id": "robodojo-arx-x5-d435-wrist-320x240-v3",
    "mount_position_link6_m": [0.04, 0.0, 0.08],
    "mount_rpy_link6_rad": [0.0, 0.45, 0.0],
    "runtime_optical_offset": [0.0, 0.0, 0.0],
    "resolution": [320, 240],
    "vfov_deg": 62.30350276015159,
    "near_far_m": [0.0001, 10.0],
}


def _patched_camera_urdf(asset_root: str | Path) -> bytes:
    """Return the source robot URDF with the code-owned wrist mounts applied."""
    assets = Path(asset_root).expanduser().resolve()
    urdf_path = assets / CAMERA_URDF
    if not urdf_path.is_file():
        raise FileNotFoundError(f"BiCoord camera URDF is missing: {urdf_path}")
    root = ET.parse(urdf_path).getroot()
    joints = {joint.attrib.get("name"): joint for joint in root.findall("joint")}
    position = " ".join(
        str(value) for value in CAMERA_CONTRACT["mount_position_link6_m"]
    )
    rpy = " ".join(str(value) for value in CAMERA_CONTRACT["mount_rpy_link6_rad"])
    for name in ("left_camera_joint", "right_camera_joint"):
        joint = joints.get(name)
        origin = joint.find("origin") if joint is not None else None
        if origin is None:
            raise ValueError(f"BiCoord camera URDF is missing {name} origin")
        origin.set("xyz", position)
        origin.set("rpy", rpy)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def camera_contract_provenance(asset_root: str | Path) -> dict[str, Any]:
    """Describe both the immutable source asset and effective runtime geometry."""
    assets = Path(asset_root).expanduser().resolve()
    source = assets / CAMERA_URDF
    patched = _patched_camera_urdf(assets)
    return {
        "contract": CAMERA_CONTRACT,
        "source_urdf_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "effective_urdf_sha256": hashlib.sha256(patched).hexdigest(),
    }


def _materialize_assets_overlay(assets: Path, destination: Path) -> None:
    """Mirror assets with only the camera-bearing URDF materialized and patched."""
    destination.mkdir()
    camera_parts = CAMERA_URDF.parts
    source_dir, target_dir = assets, destination
    for depth, part in enumerate(camera_parts[:-1]):
        for child in source_dir.iterdir():
            if child.name != part:
                (target_dir / child.name).symlink_to(
                    child.resolve(), target_is_directory=child.is_dir()
                )
        source_dir = source_dir / part
        target_dir = target_dir / part
        target_dir.mkdir()
    for child in source_dir.iterdir():
        if child.name != camera_parts[-1]:
            (target_dir / child.name).symlink_to(
                child.resolve(), target_is_directory=child.is_dir()
            )
    (destination / CAMERA_URDF).write_bytes(_patched_camera_urdf(assets))


def _vendored_runtime_sha256(root: Path) -> str:
    # The bundled runtime also ships in source archives without a Git index.
    paths = sorted(
        path for path in root.rglob("*")
        if path.is_file()
        and not {".git", "__pycache__", ".pytest_cache"}.intersection(path.relative_to(root).parts)
        and path.suffix not in {".pyc", ".pyo"}
    )
    if not paths:
        raise ValueError("vendored BiCoord runtime is empty")
    digest = hashlib.sha256()
    for path in paths:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _runtime_revision(root: Path) -> str:
    """Read the pinned runtime revision without mutating user Git config.

    The downloaded asset checkout is intentionally owned by the shared data
    account.  Git 2.35+ rejects it unless this exact path is declared safe for
    the one command.  The repository contents are still checked against the
    pinned revision below.
    """
    return subprocess.run(
        ["git", "-c", f"safe.directory={root}", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()


@lru_cache(maxsize=4)
def _official_runtime_overlay(asset_root: Path) -> Path:
    """Load vendored official Python/configs with the runtime's downloaded assets.

    The official checkout intentionally omits large simulation assets. The
    overlay is process-local and persists because upstream resolves paths from
    module files and the current working directory throughout an episode.
    """
    source = OFFICIAL_SOURCE.resolve()
    assets = asset_root.expanduser().resolve()
    contract = CAMERA_CONTRACT
    required = (
        source / "envs/_base_task.py",
        source / "script/eval_policy.py",
        source / "task_config/demo_clean.yml",
        assets,
    )
    if any(not path.exists() for path in required):
        raise FileNotFoundError(
            f"official BiCoord reset source/assets incomplete: {required}"
        )
    for name, loaded in sys.modules.items():
        if name != "envs" and not name.startswith("envs."):
            continue
        location = getattr(loaded, "__file__", None)
        if location and not Path(location).resolve().is_relative_to(source):
            raise RuntimeError(
                "non-official BiCoord env modules already loaded in this process"
            )
    token = hashlib.sha256(f"{source}:{asset_root}:{os.getpid()}".encode()).hexdigest()[
        :16
    ]
    overlay = Path(tempfile.gettempdir()) / f"awam_bicoord_official_{token}"
    overlay.mkdir(exist_ok=True)
    configs = sys.modules.get("envs._GLOBAL_CONFIGS")
    if configs is not None and Path(configs.ROOT_PATH).resolve() != overlay.resolve():
        raise RuntimeError("BiCoord env modules are bound to a different asset runtime")
    for name, target in (
        ("envs", source / "envs"),
        ("script", source / "script"),
        ("description", source / "description"),
    ):
        link = overlay / name
        if link.is_symlink():
            if link.resolve() != target.resolve():
                raise RuntimeError(f"BiCoord official overlay drift: {link}")
        elif link.exists():
            raise RuntimeError(f"BiCoord official overlay has non-symlink: {link}")
        else:
            link.symlink_to(target.resolve(), target_is_directory=True)
    overlay_assets = overlay / "assets"
    if not overlay_assets.exists():
        _materialize_assets_overlay(assets, overlay_assets)
    effective_urdf = overlay_assets / CAMERA_URDF
    expected_sha = camera_contract_provenance(assets)["effective_urdf_sha256"]
    if hashlib.sha256(effective_urdf.read_bytes()).hexdigest() != expected_sha:
        raise RuntimeError(
            "BiCoord effective camera URDF failed contract materialization"
        )

    # Camera geometry belongs to the selected assets contract, not to the
    # vendored benchmark checkout. Materialize process-local task configs so a
    # camera ablation never edits third_party/BiCoord-Bench or silently mixes
    # mount/FOV and resolution variants.
    task_config = overlay / "task_config"
    task_config.mkdir(exist_ok=True)
    for path in (source / "task_config").iterdir():
        destination = task_config / path.name
        if destination.exists() or destination.is_symlink():
            continue
        if path.suffix not in {".yml", ".yaml"}:
            destination.symlink_to(path.resolve(), target_is_directory=path.is_dir())
            continue
        payload = yaml.safe_load(path.read_text())
        camera = payload.setdefault("camera", {})
        resolution = contract["resolution"]
        near_far = contract["near_far_m"]
        optical = contract["runtime_optical_offset"]
        camera.update(
            {
                "wrist_camera_position": optical,
                "wrist_camera_pitch": 0.0,
                "wrist_camera_fovy": contract["vfov_deg"],
                "wrist_camera_near": near_far[0],
                "wrist_camera_far": near_far[1],
                "wrist_camera_width": resolution[0],
                "wrist_camera_height": resolution[1],
            }
        )
        destination.write_text(yaml.safe_dump(payload, sort_keys=False))
    return overlay


def validate_bicoord_runtime(runtime: str | Path) -> Path:
    root = Path(runtime).expanduser().resolve()
    required = (root / "envs", root / "script/eval_policy.py")
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"BiCoord live runtime is incomplete: {missing}")
    git_dir = root / ".git"
    if not git_dir.exists():
        if root != OFFICIAL_SOURCE.resolve():
            raise ValueError("BiCoord runtime lacks revision provenance (.git)")
        digest = _vendored_runtime_sha256(root)
        if digest != VENDORED_RUNTIME_SHA256:
            raise ValueError(
                f"vendored BiCoord runtime content drift: {digest} != {VENDORED_RUNTIME_SHA256}"
            )
        return root
    revision = _runtime_revision(root)
    if revision != BENCHMARK_REVISION:
        raise ValueError(
            f"BiCoord revision mismatch: {revision} != {BENCHMARK_REVISION}"
        )
    return root


def _configure_sapien_render_device(render_device: str | None = None) -> None:
    """Bind vendored SAPIEN rendering without editing the pinned runtime.

    The deprecated ``sapien.core.SapienRenderer`` wrapper ignores device
    arguments.  In a dual-visible-GPU worker that can make Vulkan/OIDN select
    the Planner GPU and fail CUDA interop before Qwen loads.  Replace only the
    process-local constructor used by BiCoord; the vendored source and its
    release hash remain byte-identical.
    """
    alias = render_device or os.environ.get("AWAM_SAPIEN_RENDER_DEVICE")
    if not alias:
        return
    import sapien.core as sapien_core
    import sapien.render as sapien_render

    device = sapien_core.Device(alias)

    def renderer_on_bound_device(*_args: Any, **_kwargs: Any) -> Any:
        return sapien_render.SapienRenderer(device)

    sapien_core.SapienRenderer = renderer_on_bound_device


def build_bicoord_environment(
    task: str,
    seed: int,
    *,
    runtime_root: str | Path,
    assets_root: str | Path | None = None,
    task_config: str = "demo_clean",
    render_device: str | None = None,
) -> RoboTwinEnvironment:
    """Reset with vendored official BiCoord code and downloaded runtime assets."""
    configure_sapien_egl()
    runtime = validate_bicoord_runtime(runtime_root)
    configured_assets = (
        assets_root
        if assets_root is not None
        else os.environ.get("EVOENV_ROBOTWIN_ASSETS") or runtime / "assets"
    )
    assets = Path(configured_assets).expanduser().resolve()
    # Ray workers are resident and may have just served a RoboTwin prompt. Both
    # benchmarks own a top-level ``envs`` package, so keeping that package in
    # sys.modules binds BiCoord to RoboTwin source and breaks dynamic task imports.
    for name in tuple(sys.modules):
        if name == "envs" or name.startswith("envs."):
            del sys.modules[name]
    _configure_sapien_render_device(render_device)
    source_overlay = _official_runtime_overlay(assets)
    factory = build_env_factory(
        source_overlay, task_config=task_config, is_test=True, eval_mode=True
    )
    env: Any = factory(task, int(seed))
    return RoboTwinEnvironment(env, batched_actions=False)
