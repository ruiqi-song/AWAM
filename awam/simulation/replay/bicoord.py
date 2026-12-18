"""BiCoord exact-replay backend isolated from dataset orchestration."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def run_episode(*, task: str, episode: int, source: Path, runtime: Path,
                output: Path, gpu: int, compare_rgb: bool,
                recaptured_hdf5: Path | None = None,
                retain_failed_output: bool = False,
                trajectory_only: bool = False) -> dict:
    episode_output = output / task / f"episode{episode}"
    episode_output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-m",
        "awam.simulation.replay.runner",
        "--runtime", str(runtime), "--source", str(source),
        "--task", task, "--episode", str(episode),
        "--output", str(episode_output), "--benchmark-origin", "bicoord",
    ]
    if compare_rgb:
        command.append("--compare-rgb")
    if trajectory_only:
        command.append("--trajectory-only")
    if recaptured_hdf5 is not None:
        command.extend(["--recaptured-hdf5", str(recaptured_hdf5)])
    if task == "place_plate_and_cup":
        # BiCoord ships task-local repaired donor objects beside the native
        # episodes.  Prefer that source-owned identity; the common runtime
        # asset is only a compatibility fallback for older source layouts.
        donor = source / "objects/003_plate_large"
        if not donor.is_dir():
            donor = runtime / "assets/objects/003_plate_large"
        command.extend([
            "--object-contact-repair", "003_plate",
            str(donor),
        ])
    elif task == "sweep_block":
        command.extend([
            "--object-contact-repair", "082_smallshovel",
            str(runtime / "assets/objects/082_smallshovel/model_data2.json"),
        ])
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    sapien = (Path(sys.executable).parent.parent /
              "lib/python3.10/site-packages/sapien/vulkan_library")
    egl_vendor = sapien / "10_nvidia.json"
    vulkan_icd = sapien / "nvidia_icd.json"
    if not (egl_vendor.is_file() and vulkan_icd.is_file()):
        raise FileNotFoundError(
            f"SAPIEN bundled NVIDIA ICD is incomplete: {egl_vendor}, {vulkan_icd}")
    environment["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(egl_vendor)
    environment["VK_ICD_FILENAMES"] = str(vulkan_icd)
    environment.pop("DISPLAY", None)
    started = time.time()
    completed = subprocess.run(command, env=environment, text=True,
                               capture_output=True, check=False)
    manifest_path = episode_output / "manifest.json"
    manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_path.is_file() else {})
    result = {
        "benchmark_origin": "bicoord", "task": task, "episode": episode,
        "gpu": gpu, "exit_code": completed.returncode,
        "status": manifest.get("status", "MISSING_MANIFEST"),
        "elapsed_seconds": time.time() - started,
        "manifest": str(manifest_path.resolve()),
        "stdout_tail": completed.stdout[-2000:],
        "stderr_tail": completed.stderr[-2000:],
        "runtime_error": manifest.get('runtime_error'),
        "joint_parity": manifest.get('joint_parity'),
        "endpose_parity": manifest.get('endpose_parity'),
        "terminal": manifest.get('terminal'),
        "recaptured_hdf5": manifest.get('recaptured_hdf5'),
        "recaptured_hdf5_sha256": manifest.get('recaptured_hdf5_sha256'),
    }
    if (not retain_failed_output and not (trajectory_only and result["status"] == "TRAJECTORY_CAMERA_RECAPTURE")
            and result["status"] not in {"EXACT_REPLAY", "ACTION_EXACT_CAMERA_RECAPTURE"}
            and episode_output.exists()):
        shutil.rmtree(episode_output)
        result["discarded_non_exact_output"] = True
    elif (retain_failed_output
          and result["status"] not in {"EXACT_REPLAY", "ACTION_EXACT_CAMERA_RECAPTURE"}
          and episode_output.exists()):
        result["retained_non_exact_output"] = True
    return result
