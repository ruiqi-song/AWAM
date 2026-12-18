"""RoboTwin native simulator backend.

Only this module knows the temporary native source layout and the current
simulator episode executable. Dataset orchestration must not import simulator
packages or mutate the runtime tree. The executable belongs to simulation.
"""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def bind_archive_provenance(manifest_path: Path, archive: Path,
                            episode: int) -> None:
    """Replace expired temporary paths with verified persistent ZIP members."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recorded = manifest.get("inputs", {})
    recorded_by_name = {Path(path).name: digest for path, digest in recorded.items()}
    suffixes = ("seed.txt", "scene_info.json", f"episode{episode}.pkl",
                f"episode{episode}.hdf5", f"episode{episode}.json")
    members = []
    with zipfile.ZipFile(archive) as handle:
        for suffix in suffixes:
            matches = [name for name in handle.namelist()
                       if name == suffix or name.endswith("/" + suffix)]
            if not matches:
                continue
            if len(matches) != 1:
                raise ValueError(f"ambiguous ZIP member suffix {suffix}: {archive}")
            info = handle.getinfo(matches[0])
            digest = _sha256_bytes(handle.read(info))
            expected = recorded_by_name.get(Path(suffix).name)
            if expected is not None and digest != expected:
                raise ValueError(f"ZIP member hash differs from replay input: {matches[0]}")
            members.append({"member": matches[0], "sha256": digest,
                            "size": info.file_size, "crc32": f"{info.CRC:08x}"})
    manifest["inputs"] = {
        "native_archive": str(archive.resolve()),
        "archive_members": members,
        "temporary_paths_retained": False,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")


def _extract_episode(archive: Path, task: str, episode: int, target: Path,
                     source_variant: str = "clean") -> Path:
    with zipfile.ZipFile(archive) as handle:
        names = set(handle.namelist())
        roots = {Path(name).parts[0] for name in names if name}
        if len(roots) != 1:
            raise ValueError(f"archive must contain exactly one root: {archive}")
        root = next(iter(roots))
        wanted = {
            f"{root}/seed.txt", f"{root}/scene_info.json",
            f"{root}/_traj_data/episode{episode}.pkl",
            f"{root}/data/episode{episode}.hdf5",
        }
        missing = wanted - names
        if missing:
            raise FileNotFoundError(f"{archive}: missing {sorted(missing)}")
        for member in sorted(wanted):
            handle.extract(member, target)
    source = target / "source"
    expected = source / task / f"demo_{source_variant}"
    expected.parent.mkdir(parents=True)
    shutil.move(str(target / root), expected)
    return source


def run_task(*, task: str, archive: Path, episodes: tuple[int, ...],
             runtime: Path, output: Path, gpu: int,
             compare_rgb: bool,
             source_variant: str = "clean") -> dict:
    """Replay one task serially; task-level parallelism is owned by the builder."""
    if source_variant not in {"clean", "randomized"}:
        raise ValueError(f"unsupported source variant: {source_variant}")
    if ("randomized" in archive.name) != (source_variant == "randomized"):
        raise ValueError("archive variant differs from simulator configuration")
    task_output = output / task
    task_output.mkdir(parents=True, exist_ok=True)
    results = []
    for episode in episodes:
        output_episode = episode
        episode_output = task_output / f"episode{output_episode}"
        with tempfile.TemporaryDirectory(prefix=f"primitive_robotwin_{task}_") as raw:
            source = _extract_episode(archive, task, episode, Path(raw), source_variant)
            command = [
                sys.executable, "-m",
                "awam.simulation.replay.runner",
                "--runtime", str(runtime), "--source", str(source),
                "--task", task, "--episode", str(episode),
                "--output", str(episode_output),
                "--benchmark-origin", "robotwin",
                "--task-config", f"demo_{source_variant}",
            ]
            if compare_rgb:
                command.append("--compare-rgb")
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            sapien = (Path(sys.executable).parent.parent /
                      "lib/python3.10/site-packages/sapien/vulkan_library")
            environment.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES",
                                   str(sapien / "10_nvidia.json"))
            environment.setdefault("VK_ICD_FILENAMES", str(sapien / "nvidia_icd.json"))
            started = time.time()
            completed = subprocess.run(command, env=environment, text=True,
                                       capture_output=True, check=False)
            manifest_path = episode_output / "manifest.json"
            if manifest_path.is_file():
                bind_archive_provenance(manifest_path, archive, episode)
                value = json.loads(manifest_path.read_text(encoding="utf-8"))
                value["episode"] = output_episode
                value["native_episode"] = episode
                value["source_variant"] = source_variant
                manifest_path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
        manifest_path = episode_output / "manifest.json"
        manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                    if manifest_path.is_file() else {})
        results.append({
            "episode": output_episode, "native_episode": episode,
            "source_variant": source_variant, "exit_code": completed.returncode,
            "status": manifest.get("status", "MISSING_MANIFEST"),
            "elapsed_seconds": time.time() - started,
            "stdout_tail": completed.stdout[-2000:],
            "stderr_tail": completed.stderr[-2000:],
            "runtime_error": manifest.get('runtime_error'),
            "joint_parity": manifest.get('joint_parity'),
            "endpose_parity": manifest.get('endpose_parity'),
        })
        if results[-1]["status"] != "EXACT_REPLAY" and episode_output.exists():
            shutil.rmtree(episode_output)
            results[-1]["discarded_non_exact_output"] = True
    return {"task": task, "gpu": gpu, "episodes": results,
            "status": ("PASS" if all(row["status"] == "EXACT_REPLAY"
                                      for row in results) else "FAIL")}
