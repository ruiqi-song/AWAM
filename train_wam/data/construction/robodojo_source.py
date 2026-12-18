"""Native RoboDojo source identity, transition audit and train-only statistics."""
from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Any
from train_wam.data.artifacts import sha256, relative

import cv2
import h5py
import numpy as np

CHANNELS = ("left_arm_joint_states", "left_ee_joint_states",
            "right_arm_joint_states", "right_ee_joint_states")
ACTION_DATASETS = [f"/action/{name}" for name in CHANNELS]
STATE_DATASETS = [f"/state/{name}" for name in CHANNELS]
CAMERAS = {"external_rgb": "/vision/cam_head/colors",
           "left_wrist_rgb": "/vision/cam_left_wrist/colors",
           "right_wrist_rgb": "/vision/cam_right_wrist/colors"}


def episode_identity(path: Path) -> tuple[str, int]:
    if path.parent.name != "data" or path.parent.parent.name != "arx_x5":
        raise ValueError(f"unsupported RoboDojo source layout: {path}")
    return path.parent.parent.parent.name, int(path.stem.removeprefix("episode_"))

def released_hash_split(task: str, episode: int) -> str:
    bucket = int(hashlib.sha256(f"robodojo:{task}:{episode}".encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 80 else "development" if bucket < 90 else "confirmation"

def load_vectors(handle: h5py.File, datasets: list[str]) -> np.ndarray:
    arrays = [np.asarray(handle[key], dtype=np.float64) for key in datasets]
    for key, array, width in zip(datasets, arrays, (6, 1, 6, 1)):
        if array.ndim != 2 or array.shape[1] != width:
            raise ValueError(f"{key}: expected (N,{width}), got {array.shape}")
    value = np.concatenate(arrays, axis=1)
    if not np.isfinite(value).all():
        raise ValueError("non-finite state/action values")
    return value

def _moments(values: np.ndarray) -> dict:
    mean = values.mean(axis=0)
    return {"count": len(values), "mean": mean.tolist(), "m2": ((values - mean) ** 2).sum(axis=0).tolist(),
            "minimum": values.min(axis=0).tolist(), "maximum": values.max(axis=0).tolist()}

def _signature(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns,
            "inode": stat.st_ino, "device": stat.st_dev}

def audit_episode(job: tuple) -> dict:
    path_text, project_text, color_order, cached_hash, tolerance = job
    path, project_root = Path(path_text), Path(project_text)
    task, episode = episode_identity(path)
    source = relative(path, project_root)
    row: dict[str, Any] = {"episode_id": f"robodojo/{task}/arx_x5/{episode}", "task": task,
        "episode": episode, "source": source, "status": "FAIL", "errors": []}
    try:
        before = _signature(path)
        digest = cached_hash["sha256"] if cached_hash and cached_hash.get("signature") == before else sha256(path)
        row["source_sha256"] = digest
        with h5py.File(path, "r") as handle:
            state, action = load_vectors(handle, STATE_DATASETS), load_vectors(handle, ACTION_DATASETS)
            n = len(state)
            if n < 2 or action.shape != state.shape:
                raise ValueError(f"state/action length mismatch or no transition: {state.shape}/{action.shape}")
            frequency = float(handle["additional_info/frequency"][()])
            if frequency != 25:
                raise ValueError(f"expected native 25 Hz, got {frequency}")
            instruction = handle["instruction"][()]
            instruction = instruction.decode("utf-8") if isinstance(instruction, bytes) else str(instruction)
            if not instruction.strip():
                raise ValueError("empty task instruction")
            alignment = float(np.abs(action[:-1] - state[1:]).max())
            terminal = float(np.abs(action[-1] - state[-1]).max())
            if alignment > tolerance:
                raise ValueError(f"action[t] != state[t+1], max absolute error={alignment}")
            if terminal > tolerance:
                raise ValueError(f"terminal action is not repeated terminal state, max absolute error={terminal}")
            if np.any(state[:, [6, 13]] < -tolerance) or np.any(state[:, [6, 13]] > 1 + tolerance):
                raise ValueError("gripper values outside [0,1]")
            camera_refs = {}
            for name, key in CAMERAS.items():
                camera = handle[key]
                if len(camera) != n:
                    raise ValueError(f"{key}: camera/state length mismatch {len(camera)}/{n}")
                first = np.asarray(camera[0])
                encoded = first.ndim < 3
                shapes = []
                for index in sorted({0, (n - 1) // 2, n - 1}):
                    value = camera[index]
                    if encoded:
                        payload = value.tobytes() if isinstance(value, np.ndarray) else bytes(value)
                        decoded = cv2.imdecode(np.frombuffer(payload.rstrip(b"\0"), np.uint8), cv2.IMREAD_COLOR)
                        if decoded is None:
                            raise ValueError(f"cannot decode {key}[{index}]")
                    else:
                        decoded = np.asarray(value)
                    if decoded.ndim != 3 or decoded.shape[2] != 3 or decoded.dtype != np.uint8:
                        raise ValueError(f"invalid image shape/dtype {key}[{index}]")
                    shapes.append(list(decoded.shape))
                if len({tuple(shape) for shape in shapes}) != 1:
                    raise ValueError(f"camera dimensions vary: {key}")
                camera_refs[name] = {"source": source, "dataset": key, "length": n,
                    "encoding": "jpeg_bytes" if encoded else "raw_rgb",
                    "decoded_color_order": color_order if encoded else "rgb", "shape": shapes[0]}
            version = handle["data_format_version"][()] if "data_format_version" in handle else "unknown"
            if isinstance(version, bytes):
                version = version.decode()
            row.update({"status": "PASS", "num_frames": n, "fps": frequency, "instruction": instruction,
                "valid_action_count": n - 1, "camera_refs": camera_refs,
                "action_datasets": ACTION_DATASETS, "state_datasets": STATE_DATASETS,
                "data_format_version": str(version), "alignment_max_abs_error": alignment,
                "terminal_max_abs_error": terminal, "decoded_frames_per_camera": sorted({0, (n - 1) // 2, n - 1}),
                "moments": {"state": _moments(state[:-1]), "action": _moments(action[:-1])}})
        after = _signature(path)
        if before != after:
            raise ValueError("source changed while auditing/hash computing")
        row["hash_cache"] = {"signature": after, "sha256": digest}
    except Exception as error:
        row["status"] = "FAIL"
        row["errors"].append(f"{type(error).__name__}: {error}")
    return row

def combine_moments(audits: list[dict], key: str, std_floor: float) -> dict:
    count, mean, m2 = 0, np.zeros(14), np.zeros(14)
    minimum, maximum = np.full(14, np.inf), np.full(14, -np.inf)
    for row in audits:
        if row["status"] != "PASS" or row["split"] != "train":
            continue
        moment = row["moments"][key]
        other_count, other_mean = moment["count"], np.asarray(moment["mean"])
        total = count + other_count
        delta = other_mean - mean
        m2 += np.asarray(moment["m2"]) + delta ** 2 * count * other_count / total
        mean += delta * other_count / total
        count = total
        minimum = np.minimum(minimum, moment["minimum"])
        maximum = np.maximum(maximum, moment["maximum"])
    if count == 0:
        raise ValueError("no valid training rows for normalization")
    raw_std = np.sqrt(np.maximum(m2 / count, 0))
    return {"count": count, "global_mean": mean.tolist(), "global_std": np.maximum(raw_std, std_floor).tolist(),
            "global_min": minimum.tolist(), "global_max": maximum.tolist(), "raw_std": raw_std.tolist(),
            "floored_dimensions": np.flatnonzero(raw_std < std_floor).tolist()}
