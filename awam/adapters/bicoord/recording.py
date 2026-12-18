"""Opt-in immutable BiCoord Planner-to-WAM records; never imports training code."""
from __future__ import annotations

import importlib.metadata
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from awam.contracts.common import canonical_hash, file_sha256
from awam.simulation.primitive_state import CountingScene, capture_candidate, observable_state


MISSING_FIELDS = ["contact_solver_warm_start_cache", "renderer_internal_rng",
                  "curobo_mplib_internal_solver_state", "arbitrary_task_controller_state"]


def atomic_json(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def atomic_arrays(path: Path, arrays: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(tmp, path)


def record_lineage(dataset: Path, task: str, episode: int, seed: int, expected_split: str) -> dict:
    """Validate actual published source episode and its native reset seed."""
    if expected_split not in {"train", "development"}:
        raise ValueError("Primitive recording permits train/development only")
    lineage = f"bicoord:{task}:clean:{episode}"
    samples = dataset / "samples.jsonl"
    splits = set()
    for line in samples.open():
        if task not in line:
            continue
        row = json.loads(line)
        if row.get("global_lineage_id") == lineage:
            splits.add(row["split"])
    if splits != {expected_split}:
        raise ValueError(f"Source split mismatch for {lineage}: {sorted(splits)}")
    seed_file = dataset.parent / "bicoord_source" / task / "demo_clean/seed.txt"
    seeds = [int(x) for x in seed_file.read_text().split()]
    if seeds[episode] != seed:
        raise ValueError("Scene seed differs from claimed source episode")
    return {"source_episode_id": str(episode), "source_lineage_id": lineage,
            "split": expected_split, "samples_sha256": file_sha256(samples),
            "seed_table_sha256": file_sha256(seed_file)}


def validate_record(record: dict) -> None:
    if record.get("schema_version") != 1 or record.get("origin") != "real_awam_planner":
        raise ValueError("Not a real AWAM Primitive Record")
    if record.get("split") not in {"train", "development"}:
        raise ValueError("Unsupported record split")
    for key in ("record_id", "primitive_instruction", "task_id", "source_episode_id"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"Missing record field {key}")
    if record.get("recovery", {}).get("status") not in {"unverified", "capture_failed"}:
        raise ValueError("Capture cannot certify recovery parity")
    body = {k: v for k, v in record.items() if k != "record_hash"}
    if record.get("record_hash") != canonical_hash(body):
        raise ValueError("Record hash mismatch")


class PrimitiveRecorder:
    def __init__(self, root: Path, *, task: str, scene_seed: int,
                 lineage: dict, identity: dict, strict: bool = False):
        self.root = root.absolute()
        self.root.mkdir(parents=True, exist_ok=False)
        self.task, self.scene_seed = task, scene_seed
        self.lineage, self.identity, self.strict = lineage, identity, strict
        self.count = 0
        self.events = []

    def begin(self, wrapper, *, instruction: str, planner_output: dict) -> Path:
        try:
            return self._begin(wrapper, instruction=instruction, planner_output=planner_output)
        except Exception as exc:
            self.events.append({"record_id": f"capture_error_{self.count}", "capture_seconds": 0.0,
                                "status": "capture_failed", "error": f"{type(exc).__name__}: {exc}"})
            if self.strict:
                raise
            return None

    def _begin(self, wrapper, *, instruction: str, planner_output: dict) -> Path:
        began = perf_counter()
        self.count += 1
        record_id = f"primitive_{self.count:05d}"
        directory = self.root / record_id
        directory.mkdir()
        record = {"schema_version": 1, "origin": "real_awam_planner", "record_id": record_id,
                  "source_episode_id": self.lineage["source_episode_id"],
                  "primitive_step": self.count, "task_id": self.task,
                  "split": self.lineage["split"], "scene_seed": self.scene_seed,
                  "planner_output": planner_output, "primitive_instruction": instruction,
                  "identity": {**self.identity, **self.lineage,
                               "simulator_version": importlib.metadata.version("sapien")},
                  "state_ref": None,
                  "recovery": {"status": "unverified", "required_fields": [
                      "qpos_qvel", "object_poses_velocities", "joint_drives", "task_flags",
                      "rng", *MISSING_FIELDS], "missing_fields": MISSING_FIELDS}}
        failure = None
        try:
            if not isinstance(wrapper.env.scene, CountingScene):
                wrapper.env.scene = CountingScene(wrapper.env.scene)
            state, arrays = capture_candidate(wrapper.env)
            obs = wrapper.get_obs()
            arrays["state_json"] = np.array(json.dumps(state, allow_nan=False))
            arrays["proprio"] = np.asarray(obs["joint_action"]["vector"])
            for camera in ("head_camera", "left_camera", "right_camera"):
                arrays[camera] = np.asarray(obs["observation"][camera]["rgb"], dtype=np.uint8)
            atomic_arrays(directory / "state.npz", arrays)
            record.update(state_ref="state.npz", state_sha256=file_sha256(directory / "state.npz"))
        except Exception as exc:
            failure = exc
            record["recovery"].update(status="capture_failed", error=f"{type(exc).__name__}: {exc}")
        record["capture_seconds"] = perf_counter() - began
        record["record_hash"] = canonical_hash(record)
        validate_record(record)
        atomic_json(directory / "record.json", record)
        self.events.append({"record_id": record_id, "capture_seconds": record["capture_seconds"],
                            "status": record["recovery"]["status"]})
        if failure is not None and self.strict:
            raise failure
        return directory

    def finish(self, directory: Path, wrapper, *, actions, outcome: dict) -> None:
        """Immutable reference after the original chunk; never edits capture."""
        if directory is None:
            return
        began = perf_counter()
        try:
            obs = wrapper.get_obs()
            arrays = {"action": np.asarray(actions, dtype=np.float32),
                      "proprio": np.asarray(obs["joint_action"]["vector"])}
            for camera in ("head_camera", "left_camera", "right_camera"):
                arrays[camera] = np.asarray(obs["observation"][camera]["rgb"], dtype=np.uint8)
            atomic_arrays(directory / "reference.npz", arrays)
            atomic_json(directory / "reference.json", {
                "state": observable_state(wrapper.env), "outcome": outcome,
                "arrays_sha256": file_sha256(directory / "reference.npz"),
                "record_sha256": file_sha256(directory / "record.json"),
                "reference_capture_seconds": perf_counter() - began})
        except Exception as exc:
            try:
                atomic_json(directory / "reference_failure.json", {"error": f"{type(exc).__name__}: {exc}"})
            except OSError:
                pass
            if self.strict:
                raise

    def close(self) -> None:
        atomic_json(self.root / "capture_summary.json", {"records": self.events,
            "planner_calls_added_by_recorder": 0, "fallback": "normal AWAM continues on capture failure",
            "total_capture_seconds": sum(e["capture_seconds"] for e in self.events),
            "record_count": self.count, "parity_certified": False})
