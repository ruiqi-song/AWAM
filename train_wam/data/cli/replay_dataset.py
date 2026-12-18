"""Discover and replay native source trajectories or recapture cameras."""
from __future__ import annotations

import argparse
import json
import hashlib
import os
import shutil
import threading
import cv2
import h5py
import numpy as np
from pathlib import Path
from train_wam.data.artifacts import write_json
from train_wam.data.replay.collect import collect
from train_wam.data.replay.evidence import exact
from train_wam.data.replay.sources import inventory, episode_path, source_key
from concurrent.futures import ThreadPoolExecutor
from awam.simulation.replay.bicoord import run_episode
from awam.cli import dispatch
from awam.contracts.common import copy_verified_file
from awam.contracts.common import file_sha256


# source
def _source_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    discover = commands.add_parser('discover', help='write a selected native-source inventory')
    discover.add_argument('--robotwin-source', type=Path, default=Path('data/datasets/robotwin_source'))
    discover.add_argument('--bicoord-source', type=Path, default=Path('data/datasets/bicoord_source'))
    discover.add_argument('--source', choices=['robotwin', 'bicoord'])
    discover.add_argument('--tasks', nargs='+')
    discover.add_argument('--episodes', nargs='+', type=int)
    discover.add_argument('--variant', choices=['clean', 'randomized'])
    discover.add_argument('--output', required=True, type=Path)
    for name in ('collect', 'audit'):
        command = commands.add_parser(name)
        command.add_argument('--selection', required=True, type=Path)
        command.add_argument('--robotwin-output', type=Path, default=Path('data/datasets/robotwin_replay'))
        command.add_argument('--bicoord-output', type=Path, default=Path('data/datasets/bicoord_replay'))
        if name == 'collect':
            command.add_argument('--robotwin-runtime', type=Path, default=Path('third_party/RoboTwin'))
            command.add_argument('--bicoord-runtime', type=Path)
            command.add_argument('--run-root', required=True, type=Path)
            command.add_argument('--staging-root', required=True, type=Path)
            command.add_argument('--gpus', nargs='+', type=int, default=[0])
        else:
            command.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == 'discover':
        if args.output.exists():
            parser.error('selection already exists; use a new output')
        rows = [r for r in inventory(
                    None if args.source == 'bicoord' else args.robotwin_source,
                    None if args.source == 'robotwin' else args.bicoord_source)
                if (not args.source or r['benchmark_origin'] == args.source)
                and (not args.tasks or r['task'] in args.tasks)
                and (args.episodes is None or r['episode'] in args.episodes)
                and (not args.variant or r['source_variant'] == args.variant)]
        if not rows or (args.tasks and set(args.tasks) - {r['task'] for r in rows}):
            parser.error('empty selection or requested task missing from source selection')
        write_json(args.output, {'episodes': rows})
        print(f'{len(rows)} source episodes: {args.output}')
        return 0
    rows = json.loads(args.selection.read_text())['episodes']
    if not rows:
        parser.error('selection must not be empty')
    outputs = {'robotwin': args.robotwin_output, 'bicoord': args.bicoord_output}
    if args.command == 'audit':
        results = [{**r, 'exact': exact(episode_path(outputs[r['benchmark_origin']], r),
                                      r['benchmark_origin'], r['episode'], r['source_variant'])}
                   for r in rows]
        passed = bool(results) and all(r['exact'] for r in results)
        write_json(args.output, {'status': 'PASS' if passed else 'GAPS', 'results': results})
        return 0 if passed else 2
    if any(r['benchmark_origin'] == 'bicoord' for r in rows) and args.bicoord_runtime is None:
        parser.error('--bicoord-runtime is required for selected BiCoord episodes')
    result = collect(rows, outputs=outputs,
                     runtimes={'robotwin': args.robotwin_runtime, 'bicoord': args.bicoord_runtime},
                     run_root=args.run_root, staging_root=args.staging_root, gpus=tuple(args.gpus))
    print(result['status'])
    return 0 if result['status'] == 'COMPLETE' else 2


# recapture
SCHEMA = "bicoord-new-camera-recaptured-dataset/v3"
CAMERA_CONTRACT = {
    "id": "robodojo-arx-x5-d435-wrist-320x240-v3",
    "mount_position_link6_m": [0.04, 0.0, 0.08],
    "mount_rpy_link6_rad": [0.0, 0.45, 0.0],
    "runtime_optical_offset": [0.0, 0.0, 0.0],
    "resolution": [320, 240],
    "vfov_deg": 62.30350276015159,
    "near_far_m": [0.0001, 10.0],
}


def _selection_keys(path: Path | None) -> set[tuple[str, int]] | None:
    """Load an explicit repair subset without changing the full source contract."""
    if path is None:
        return None
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload if isinstance(payload, list) else payload.get("episodes")
    if not isinstance(rows, list) or not rows:
        raise ValueError("selection file must be a non-empty list or contain an episodes list")
    keys: set[tuple[str, int]] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not str(row.get("task", "")).strip():
            raise ValueError(f"invalid selection row {index}: task is required")
        try:
            key = (str(row["task"]), int(row["episode"]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid selection row {index}: episode must be an integer") from error
        if key in keys:
            raise ValueError(f"duplicate selection row: {key[0]}/{key[1]}")
        keys.add(key)
    return keys


def _row_key(row: dict) -> tuple[str, int]:
    return str(row["task"]), int(row["episode"])


def _dataset_output(task: str, episode: int) -> str:
    """Return the stable project-facing path even when data/ is a mount."""
    return f"data/datasets/bicoord_new/{task}/demo_clean/data/episode{episode}.hdf5"


def _validate_hdf5(candidate: Path, source: Path) -> dict:
    with h5py.File(source, "r") as old, h5py.File(candidate, "r") as new:
        count = int(old["joint_action/vector"].shape[0])
        if int(new["joint_action/vector"].shape[0]) != count:
            raise ValueError("recaptured HDF5 frame count drift")
        if not np.array_equal(old["joint_action/vector"][:], new["joint_action/vector"][:]):
            raise ValueError("recaptured HDF5 changed expert joint targets")
        if not np.array_equal(old["endpose"][:], new["endpose"][:]):
            raise ValueError("recaptured HDF5 changed expert endpose targets")
        cameras = {}
        for camera in ("head_camera", "left_camera", "right_camera"):
            group = new[f"observation/{camera}"]
            required = {"rgb", "intrinsic_cv", "extrinsic_cv", "cam2world_gl"}
            if not required <= set(group):
                raise ValueError(f"recaptured camera fields incomplete: {camera}")
            if group["rgb"].shape != (count,):
                raise ValueError(f"recaptured RGB count drift: {camera}")
            encoded = bytes(group["rgb"][0])
            image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
            expected_shape = (240, 320, 3)
            if image is None or image.shape != expected_shape:
                raise ValueError(f"recaptured RGB shape drift: {camera}")
            old_image = cv2.imdecode(np.frombuffer(bytes(
                old[f"observation/{camera}/rgb"][0]), np.uint8), cv2.IMREAD_COLOR)
            same_shape = image.shape == old_image.shape
            cameras[camera] = {
                "shape": list(image.shape),
                "source_shape": list(old_image.shape),
                "shape_changed": not same_shape,
                "first_frame_mean_abs_delta_from_source": (float(
                    np.abs(image.astype(np.int16) - old_image.astype(np.int16)).mean())
                    if same_shape else None),
            }
        for camera in ("left_camera", "right_camera"):
            value = cameras[camera]
            if (not value["shape_changed"]
                    and value["first_frame_mean_abs_delta_from_source"] <= 0.01):
                raise ValueError(f"{camera} recapture unexpectedly matches old pixels")
    return {"frames": count, "cameras": cameras}


def _runtime_overlay(runtime: Path, assets: Path, source_objects: Path,
                     destination: Path) -> Path:
    """Expose the fixed runtime code with the project-owned canonical assets."""
    if destination.exists():
        return destination
    temporary = destination.with_name(f".{destination.name}.partial")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    for child in runtime.iterdir():
        if child.name != "assets":
            (temporary / child.name).symlink_to(child.resolve(),
                                                 target_is_directory=child.is_dir())
    overlay_assets = temporary / "assets"
    overlay_assets.mkdir()
    for child in assets.iterdir():
        if child.name != "objects":
            (overlay_assets / child.name).symlink_to(
                child.resolve(), target_is_directory=child.is_dir())
    overlay_objects = overlay_assets / "objects"
    overlay_objects.mkdir()
    overrides = {child.name for child in source_objects.iterdir()}
    for child in (assets / "objects").iterdir():
        if child.name not in overrides:
            (overlay_objects / child.name).symlink_to(
                child.resolve(), target_is_directory=child.is_dir())
    for child in source_objects.iterdir():
        (overlay_objects / child.name).symlink_to(
            child.resolve(), target_is_directory=child.is_dir())
    temporary.replace(destination)
    return destination


def _recapture_cli(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/datasets/bicoord_source"))
    parser.add_argument("--runtime", type=Path, default=Path("third_party/BiCoord-Bench"))
    parser.add_argument("--output", type=Path, default=Path("data/datasets/bicoord_new"))
    parser.add_argument("--run-root", type=Path, default=Path(
        "outputs/awam/primitivewam/runs/bicoord_new_camera_replay"))
    parser.add_argument("--gpus", nargs="+", type=int, default=list(range(8)))
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--priority-task", action="append", default=[])
    parser.add_argument("--priority-runtime-failures", action="store_true")
    parser.add_argument(
        "--selection-file", type=Path,
        help=("repair only the listed task/episode rows while retaining the full "
              "1800-episode source selection identity"),
    )
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--trajectory-only", action="store_true")
    args = parser.parse_args(argv)
    source, runtime = args.source.resolve(), args.runtime.resolve()
    output, run_root = args.output.resolve(), args.run_root.resolve()
    if len(args.gpus) != len(set(args.gpus)) or any(gpu < 0 for gpu in args.gpus):
        raise ValueError("GPU worker list must contain unique non-negative IDs")
    if args.workers_per_gpu < 1:
        raise ValueError("workers-per-gpu must be positive")
    rows = [row for row in inventory(bicoord=source) if row["source_complete"]]
    if args.max_episodes is not None:
        if args.selection_file is not None:
            raise ValueError("--max-episodes cannot be combined with --selection-file")
        rows = rows[:args.max_episodes]
    if not rows:
        raise ValueError("BiCoord source selection is empty")
    tasks = sorted({row["task"] for row in rows})
    selection = [{key: value for key, value in row.items() if key != "source"} for row in rows]
    selection_sha = hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()
    repair_keys = _selection_keys(args.selection_file)
    available = {_row_key(row) for row in rows}
    if repair_keys is not None:
        unknown = sorted(repair_keys - available)
        if unknown:
            raise ValueError(f"repair selection is outside the native source inventory: {unknown[:10]}")
        repair_rows = [row for row in rows if _row_key(row) in repair_keys]
        repair_selection = [{"task": row["task"], "episode": int(row["episode"])}
                            for row in repair_rows]
        repair_sha = hashlib.sha256(json.dumps(
            repair_selection, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    else:
        repair_rows = rows
        repair_selection = None
        repair_sha = None
    config = {"schema": SCHEMA, "camera_contract": CAMERA_CONTRACT,
              "source": "data/datasets/bicoord_source",
              "common_assets": "data/datasets/assets",
              "bicoord_object_overrides": "data/datasets/bicoord_source/objects",
              "bicoord_object_override_names": sorted(
                  child.name for child in (source / "objects").iterdir()),
              "runtime": "third_party/BiCoord-Bench", "selection_sha256": selection_sha,
              "required_episodes": len(rows), "tasks": tasks}
    run_config = {**config,
                  "collection_acceptance": "trajectory_only" if args.trajectory_only else "physical_replay",
                  "repair_selection_sha256": repair_sha,
                  "repair_required_episodes": len(repair_rows),
                  "repair_selection": repair_selection}

    output.mkdir(parents=True, exist_ok=True)
    run_root.mkdir(parents=True, exist_ok=True)
    runtime = _runtime_overlay(runtime, Path("data/datasets/assets"), source / "objects",
                               run_root / "runtime_overlay")
    frozen = run_root / "selection.json"
    if frozen.exists() and json.loads(frozen.read_text()) != run_config:
        raise ValueError("frozen collection config changed; use a new run root")
    write_json(frozen, run_config)
    manifest_path = output / "dataset_manifest.json"
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text())
        if prior.get("selection_sha256") != selection_sha:
            raise ValueError("existing bicoord_new selection differs")

    results = {}
    guard = threading.Lock()
    jobs = []
    job_runtime_failure = {}
    for row in repair_rows:
        destination = output / row["task"] / "demo_clean/data" / f"episode{row['episode']}.hdf5"
        record_path = run_root / "records" / row["task"] / f"episode{row['episode']}.json"
        if destination.is_file():
            record = (json.loads(record_path.read_text())
                      if record_path.is_file() else {})
            if (record.get("status") == "PASS" and
                    record.get("output_bytes") == destination.stat().st_size):
                results[source_key(row)] = record
                continue
            # Publication happens only after replay and HDF5 validation. Recover
            # outputs written by older builders that failed while formatting the
            # project-relative record path for an externally mounted data root.
            source_hdf5 = (source / row["task"] / "demo_clean/data" /
                           f"episode{row['episode']}.hdf5")
            audit = _validate_hdf5(destination, source_hdf5)
            recovered = {
                "task": row["task"], "episode": row["episode"],
                "gpu": record.get("gpu"), "status": "PASS",
                "frames": audit["frames"], "cameras": audit["cameras"],
                "output": _dataset_output(row["task"], row["episode"]),
                "output_bytes": destination.stat().st_size,
                "output_sha256": file_sha256(destination),
                "joint_parity": record.get("joint_parity"),
                "endpose_parity": record.get("endpose_parity"),
                "recovered_after_publish_record_error": True,
            }
            record_path.parent.mkdir(parents=True, exist_ok=True)
            write_json(record_path, recovered)
            results[source_key(row)] = recovered
            continue
        jobs.append(row)
        prior_record = (json.loads(record_path.read_text())
                        if record_path.is_file() else {})
        job_runtime_failure[source_key(row)] = (
            '"status": "RUNTIME_FAILURE"' in prior_record.get("error", ""))

    priority = {task: index for index, task in enumerate(args.priority_task)}
    jobs.sort(key=lambda row: ((not job_runtime_failure[source_key(row)])
                               if args.priority_runtime_failures else False,
                               priority.get(row["task"], len(priority)),
                               row["task"], row["episode"]))

    def published_count() -> int:
        return sum((output / row["task"] / "demo_clean/data" /
                    f"episode{row['episode']}.hdf5").is_file() for row in rows)

    def save(status: str) -> dict:
        repair_passed = sum(value.get("status") == "PASS" for value in results.values())
        repair_failed = len(results) - repair_passed
        completed = published_count()
        pending = max(len(rows) - completed - repair_failed, 0)
        payload = {
            **config,
            "status": status,
            "completed_episodes": completed,
            "failed_episodes": repair_failed,
            "pending_episodes": pending,
            "training_authorized": status == "PASS" and completed == len(rows),
            "last_repair": {
                "selection_sha256": repair_sha,
                "required_episodes": len(repair_rows),
                "completed_episodes": repair_passed,
                "failed_episodes": repair_failed,
                "pending_episodes": len(repair_rows) - len(results),
                "run_root": str(args.run_root),
            },
        }
        write_json(manifest_path, payload)
        return payload

    save("BUILDING")

    def worker(worker_id: int, gpu: int) -> None:
        os.environ.setdefault("EVOENV_ROBOTWIN_ASSETS", str(Path("data/datasets/assets").resolve()))
        while True:
            with guard:
                if not jobs:
                    return
                row = jobs.pop(0)
            task, episode = row["task"], row["episode"]
            worker_root = run_root / "staging" / f"gpu{gpu}_worker{worker_id}"
            evidence_root = worker_root / "evidence"
            staged_hdf5 = worker_root / "data" / task / f"episode{episode}.hdf5"
            staged_episode = evidence_root / task / f"episode{episode}"
            result = {"task": task, "episode": episode, "gpu": gpu, "status": "FAIL"}
            try:
                staged_manifest = staged_episode / "manifest.json"
                if staged_hdf5.is_file() and staged_manifest.is_file():
                    manifest = json.loads(staged_manifest.read_text())
                    execution = {"status": manifest.get("status"),
                                 "joint_parity": manifest.get("joint_parity"),
                                 "endpose_parity": manifest.get("endpose_parity")}
                else:
                    if staged_episode.exists():
                        shutil.rmtree(staged_episode)
                    if staged_hdf5.exists():
                        staged_hdf5.unlink()
                    execution = run_episode(
                        task=task, episode=episode, source=source,
                        runtime=runtime, output=evidence_root, gpu=gpu,
                        compare_rgb=False, recaptured_hdf5=staged_hdf5,
                        retain_failed_output=True,
                        trajectory_only=args.trajectory_only,
                    )
                accepted = {"ACTION_EXACT_CAMERA_RECAPTURE"}
                if args.trajectory_only:
                    accepted.add("TRAJECTORY_CAMERA_RECAPTURE")
                if (execution["status"] not in accepted
                        or not staged_hdf5.is_file()):
                    raise RuntimeError(json.dumps(execution, sort_keys=True))
                source_hdf5 = source / task / "demo_clean/data" / f"episode{episode}.hdf5"
                audit = _validate_hdf5(staged_hdf5, source_hdf5)
                destination = output / task / "demo_clean/data" / f"episode{episode}.hdf5"
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    raise FileExistsError(destination)
                staged_hdf5.replace(destination)
                stages_source = source / task / "demo_clean/stages" / f"episode{episode}.json"
                if stages_source.is_file():
                    stages_target = output / task / "demo_clean/stages" / stages_source.name
                    stages_target.parent.mkdir(parents=True, exist_ok=True)
                    if not stages_target.exists():
                        copy_verified_file(stages_source, stages_target)
                seed_target = output / task / "demo_clean/seed.txt"
                with guard:
                    if not seed_target.exists():
                        seed_target.parent.mkdir(parents=True, exist_ok=True)
                        copy_verified_file(source / task / "demo_clean/seed.txt", seed_target)
                result.update(status="PASS", frames=audit["frames"], cameras=audit["cameras"],
                              output=_dataset_output(task, episode),
                              output_bytes=destination.stat().st_size,
                              output_sha256=file_sha256(destination),
                              joint_parity=execution.get("joint_parity"),
                              collection_acceptance=run_config["collection_acceptance"],
                              terminal=execution.get("terminal"),
                              endpose_parity=execution.get("endpose_parity"))
            except Exception as error:
                result["error"] = f"{type(error).__name__}: {error}"
            record = run_root / "records" / task / f"episode{episode}.json"
            record.parent.mkdir(parents=True, exist_ok=True)
            write_json(record, result)
            with guard:
                results[source_key(row)] = result
                save("BUILDING")

    worker_gpus = [gpu for gpu in args.gpus for _ in range(args.workers_per_gpu)]
    with ThreadPoolExecutor(max_workers=len(worker_gpus)) as pool:
        list(pool.map(lambda item: worker(*item), enumerate(worker_gpus)))
    repair_passed = sum(value.get("status") == "PASS" for value in results.values())
    repair_status = "PASS" if repair_passed == len(repair_rows) else "GAPS"
    completed = published_count()
    final = "PASS" if completed == len(rows) else "GAPS"
    manifest = save(final)
    write_json(run_root / "status.json", {
        **run_config,
        "status": final,
        "repair_status": repair_status,
        "completed_episodes": completed,
        "required_episodes": len(rows),
        "repair_completed_episodes": repair_passed,
        "failures": [value for value in results.values()
                     if value.get("status") != "PASS"],
        "dataset_manifest": manifest,
    })
    return 0 if repair_status == "PASS" else 2


def main(argv=None):
    return dispatch(__doc__, {
        'source': _source_cli,
        'recapture': _recapture_cli,
    }, argv)


if __name__ == '__main__':
    raise SystemExit(main())
