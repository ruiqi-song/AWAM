#!/usr/bin/env python3
"""Replay one native dense trajectory and emit source-aligned physical evidence."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import pickle
import tempfile
import traceback

import h5py
import numpy as np
import cv2

from awam.contracts.common import file_sha256 as sha256_file
from awam.simulation.parity import (
    REPLAY_SCHEMA,
    compare_replay_arrays,
    compare_replay_endpose,
    parity_status,
)
from awam.simulation.physics import (
    build_entity_registry,
    build_physics_catalog,
    capture_actors,
    capture_articulations,
    capture_contacts,
)
from awam.simulation.environments.factory import build_env_factory, source_episode_seeds

CONTACT_KEYS = (
    "contact_points_pose",
    "contact_points_group",
    "contact_points_mask",
    "contact_points_discription",
)
CAMERAS = ("head_camera", "left_camera", "right_camera")


def _allow_dense_replay_missing_targets(env) -> dict:
    """Let stored joint paths bypass unavailable freshly planned target poses.

    Some source-successful episodes cannot reconstruct a grasp target under the
    current simulator build.  In dense replay the target is not consumed: the
    recorded path entry is.  Keep planning strict and patch only this isolated
    replay process after ``need_plan=False`` has been installed.
    """
    if getattr(env, "need_plan", True):
        raise ValueError("missing-target bypass is only legal for dense replay")
    action_module = importlib.import_module("envs.utils.action")
    action_type = action_module.Action
    original = action_type.__init__
    substitutions = {"count": 0}

    def replay_init(
        self, arm_tag, action, target_pose=None, target_gripper_pos=None, **kwargs
    ):
        if action == "move" and target_pose is None:
            target_pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            substitutions["count"] += 1
        original(
            self,
            arm_tag,
            action,
            target_pose=target_pose,
            target_gripper_pos=target_gripper_pos,
            **kwargs,
        )

    action_type.__init__ = replay_init
    return substitutions


def _write_recaptured_hdf5(source: Path, output: Path, frames: list[dict]) -> None:
    """Clone native numeric targets while replacing three-camera observations."""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.partial")
    if temporary.exists():
        temporary.unlink()
    with h5py.File(source, "r") as source_file, h5py.File(temporary, "w") as target:
        for key in source_file:
            source_file.copy(key, target)
        expected = int(source_file["joint_action/vector"].shape[0])
        if len(frames) != expected:
            raise ValueError(
                f"recaptured frame count differs: {len(frames)} != {expected}"
            )
        for camera in CAMERAS:
            group = target[f"observation/{camera}"]
            for field in ("rgb", "intrinsic_cv", "extrinsic_cv", "cam2world_gl"):
                if field in group:
                    del group[field]
            encoded = []
            for frame in frames:
                success, jpeg = cv2.imencode(".jpg", frame[camera]["rgb"])
                if not success:
                    raise RuntimeError(f"JPEG encode failed for {camera}")
                encoded.append(jpeg.tobytes())
            width = max(map(len, encoded))
            group.create_dataset("rgb", data=encoded, dtype=f"S{width}")
            for field in ("intrinsic_cv", "extrinsic_cv", "cam2world_gl"):
                group.create_dataset(
                    field,
                    data=np.stack(
                        [
                            np.asarray(frame[camera][field], dtype=np.float32)
                            for frame in frames
                        ]
                    ),
                )
        target.attrs["camera_contract"] = "robodojo-arx-x5-d435-wrist-320x240-v3"
        target.attrs["source_numeric_targets_unchanged"] = True
    temporary.replace(output)


def _runtime_with_object(
    runtime: Path, object_name: str, object_asset: Path, temporary_root: Path
) -> Path:
    """Build a disposable runtime view with one explicitly bound object asset."""
    overlay = temporary_root / "runtime"
    overlay.mkdir()
    for child in runtime.iterdir():
        if child.name != "assets":
            (overlay / child.name).symlink_to(child, target_is_directory=child.is_dir())
    assets = overlay / "assets"
    assets.mkdir()
    for child in (runtime / "assets").iterdir():
        if child.name != "objects":
            (assets / child.name).symlink_to(child, target_is_directory=child.is_dir())
    objects = assets / "objects"
    objects.mkdir()
    for child in (runtime / "assets/objects").iterdir():
        if child.name != object_name:
            (objects / child.name).symlink_to(child, target_is_directory=child.is_dir())
    (objects / object_name).symlink_to(object_asset.resolve(), target_is_directory=True)
    return overlay


def _contact_repaired_asset(
    base_asset: Path, donor: Path, temporary_root: Path
) -> tuple[Path, dict]:
    """Copy only planner contact metadata while retaining canonical geometry and scale."""
    repaired = temporary_root / "repaired_object"
    repaired.mkdir()
    for child in base_asset.iterdir():
        if not (child.name.startswith("model_data") and child.suffix == ".json"):
            (repaired / child.name).symlink_to(
                child, target_is_directory=child.is_dir()
            )
    donor_file = donor if donor.is_file() else donor / "model_data0.json"
    if not donor_file.is_file():
        raise FileNotFoundError(donor_file)
    donor_data = json.loads(donor_file.read_text())
    changed = set()
    repaired_hashes = {}
    for model_data in sorted(base_asset.glob("model_data*.json")):
        value = json.loads(model_data.read_text())
        before = dict(value)
        for key in CONTACT_KEYS:
            value[key] = donor_data[key]
        changed.update(
            key for key in set(before) | set(value) if before.get(key) != value.get(key)
        )
        destination = repaired / model_data.name
        destination.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        repaired_hashes[model_data.name] = sha256_file(destination)
    if not changed or not changed <= set(CONTACT_KEYS):
        raise ValueError(f"invalid contact-only repair fields: {sorted(changed)}")
    return repaired, {
        "mode": "contact_metadata_only",
        "base_asset": str(base_asset.resolve()),
        "contact_metadata_donor": str(donor.resolve()),
        "contact_metadata_donor_sha256": sha256_file(donor_file),
        "changed_keys": sorted(changed),
        "repaired_model_data_sha256": repaired_hashes,
        "geometry_scale_collision_and_visual_config_unchanged": True,
        "dense_replay_bypasses_contact_pose_planning": True,
    }


def robot_state(robot, *, tcp_pose: bool = True) -> tuple[list[float], list[float]]:
    """Read the same qpos/endpose values as BaseTask.get_obs without RGB rendering."""
    import transforms3d as t3d

    joint = robot.get_left_arm_jointState() + robot.get_right_arm_jointState()
    endpose = []
    if tcp_pose:
        left_pose = (
            robot.get_left_endpose()
            if hasattr(robot, "get_left_endpose")
            else robot.get_left_tcp_pose()
        )
        right_pose = (
            robot.get_right_endpose()
            if hasattr(robot, "get_right_endpose")
            else robot.get_right_tcp_pose()
        )
    else:
        left_pose, right_pose = robot.get_left_ee_pose(), robot.get_right_ee_pose()
    for pose, gripper in (
        (left_pose, robot.get_left_gripper_val()),
        (right_pose, robot.get_right_gripper_val()),
    ):
        roll, pitch, yaw = t3d.euler.quat2euler(pose[-4:])
        endpose.extend(
            [
                float(pose[0]),
                float(pose[1]),
                float(pose[2]),
                float(roll),
                float(pitch),
                float(yaw),
                float(gripper),
            ]
        )
    return (np.asarray(joint, dtype=np.float64).reshape(-1).tolist(), endpose)


def _source_endpose(handle: h5py.File) -> tuple[np.ndarray, bool]:
    node = handle["endpose"]
    if isinstance(node, h5py.Dataset):
        return np.asarray(node, dtype=np.float64), True
    required = ("left_endpose", "left_gripper", "right_endpose", "right_gripper")
    if any(name not in node for name in required):
        raise ValueError(f"unsupported endpose layout: {sorted(node.keys())}")
    lanes = []
    import transforms3d as t3d

    for side in ("left", "right"):
        pose = np.asarray(node[f"{side}_endpose"], dtype=np.float64)
        if pose.ndim != 2 or pose.shape[1] != 7:
            raise ValueError(f"unsupported {side} endpose shape: {pose.shape}")
        euler = np.asarray(
            [t3d.euler.quat2euler(value) for value in pose[:, 3:]], dtype=np.float64
        )
        lanes.append(
            np.concatenate(
                (
                    pose[:, :3],
                    euler,
                    np.asarray(node[f"{side}_gripper"], dtype=np.float64)[:, None],
                ),
                axis=1,
            )
        )
    return np.concatenate(lanes, axis=1), False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument(
        "--task-config", choices=("demo_clean", "demo_randomized"), default="demo_clean"
    )
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--benchmark-origin", choices=("bicoord", "robotwin"), default="bicoord"
    )
    parser.add_argument("--joint-atol", type=float, default=1e-5)
    parser.add_argument("--endpose-atol", type=float, default=1e-4)
    parser.add_argument(
        "--compare-rgb",
        action="store_true",
        help="compare replay render pixels to decoded source JPEGs",
    )
    parser.add_argument(
        "--recaptured-hdf5",
        type=Path,
        help="write source-aligned HDF5 with newly rendered three-camera RGB",
    )
    parser.add_argument(
        "--trajectory-only",
        action="store_true",
        help="accept exact action/frame replay; retain physical checks as diagnostics",
    )
    parser.add_argument(
        "--object-contact-repair", nargs=2, metavar=("OBJECT_NAME", "DONOR_PATH")
    )
    args = parser.parse_args(argv)
    args.output = args.output.resolve()
    args.runtime = args.runtime.resolve()
    args.source = args.source.resolve()
    if args.recaptured_hdf5 is not None:
        args.recaptured_hdf5 = args.recaptured_hdf5.resolve()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"output must be new/empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.source / args.task / args.task_config
    hdf5_path = root / "data" / f"episode{args.episode}.hdf5"
    traj_path = root / "_traj_data" / f"episode{args.episode}.pkl"
    stages_path = root / "stages" / f"episode{args.episode}.json"
    seed_path = root / "seed.txt"
    seeds = source_episode_seeds(args.source, args.task, args.task_config)
    if not 0 <= args.episode < len(seeds):
        raise IndexError(args.episode)
    for path in (hdf5_path, traj_path, seed_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    with h5py.File(hdf5_path, "r") as handle:
        source_joint = np.asarray(handle["joint_action/vector"], dtype=np.float64)
        source_endpose, source_uses_tcp_pose = _source_endpose(handle)
        source_rgb = (
            {
                camera: [
                    cv2.imdecode(
                        np.frombuffer(bytes(value), np.uint8), cv2.IMREAD_COLOR
                    )
                    for value in handle[f"observation/{camera}/rgb"]
                ]
                for camera in ("head_camera", "left_camera", "right_camera")
            }
            if args.compare_rgb
            else {}
        )
    with traj_path.open("rb") as stream:
        trajectory = pickle.load(stream)  # trusted canonical BiCoord source artifact
    required = {"left_joint_path", "right_joint_path"}
    if set(trajectory) != required:
        raise ValueError(f"unexpected trajectory keys: {sorted(trajectory)}")

    evidence = []
    env = None
    runtime_error = None
    terminal = {}
    rgb_errors = {camera: [] for camera in source_rgb}
    recaptured_frames = []
    temporary = tempfile.TemporaryDirectory(prefix="bicoord_replay_runtime_")
    runtime = args.runtime
    override = None
    if args.object_contact_repair:
        object_name, donor = args.object_contact_repair
        base_asset = runtime / "assets/objects" / object_name
        repaired, override = _contact_repaired_asset(
            base_asset, Path(donor), Path(temporary.name)
        )
        override["object_name"] = object_name
        runtime = _runtime_with_object(
            runtime, object_name, repaired, Path(temporary.name)
        )
    try:
        factory = build_env_factory(
            runtime,
            task_config=args.task_config,
            is_test=False,
            eval_mode=False,
            diagnostic_stability_actors=(
                ("075_bread",) if args.trajectory_only and args.task == "cook" else ()
            ),
        )
        env = factory(args.task, seeds[args.episode])
        env.set_path_lst(
            {
                "need_plan": False,
                "left_joint_path": trajectory["left_joint_path"],
                "right_joint_path": trajectory["right_joint_path"],
            }
        )
        missing_target_bypass = _allow_dense_replay_missing_targets(env)
        entity_registry = build_entity_registry(env.scene)
        physics_catalog = build_physics_catalog(env, entity_registry)
        (args.output / "physics_catalog.json").write_text(
            json.dumps(physics_catalog, indent=2, sort_keys=True) + "\n"
        )

        def capture():
            joint, endpose = robot_state(env.robot, tcp_pose=source_uses_tcp_pose)
            observation = (
                env.get_obs()["observation"]
                if source_rgb or args.recaptured_hdf5
                else None
            )
            if args.recaptured_hdf5:
                recaptured_frames.append(
                    {
                        camera: {
                            "rgb": np.asarray(
                                observation[camera]["rgb"], dtype=np.uint8
                            ).copy(),
                            "intrinsic_cv": np.asarray(
                                observation[camera]["intrinsic_cv"]
                            ).copy(),
                            "extrinsic_cv": np.asarray(
                                observation[camera]["extrinsic_cv"]
                            ).copy(),
                            "cam2world_gl": np.asarray(
                                observation[camera]["cam2world_gl"]
                            ).copy(),
                        }
                        for camera in CAMERAS
                    }
                )
            if source_rgb:
                frame = len(evidence)
                for camera, decoded in source_rgb.items():
                    replay_pixels = np.asarray(
                        observation[camera]["rgb"], dtype=np.int16
                    )
                    source_pixels = np.asarray(decoded[frame], dtype=np.int16)
                    if replay_pixels.shape != source_pixels.shape:
                        raise ValueError(
                            f"RGB shape mismatch {camera}: {replay_pixels.shape} != {source_pixels.shape}"
                        )
                    absolute = np.abs(replay_pixels - source_pixels)
                    rgb_errors[camera].append(
                        (float(absolute.mean()), int(absolute.max()))
                    )
            evidence.append(
                {
                    "source_frame": len(evidence),
                    "joint_action": joint,
                    "endpose": endpose,
                    "actors": capture_actors(env.scene, entity_registry),
                    "articulations": capture_articulations(env.scene, entity_registry),
                    "contacts": capture_contacts(env.scene, entity_registry),
                }
            )

        # `take_dense_action` calls this at the same configured save cadence used
        # by canonical collection.  It is replaced to avoid writing a second HDF5.
        env._take_picture = capture
        env.play_once()
        terminal = {
            "task_success": bool(env.check_success()),
            "stage_eval_score": float(getattr(env, "stage_eval_score", 0.0)),
            "plan_success": bool(getattr(env, "plan_success", False)),
        }
    except Exception as error:  # preserve a machine-readable terminal failure
        runtime_error = f"{type(error).__name__}: {error}"
        (args.output / "runtime_traceback.txt").write_text(traceback.format_exc())
    finally:
        if env is not None:
            try:
                env.close_env(clear_cache=True)
            except Exception:
                pass

    replay_joint = np.asarray(
        [row["joint_action"] for row in evidence], dtype=np.float64
    )
    replay_endpose = np.asarray([row["endpose"] for row in evidence], dtype=np.float64)
    joint = compare_replay_arrays(
        source_joint, replay_joint, max_abs_tolerance=args.joint_atol
    )
    endpose = compare_replay_endpose(
        source_endpose, replay_endpose, max_abs_tolerance=args.endpose_atol
    )
    status = parity_status(joint, endpose, runtime_error=runtime_error)
    if (
        args.recaptured_hdf5 is not None
        and runtime_error is None
        and joint["passed"]
        and terminal.get("task_success")
    ):
        status = "ACTION_EXACT_CAMERA_RECAPTURE"
    recaptured_path = None
    if (
        args.trajectory_only
        and args.recaptured_hdf5 is not None
        and runtime_error is None
        and joint["passed"]
        and len(recaptured_frames) == len(source_joint)
    ):
        status = "TRAJECTORY_CAMERA_RECAPTURE"
    if args.recaptured_hdf5 is not None and status in {
        "EXACT_REPLAY",
        "ACTION_EXACT_CAMERA_RECAPTURE",
        "TRAJECTORY_CAMERA_RECAPTURE",
    }:
        recaptured_path = args.recaptured_hdf5.resolve()
        _write_recaptured_hdf5(hdf5_path, recaptured_path, recaptured_frames)
    rgb_parity = {
        camera: {
            "frames": len(values),
            "mean_abs": (
                float(np.mean([value[0] for value in values])) if values else None
            ),
            "max_abs": max((value[1] for value in values), default=None),
            "shape_match": len(values) == int(source_joint.shape[0]),
        }
        for camera, values in rgb_errors.items()
    }
    manifest = {
        "schema": (
            REPLAY_SCHEMA
            if args.benchmark_origin == "bicoord"
            else "robotwin-source-native-replay-v1"
        ),
        "status": status,
        "task": args.task,
        "episode": args.episode,
        "source_seed": seeds[args.episode],
        "task_config": args.task_config,
        "source_variant": args.task_config.removeprefix("demo_"),
        "task_config_sha256": sha256_file(
            next(
                p
                for p in (
                    args.runtime / "task_config" / f"{args.task_config}.yml",
                    args.runtime / "env_cfg/task_config" / f"{args.task_config}.yml",
                )
                if p.is_file()
            )
        ),
        "provider": f"{args.benchmark_origin}_native_seed_dense_traj_replay_v1",
        "source": str(args.source),
        "runtime": str(args.runtime),
        "object_asset_override": override,
        "inputs": {
            str(path.resolve()): sha256_file(path)
            for path in (hdf5_path, traj_path, seed_path, stages_path)
            if path.is_file()
        },
        "source_frames": int(source_joint.shape[0]),
        "replay_frames": len(evidence),
        "recaptured_hdf5": str(recaptured_path) if recaptured_path else None,
        "recaptured_hdf5_sha256": (
            sha256_file(recaptured_path) if recaptured_path else None
        ),
        "camera_contract": (
            "robodojo-arx-x5-d435-wrist-320x240-v3" if recaptured_path else None
        ),
        "joint_parity": joint,
        "endpose_parity": endpose,
        "rgb_parity": rgb_parity,
        "terminal": terminal,
        "runtime_error": runtime_error,
        "initial_stability_diagnostic": getattr(
            env, "initial_stability_diagnostic", None
        ),
        "collection_acceptance": (
            "trajectory_only" if args.trajectory_only else "physical_replay"
        ),
        "annotation_authorized": status
        in {"EXACT_REPLAY", "ACTION_EXACT_CAMERA_RECAPTURE"},
        "claim_boundary": (
            "source replay parity only; no Primitive boundary labels emitted; "
            "contact-only repair changes planner metadata while dense source "
            "actions and object geometry remain canonical"
            if override
            else "source replay parity only; no Primitive boundary labels emitted"
        ),
        "physics_catalog": str((args.output / "physics_catalog.json").resolve()),
        "physics_schema": "primitive-replay-frame-physics-v2",
        "dense_replay_missing_target_substitutions": (
            missing_target_bypass.get("count", 0)
            if "missing_target_bypass" in locals()
            else 0
        ),
    }
    with (args.output / "evidence.jsonl").open("w", encoding="utf-8") as stream:
        for row in evidence:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "status": status,
                "task": args.task,
                "episode": args.episode,
                "runtime_error": runtime_error,
                "source_frames": int(source_joint.shape[0]),
                "replay_frames": len(evidence),
                "output": str(args.output.resolve()),
            },
            sort_keys=True,
        )
    )
    return (
        0
        if status
        in {
            "EXACT_REPLAY",
            "ACTION_EXACT_CAMERA_RECAPTURE",
            "TRAJECTORY_CAMERA_RECAPTURE",
        }
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
