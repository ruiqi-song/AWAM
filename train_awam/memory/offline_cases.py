"""Freeze development observations and private references for Memory diagnosis."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import h5py
import numpy as np

from awam.contracts.common import canonical_hash, file_sha256, project_path
from awam.contracts.robodojo import composition, canonical_task_instruction
from awam.planner.primitives import source_primitive_action
from awam.simulation.environments.robodojo import planner_snapshot
from awam.execution.tcp_trace import tcp_sample
from train_wam.data.native_observation import decode_native_rgb

SCHEMA = "awam-memory-offline-cases/v2"
ROOT = Path(__file__).resolve().parents[2]
CAMERAS = (
    ("external_rgb", "cam_head", "head", "_image_bytes"),
    ("left_wrist_rgb", "cam_left_wrist", "left_wrist", "_image_cam_bytes"),
    ("right_wrist_rgb", "cam_right_wrist", "right_wrist", "_image_wrist_bytes"),
)


def _annotation_lanes(row):
    action = source_primitive_action(**row["normalized_lanes"])
    if action:
        return action
    return {
        side: {"primitive": lane["primitive"]}
        for side, lane in row["normalized_lanes"].items()
    }


def _action(row: dict) -> dict | None:
    if row["status"] != "INCLUDED":
        return None
    return {
        "action": "execute_primitive",
        **source_primitive_action(
            row["normalized_lanes"].get("left"), row["normalized_lanes"].get("right")
        ),
    }


def freeze(dataset: Path, output: Path, selection: Path | None = None) -> dict:
    dataset, output = dataset.resolve(), output.resolve()
    real_outputs = ROOT / "outputs"
    if (
        real_outputs.is_symlink()
        or not output.is_relative_to(real_outputs)
        or output == real_outputs
    ):
        raise ValueError("frozen cases must be under the real project outputs/")
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((dataset / "dataset_manifest.json").read_text())
    if (
        manifest.get("schema") != "robodojo-primitive-release/v1"
        or manifest.get("status") != "PASS"
    ):
        raise ValueError("offline cases require a passed RoboDojo Primitive release")
    for name in ("episodes.jsonl", "compositions.jsonl", "source_audit.jsonl"):
        if file_sha256(dataset / name) != manifest["artifacts_sha256"][name]:
            raise ValueError(f"released source drift: {name}")
    episodes = [
        json.loads(line)
        for line in (dataset / "episodes.jsonl").read_text().splitlines()
    ]
    rows = [
        json.loads(line)
        for line in (dataset / "compositions.jsonl").read_text().splitlines()
    ]
    selected = sorted(
        (ep for ep in episodes if ep["split"] == "development"),
        key=lambda ep: (ep["task"], ep["episode"]),
    )
    panel = json.loads(selection.read_text()) if selection is not None else None
    if panel is not None:
        keys = {
            (row["task"], row["episode"])
            for row in panel["capabilities"]
            if row.get("status") == "READY"
        }
        selected = [ep for ep in selected if (ep["task"], ep["episode"]) in keys]
        if len(selected) != len(keys):
            raise ValueError("selection requires existing development episodes")
    if not selected:
        raise ValueError("no development episodes")
    selected_ids = {(ep["task"], ep["episode"]) for ep in selected}
    grouped = {key: [] for key in selected_ids}
    for row in rows:
        key = row["task"], row["episode"]
        if key not in selected_ids:
            continue
        if row["split"] != "development":
            raise ValueError("composition/episode split mismatch")
        text, lanes, mode = composition(**row["normalized_lanes"])
        if (text, lanes, mode) != (
            row["instruction"],
            row["normalized_lanes"],
            row["mode"],
        ):
            raise ValueError("source instruction drift")
        relative = f"annotations/robodojo__{row['task']}__arx_x5__{row['episode']}.annotation.json"
        # Released annotation filenames are bound independently of source-label mounts.
        matches = [
            name
            for name, digest in manifest["artifacts_sha256"].items()
            if name.startswith("annotations/") and digest == row["annotation_sha256"]
        ]
        if (
            len(matches) != 1
            or file_sha256(dataset / matches[0]) != row["annotation_sha256"]
        ):
            raise ValueError(f"annotation hash mismatch: {relative}")
        grouped[key].append(row)
    output.mkdir(parents=True)
    assets, cases, source_records, observations = {}, [], [], []
    for ep in selected:
        source = Path(ep["source"])
        if file_sha256(source) != ep["source_sha256"]:
            raise ValueError(f"source HDF5 drift: {ep['episode_id']}")
        segments = sorted(
            grouped[(ep["task"], ep["episode"])], key=lambda row: row["card"]
        )
        frames = {0, *(frame for row in segments for frame in row["interval"])}
        for row in segments:
            if any(
                lane["primitive"] == "Observe"
                for lane in row["normalized_lanes"].values()
            ):
                frames.update(range(row["interval"][0], row["interval"][1] + 1, 28))
        local_frames = {}
        with h5py.File(source, "r") as handle:
            instruction = handle["instruction"][()]
            instruction = (
                instruction.decode()
                if isinstance(instruction, bytes)
                else str(instruction)
            )
            for frame in sorted(frames):
                native = {"state": {}, "vision": {}}
                for side in ("left", "right"):
                    for field in ("arm_joint_state", "ee_joint_state", "ee_pose"):
                        native["state"][f"{side}_{field}"] = np.asarray(
                            handle[f"state/{side}_{field}s"][frame]
                        )
                for canonical, native_name, _, _ in CAMERAS:
                    native["vision"][native_name] = {
                        "color": decode_native_rgb(
                            handle, ep["camera_refs"][canonical], frame
                        )
                    }
                snapshot = planner_snapshot(native, action_step=frame)
                stem = (
                    f"frames/{ep['task']}/episode_{ep['episode']:03d}/frame_{frame:06d}"
                )
                views = {}
                for _, _, name, key in CAMERAS:
                    relative = f"{stem}_{name}.png"
                    path = output / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(snapshot.pop(key))
                    assets[relative] = file_sha256(path)
                    views[name] = relative
                local_frames[frame] = {
                    "frame": frame,
                    "snapshot": snapshot,
                    "images": views,
                }
        observations.extend(
            {"task": ep["task"], "episode": ep["episode"], **value}
            for value in local_frames.values()
        )
        operations = [row for row in segments if row["status"] == "INCLUDED"]
        for index, row in enumerate(operations):
            frame = row["interval"][0]
            past = []
            for previous_frame, observed in sorted(local_frames.items()):
                if previous_frame >= frame:
                    continue
                prior = next(
                    (
                        segment
                        for segment in segments
                        if segment["interval"][0] == previous_frame
                    ),
                    None,
                )
                past.append(
                    {**observed, "expert_action": _action(prior) if prior else None}
                )
            categories = ["initial" if index == 0 else "transition"]
            if row["mode"] != "single":
                categories.append("bimanual")
            if any(
                lane["primitive"] == "Handover"
                for lane in row["normalized_lanes"].values()
            ):
                categories.append("handover")
            if index == len(operations) - 1:
                categories.append("task_closure")
            case = {
                "task": ep["task"],
                "episode": ep["episode"],
                "split": "development",
                "card": row["card"],
                "frame": frame,
                "task_instruction": canonical_task_instruction(ep["task"], instruction),
                "source_task_instruction": instruction,
                "source": ep["source"],
                "source_sha256": ep["source_sha256"],
                "annotation_sha256": row["annotation_sha256"],
                "categories": categories,
                "current": local_frames[frame],
                "history": past,
                "reference": {
                    "action": _action(row),
                    "instruction": row["instruction"],
                    "interval": row["interval"],
                    "boundary_evidence": "ANNOTATION_DERIVED",
                },
            }
            case["expert_segments"] = [
                {
                    "origin": "DATASET_EXPERT_RECORD",
                    "interval": prior["interval"],
                    "action": _action(prior),
                    "annotated_lanes": _annotation_lanes(prior),
                    "instruction": prior["instruction"],
                    "start": local_frames[prior["interval"][0]],
                    "end": local_frames[prior["interval"][1]],
                    "execution_status": "UNKNOWN",
                    "completion_status": "UNVERIFIED",
                    "runtime_call_count": None,
                }
                for prior in segments
                if prior["interval"][1] < frame
            ]
            case["case_id"] = f"{ep['task']}_e{ep['episode']:03d}_c{row['card']:03d}"
            case["case_sha256"] = canonical_hash(case)
            cases.append(case)
        source_records.append(
            {
                key: ep[key]
                for key in (
                    "episode_id",
                    "task",
                    "episode",
                    "split",
                    "source",
                    "source_sha256",
                )
            }
        )
    (output / "cases.jsonl").write_text(
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)
    )
    assets["cases.jsonl"] = file_sha256(output / "cases.jsonl")
    # Continuous recorded replay needs the final endpoint too, including its
    # public state. These remain evaluator-private until a matched transition.
    (output / "observations.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in observations)
    )
    assets["observations.jsonl"] = file_sha256(output / "observations.jsonl")
    tasks = sorted({ep["task"] for ep in selected})
    result = {
        "schema": SCHEMA,
        "status": "FROZEN",
        "benchmark": "robodojo",
        "dataset": project_path(dataset),
        "dataset_manifest_sha256": file_sha256(dataset / "dataset_manifest.json"),
        "split": "development",
        "episodes": source_records,
        "episode_count": len(selected),
        "task_count": len(tasks),
        "case_count": len(cases),
        "tasks": tasks,
        "uncovered_tasks": sorted({ep["task"] for ep in episodes} - set(tasks)),
        "categories": dict(
            Counter(tag for case in cases for tag in case["categories"])
        ),
        "history_protocol": "completed past expert segments with start/end triplets and robot observations; annotation is not runtime execution/completion; current/future references hidden",
        "sampling": "one decision at the start of every INCLUDED development composition; no physical boundary truth",
        "artifacts_sha256": assets,
        "confirmation_used": False,
    }
    if panel is not None:
        if set(panel["case_ids"]) != {case["case_id"] for case in cases}:
            raise ValueError("selection case IDs differ from generated panel")
        result["source_selection_sha256"] = file_sha256(selection)
    (output / "manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    return result


STRICT_28_SCHEMA = "awam-recorded-28-episodes/v1"


def select_task_episodes(
    episodes: list[dict], tasks: list[str] | None = None
) -> list[dict]:
    """One fixed development episode/task; missing held-out data is an error."""
    names = sorted(set(tasks) if tasks else {row["task"] for row in episodes})
    selected = []
    for task in names:
        eligible = [
            row
            for row in episodes
            if row["task"] == task and row["split"] == "development"
        ]
        if not eligible:
            raise ValueError(f"no development episode for {task}")
        selected.append(min(eligible, key=lambda row: row["episode"]))
    return selected


def freeze_28(
    dataset: Path,
    output: Path,
    tasks: list[str] | None = None,
    *,
    episode_panel: Path | None = None,
) -> dict:
    """Freeze exact 0,28,56,... observations, keeping all task/GT boundaries private."""
    dataset, output = dataset.resolve(), output.resolve()
    outputs = ROOT / "outputs"
    if outputs.is_symlink() or output == outputs or not output.is_relative_to(outputs):
        raise ValueError("strict replay inputs must live under real outputs/")
    if output.exists():
        raise FileExistsError(output)
    release = json.loads((dataset / "dataset_manifest.json").read_text())
    if (
        release.get("schema") != "robodojo-primitive-release/v1"
        or release.get("status") != "PASS"
    ):
        raise ValueError("strict replay requires a passed released Primitive dataset")
    for name in ("episodes.jsonl", "compositions.jsonl", "source_audit.jsonl"):
        if file_sha256(dataset / name) != release["artifacts_sha256"][name]:
            raise ValueError(f"released source drift: {name}")
    inventory = list(
        map(json.loads, (dataset / "episodes.jsonl").read_text().splitlines())
    )
    compositions = list(
        map(json.loads, (dataset / "compositions.jsonl").read_text().splitlines())
    )
    selected = (
        [] if episode_panel is not None else select_task_episodes(inventory, tasks)
    )
    if episode_panel is not None:
        from awam.evaluation.episode_panel import locked_episodes

        pool = [
            dict(e, episode_id=f"{e['task']}_e{e['episode']:03d}")
            for e in inventory
            if tasks is None or e["task"] in tasks
        ]
        selected = locked_episodes(
            pool,
            json.loads(episode_panel.read_text()),
            file_sha256(dataset / "dataset_manifest.json"),
        )
    output.mkdir(parents=True)
    assets, frozen_episodes, observations = {}, [], []
    annotation_hashes = {
        digest: name
        for name, digest in release["artifacts_sha256"].items()
        if name.startswith("annotations/")
    }
    for ep in selected:
        source = Path(ep["source"])
        if file_sha256(source) != ep["source_sha256"]:
            raise ValueError(f"source drift: {ep['episode_id']}")
        segments = sorted(
            (
                row
                for row in compositions
                if (row["task"], row["episode"]) == (ep["task"], ep["episode"])
            ),
            key=lambda row: row["interval"][0],
        )
        previous = -1
        for row in segments:
            start, end = row["interval"]
            if start != previous + 1 or end < start or row["split"] != ep["split"]:
                raise ValueError(
                    f"non-contiguous source annotation: {ep['episode_id']}"
                )
            previous = end
            annotation = annotation_hashes.get(row["annotation_sha256"])
            if (
                annotation is None
                or file_sha256(dataset / annotation) != row["annotation_sha256"]
            ):
                raise ValueError("source annotation hash mismatch")
            if row["status"] == "INCLUDED":
                text, lanes, mode = composition(**row["normalized_lanes"])
                if (text, lanes, mode) != (
                    row["instruction"],
                    row["normalized_lanes"],
                    row["mode"],
                ):
                    raise ValueError("source Primitive instruction drift")
        valid = int(ep["valid_action_count"])
        coverage_path = dataset / "annotation_coverage.json"
        allow_omission = (
            coverage_path.is_file()
            and release["artifacts_sha256"].get(coverage_path.name)
            == file_sha256(coverage_path)
            and json.loads(coverage_path.read_text()).get(
                "allow_terminal_observation_omission"
            )
        )
        terminal_gap = int(ep["num_frames"]) - 1 - previous
        if valid != int(ep["num_frames"]) - 1 or terminal_gap not in (
            (0, 1) if allow_omission else (0,)
        ):
            raise ValueError("source action/observation terminal boundary mismatch")
        # Never invent an annotation for the unlabelled final observation.
        valid = min(valid, previous)
        grid = list(range(0, valid + 1, 28))
        frames = sorted(set(grid + [valid]))
        local = {}
        tcp_positions = []
        with h5py.File(source, "r") as handle:
            language = handle["instruction"][()]
            language = (
                language.decode() if isinstance(language, bytes) else str(language)
            )
            tcp_positions = [
                tcp_sample(
                    frame,
                    {
                        f"{side}_ee_pose": handle[f"state/{side}_ee_poses"][frame]
                        for side in ("left", "right")
                    },
                )
                for frame in range(valid + 1)
            ]
            for frame in frames:
                native = {"state": {}, "vision": {}}
                for side in ("left", "right"):
                    for field in ("arm_joint_state", "ee_joint_state", "ee_pose"):
                        native["state"][f"{side}_{field}"] = np.asarray(
                            handle[f"state/{side}_{field}s"][frame]
                        )
                for canonical, native_name, _, _ in CAMERAS:
                    native["vision"][native_name] = {
                        "color": decode_native_rgb(
                            handle, ep["camera_refs"][canonical], frame
                        )
                    }
                snapshot = planner_snapshot(native, action_step=frame)
                images = {}
                for _, _, view, key in CAMERAS:
                    relative = f"frames/{ep['task']}/episode_{ep['episode']:03d}/frame_{frame:06d}_{view}.png"
                    path = output / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(snapshot.pop(key))
                    assets[relative] = file_sha256(path)
                    images[view] = relative
                local[frame] = {"frame": frame, "snapshot": snapshot, "images": images}
                observations.append(
                    {"task": ep["task"], "episode": ep["episode"], **local[frame]}
                )
        cases = []
        for index, frame in enumerate(range(0, valid - 27, 28)):
            row = next(
                row
                for row in segments
                if row["interval"][0] <= frame <= row["interval"][1]
            )
            crossing = [
                {
                    "frame": s["interval"][0],
                    "instruction": s["instruction"],
                    "status": s["status"],
                }
                for s in segments
                if frame < s["interval"][0] < frame + 28
            ]
            cases.append(
                {
                    "case_id": f"{ep['task']}_e{ep['episode']:03d}_d{index:04d}",
                    "frame": frame,
                    "current": local[frame],
                    "tcp_trajectory": tcp_positions[frame : frame + 29],
                    "reference": {
                        "action": _action(row),
                        "instruction": row["instruction"],
                        "interval": row["interval"],
                        "source_card": row["card"],
                        "status": row["status"],
                        "annotated_lanes": _annotation_lanes(row),
                        "window_transitions": crossing,
                        "boundary_evidence": "ANNOTATION_DERIVED; score at dispatch start only",
                    },
                }
            )
        episode = {
            "episode_id": f"{ep['task']}_e{ep['episode']:03d}",
            "task": ep["task"],
            "episode": ep["episode"],
            "split": ep["split"],
            "prior_overlap_possible": ep["split"] == "train",
            "task_instruction": canonical_task_instruction(ep["task"], language),
            "source_task_instruction": language,
            "source": ep["source"],
            "source_sha256": ep["source_sha256"],
            "valid_action_count": valid,
            "dispatch_steps": 28,
            "terminal_frame": valid,
            "full_prefix_terminal": (valid // 28) * 28,
            "tail_rows": valid % 28,
            "cases": cases,
        }
        episode["episode_sha256"] = canonical_hash(episode)
        frozen_episodes.append(episode)
        print(
            json.dumps(
                {
                    "frozen": episode["episode_id"],
                    "split": ep["split"],
                    "dispatches": len(cases),
                    "tail_rows": valid % 28,
                }
            ),
            flush=True,
        )
    for name, rows in (
        ("episodes.jsonl", frozen_episodes),
        ("observations.jsonl", observations),
    ):
        (output / name).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        )
        assets[name] = file_sha256(output / name)
    manifest = {
        "schema": STRICT_28_SCHEMA,
        "status": "FROZEN",
        "benchmark": "robodojo",
        "dispatch_steps": 28,
        "motion_trace": "observed state TCP XYZ at each executed row; compact shared runtime summary; no task events",
        "action_contract": "independent-left-right/cooperative-dual-arm/place-precise-v3",
        "dataset": project_path(dataset),
        "dataset_manifest_sha256": file_sha256(dataset / "dataset_manifest.json"),
        "episode_count": len(selected),
        "task_count": len({e["task"] for e in selected}),
        "case_count": sum(len(e["cases"]) for e in frozen_episodes),
        "tasks": sorted({e["task"] for e in selected}),
        "split_counts": dict(Counter(e["split"] for e in selected)),
        "episode_panel": project_path(episode_panel) if episode_panel else None,
        "selection": (
            "fixed persisted episode panel"
            if episode_panel
            else "smallest development episode; no train fallback or confirmation"
        ),
        "confirmation_used": bool(episode_panel)
        and any(e["split"] == "confirmation" for e in selected),
        "gt_sampling": "instruction at exact dispatch start; cross-boundary windows audited privately",
        "tail_policy": "stop below 28 remaining rows; no padding, clipping, skipping or partial dispatch",
        "non_manipulation_policy": "observe waits for external events in 28-row calls; reset selects left/right/both source Reset lanes; unmatched posture outcomes remain unavailable; no physical execution or success claim",
        "artifacts_sha256": assets,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    return manifest
