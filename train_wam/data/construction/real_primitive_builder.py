"""Source-bound Piper real-robot release; no simulated state or robot commands."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import subprocess

import cv2
import h5py
import numpy as np
import pyarrow.parquet as pq
import imageio_ffmpeg

from awam.contracts.robodojo import composition
from awam.adapters.real import canonical_task, task_definition
from awam.adapters.real import load_spec
from awam.adapters.real import (
    CONTRACT as INSTRUCTION_CONTRACT,
    project_document,
    render_composition,
)
from awam.planner.primitives import source_primitive_action
from train_wam.data.artifacts import sha256, write_json, write_jsonl, relative
from awam.contracts.common import copy_verified_file

SCHEMA = "piper-real-primitive-release/v1"
NEW_PARTITIONS = {
    "digital_calculation_1117_150": "Digital-calculation-1117",
    "digital_calculation_1118_100": "Digital-calculation-1118",
    "digital_calculation_1118_2_70": "Digital-calculation-1118-2",
    "fill_in_letters_1117_91": "Fill-in-the-letters-1117",
    "fill_in_letters_1118_320": "Fill-in-the-letters-1118",
    "digital_calculation_1119_1": "Digital-calculation-1119",
    "fill_in_letters_1119_112": "openspace-1119",
}

CAMERAS = ("head_camera", "left_wrist_camera", "right_wrist_camera")


def original_episode(document):
    if document.get("derived_media"):
        return document["source_episode_mapping"]["episode"]
    metadata = document.get("partition_metadata")
    if metadata:
        return metadata["source_published_episode"]
    mapping = document.get("source_episode_mapping") or {}
    if mapping.get("dataset") in NEW_PARTITIONS.values():
        total = mapping.get("total_frames", mapping.get("source_total_frames"))
        if total is not None and total != document["total_frames"]:
            raise ValueError("source mapping frame length differs")
        if mapping["episode"] != document["episode"]:
            raise ValueError("new native episode mapping differs")
        return mapping["episode"]
    partition = document.get("partition_source")
    mapping = document.get("source_episode_mapping")
    if (
        not partition
        or not mapping
        or partition["source_episode"] != mapping["episode"]
    ):
        raise ValueError("missing or inconsistent native source episode mapping")
    if mapping["total_frames"] != document["total_frames"]:
        raise ValueError("source mapping frame length differs")
    return partition["source_episode"]


def source_lineage(document, partition):
    base = f"real:{Path(partition).parts[0]}:{original_episode(document)}"
    return base + ":" + document["clip_id"] if document.get("derived_media") else base


def split_group(document, partition):
    return f"real:{Path(partition).parts[0]}:{original_episode(document)}"


def uniform_four_task_selection(selected, omitted):
    """User selection: no retry/numbers/stack, evenly spaced 200 from three pools."""
    caps = {
        "digital_calculation_600/main": 200,
        "chinese_chess_700/early_simple_layout/main": 200,
        "fill_in_letters_400/main": 200,
    }
    pools = {}
    keep = []
    omitted = list(omitted)

    def omit(r, reason):
        omitted.append(
            dict(
                annotation=relative(r["annotation"]),
                sha256=sha256(r["annotation"]),
                partition=r["partition"],
                reason=reason,
            )
        )

    for r in selected:
        if canonical_task(r["document"]["task"]) in {"arrange_numbers", "stack_block"}:
            omit(r, "user_removed_task")
        elif "retry_grasp" in Path(r["partition"]).parts:
            omit(r, "user_removed_retry_grasp")
        elif r["partition"] in caps:
            pools.setdefault(r["partition"], []).append(r)
        else:
            keep.append(r)
    for partition, count in caps.items():
        pool = sorted(
            pools[partition],
            key=lambda r: (original_episode(r["document"]), r["document"]["episode"]),
        )
        if len(pool) < count:
            raise ValueError(f"insufficient uniform pool: {partition}")
        indices = set(
            np.rint(np.linspace(0, len(pool) - 1, count)).astype(int).tolist()
        )
        assert len(indices) == count
        for i, r in enumerate(pool):
            if i in indices:
                keep.append(r)
            else:
                omit(r, "user_uniform_200_not_selected")
    return (
        sorted(keep, key=lambda r: (r["partition"], r["document"]["episode"])),
        omitted,
    )


def select_annotations(
    source, labels=None, *, main_only=False, early_simple_limit=200, all_data=False
):
    """Freeze explicit partition paths; never infer raw IDs from old filenames."""
    labels = labels or source / "label_data"
    paths = sorted(labels.rglob("*.annotation.json"))
    if not paths:
        raise ValueError("no real annotations")
    grouped, omitted = {}, []
    for path in paths:
        d = json.loads(path.read_text())
        if (
            d["benchmark"] != "real_robot"
            or d["robot_model"] != "piper_x_dual"
            or d["frequency_hz"] != 30
        ):
            raise ValueError(f"source embodiment/rate mismatch: {path}")
        partition = (
            str(path.parent.parent.relative_to(labels))
            if main_only or all_data
            else None
        )
        native_new = partition in NEW_PARTITIONS
        if not all_data and (d.get("excluded") or d.get("training_eligible") is False):
            omitted.append(
                dict(
                    annotation=relative(path),
                    sha256=sha256(path),
                    partition=partition,
                    reason=(
                        "source_excluded"
                        if d.get("excluded")
                        else "source_training_ineligible"
                    ),
                )
            )
            continue
        if (
            native_new
            and d.get("source_episode_mapping", {}).get("dataset")
            != NEW_PARTITIONS[partition]
        ):
            raise ValueError(f"new partition mapping mismatch: {path}")
        if (
            main_only
            and not all_data
            and not native_new
            and "main" not in Path(partition).parts
        ):
            omitted.append(
                dict(
                    annotation=relative(path),
                    sha256=sha256(path),
                    reason="not_main",
                    partition=partition,
                )
            )
            continue
        if main_only and not all_data and not native_new:
            parts = Path(partition).parts
            metadata = d.get("partition_metadata") or d.get("partition_source") or {}
            if parts[-1] != "main" or metadata.get("group") != "/".join(parts[1:]):
                raise ValueError(f"partition path/metadata mismatch: {path}")
            if (
                d.get("partition_metadata")
                and d["partition_metadata"]["source_folder"] != parts[0]
            ):
                raise ValueError(f"source folder mismatch: {path}")
        key = partition or d["task"]
        grouped.setdefault(key, []).append((path, d))
    selected = []
    for key, values in sorted(grouped.items()):
        values.sort(key=lambda item: item[1]["episode"])
        if len({d["episode"] for _, d in values}) != len(values):
            raise ValueError(f"duplicate partition episode: {key}")
        if (
            main_only
            and not all_data
            and key == "chinese_chess_700/early_simple_layout/main"
        ):
            if early_simple_limit < 1 or len(values) < early_simple_limit:
                raise ValueError("insufficient early main episodes for requested limit")
            omitted.extend(
                dict(
                    annotation=relative(p),
                    sha256=sha256(p),
                    partition=key,
                    reason="early_simple_layout_limit",
                )
                for p, _ in values[early_simple_limit:]
            )
            values = values[:early_simple_limit]
        for path, d in values:
            if main_only or all_data:
                lineage = source_lineage(d, key)
            else:
                lineage = f"real:{d['task']}:{d['episode']}"
            selected.append(
                dict(
                    annotation=path,
                    document=d,
                    partition=key if main_only or all_data else None,
                    lineage=lineage,
                )
            )
    if len({r["lineage"] for r in selected}) != len(selected):
        raise ValueError("duplicate original source lineage across selected partitions")
    return selected, omitted


def native_paths(source, source_task, episode, partition=None):
    root = (
        source / "raw_data" / NEW_PARTITIONS[partition]
        if partition in NEW_PARTITIONS
        else source / "raw_data" / (partition or source_task) / "piper_x_dual"
    )
    if not (root / "meta/info.json").exists() and partition in NEW_PARTITIONS:
        alternatives = [
            source / "raw_data" / partition,
            source / "raw_data" / partition / "piper_x_dual",
            source / "raw_data_2" / NEW_PARTITIONS[partition],
        ]
        root = next((r for r in alternatives if (r / "meta/info.json").exists()), root)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    if info["fps"] != 30:
        raise ValueError(f"unsupported real source frequency: {root}")
    fields = dict(
        episode_index=episode,
        episode_chunk=episode // int(info.get("chunks_size", 1000)),
    )
    parquet = root / info["data_path"].format(**fields)
    videos = [
        root / info["video_path"].format(**fields, video_key=f"colors.{camera}")
        for camera in CAMERAS
    ]
    return info_path, parquet, videos


def intervals(document, *, ignore_source_flags=False, instruction_spec=None):
    """Shared closed-contact frame belongs to the incoming instruction.

    A Grasp target may reach that frame; no Grasp observation starts on it.
    Other overlaps, gaps and truncated source lanes fail explicitly.
    """
    original = document
    if document.get("task"):
        document, _ = project_document(document)
    lanes = {}
    total = document["total_frames"]
    for arm in ("left", "right"):
        source = document["lanes"][arm]
        if source[0]["start_frame"] != 0 or source[-1]["end_frame"] != total - 1:
            raise ValueError(f"{arm}: incomplete lane")
        spans = []
        for index, segment in enumerate(source):
            start, end = segment["start_frame"], segment["end_frame"]
            if not 0 <= start <= end < total:
                raise ValueError("invalid interval")
            if index + 1 < len(source):
                following = source[index + 1]
                delta = following["start_frame"] - end
                if delta == 0:
                    if not (
                        segment["primitive"] == "Grasp"
                        and following["primitive"] == "Place"
                        and segment["arguments"]["target"]
                        == following["arguments"]["target"]
                    ):
                        raise ValueError("unsupported source overlap")
                elif delta != 1:
                    raise ValueError("source lane gap/overlap")
                stop = following["start_frame"]
            else:
                stop = total - 1
            spans.append((start, stop, segment))
        lanes[arm] = spans
    cuts = sorted(
        {value for spans in lanes.values() for a, b, _ in spans for value in (a, b)}
    )
    result = []
    for start, stop in zip(cuts, cuts[1:]):
        pair = {
            arm: next(s for a, b, s in spans if a <= start < b)
            for arm, spans in lanes.items()
        }
        source_pair = {
            arm: original["lanes"][arm][
                next(i for i, s in enumerate(document["lanes"][arm]) if s is pair[arm])
            ]
            for arm in ("left", "right")
        }
        text, normalized, mode = (
            render_composition(pair["left"], pair["right"], task=document["task"])
            if document.get("task")
            else composition(pair["left"], pair["right"])
        )
        eligible = ignore_source_flags or all(
            lane.get("training_eligible") is not False for lane in source_pair.values()
        )
        source_rendered_instruction = text
        instruction_exclusion = None
        if text and instruction_spec:
            from awam.adapters.real import instruction_in_spec

            if not instruction_in_spec(
                canonical_task(document["task"]), text, instruction_spec
            ):
                instruction_exclusion = "instruction_not_in_user_spec"
                text = None
        action = (
            source_primitive_action(**normalized, benchmark="real_robot")
            if text
            else {}
        )
        if text and text.startswith("Perform both actions simultaneously:"):
            action["left"] = {"primitive": "Reset"}
        result.append(
            dict(
                interval=[start, stop],
                instruction=text,
                training_eligible=eligible,
                lanes=normalized,
                source_lanes=source_pair,
                source_rendered_instruction=source_rendered_instruction,
                instruction_exclusion=instruction_exclusion,
                primitive_action=action,
                mode=mode,
            )
        )
    return result


def _episode(arguments):
    annotation, source, output = map(Path, arguments[:3])
    split = arguments[3]
    cv2.setNumThreads(1)
    d = json.loads(annotation.read_text())
    source_task, episode, n = d["task"], d["episode"], d["total_frames"]
    partition = arguments[4] if len(arguments) > 4 else None
    source_id = partition or source_task
    lineage = (
        source_lineage(d, partition) if partition else f"real:{source_task}:{episode}"
    )
    source_split_group = split_group(d, partition) if partition else lineage
    task = canonical_task(source_task)
    info_path, parquet, videos = native_paths(source, source_task, episode, partition)
    table = pq.read_table(parquet).to_pydict()
    states = np.concatenate(
        [
            np.asarray(table[f"states.{a}_arm"], dtype=np.float32)
            for a in ("left", "right")
        ],
        axis=1,
    )
    actions = np.concatenate(
        [
            np.asarray(table[f"actions.{a}_arm"], dtype=np.float32)
            for a in ("left", "right")
        ],
        axis=1,
    )
    if (
        states.shape != (n, 14)
        or actions.shape != (n, 14)
        or not np.isfinite(states).all()
        or not np.isfinite(actions).all()
    ):
        raise ValueError(f"{task}/{episode}: invalid source vectors")
    all_data = bool(arguments[6]) if len(arguments) > 6 else False
    vector_audit = None
    if not np.array_equal(actions[:-1], states[1:]):
        difference = np.abs(actions[:-1] - states[1:])
        vector_audit = dict(
            task=task,
            source_task=source_task,
            source_partition=partition,
            lineage_id=lineage,
            episode=episode,
            split=split,
            excluded=True,
            annotation=relative(annotation),
            annotation_sha256=sha256(annotation),
            parquet=relative(parquet),
            parquet_sha256=sha256(parquet),
            reason="native_next_state_action_mismatch",
            rows=np.flatnonzero(np.any(difference != 0, axis=1)).tolist(),
            max_error=float(difference.max()),
        )
        if not all_data:
            return vector_audit
        # Supervision is actual observed next state, never the disagreeing command.
        vector_audit.update(
            excluded=False, resolution="retained; supervised actual observed next state"
        )
        actions = np.concatenate([states[1:], states[-1:]], axis=0)
    timestamps = np.asarray(table["timestamp"], dtype=np.float64)
    if (
        not np.array_equal(np.asarray(table["frame_index"]), np.arange(n))
        or np.max(np.abs(np.diff(timestamps) - 1 / 30)) > 1e-4
    ):
        raise ValueError(f"{task}/{episode}: frame/time alignment mismatch")
    recovery = None
    if all_data:
        from train_wam.data.construction.real_annotation_recovery import (
            recover_unlabeled_pair,
        )

        d, recovery = recover_unlabeled_pair(d, annotation)
    instruction_spec = arguments[7] if len(arguments) > 7 else None
    parts = intervals(
        d, ignore_source_flags=all_data, instruction_spec=instruction_spec
    )
    destination = output / "episodes" / task / source_id / f"episode_{episode:06d}.hdf5"
    destination.parent.mkdir(parents=True, exist_ok=True)
    hashes = {relative(p): sha256(p) for p in [annotation, info_path, parquet, *videos]}
    identity = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    reuse = arguments[5] if len(arguments) > 5 else None
    reused = None
    if not destination.exists() and reuse:
        # Labels may change; only reuse RGB/state bytes after native sources and
        # the complete published materialization have independently matched.
        native_hashes = {k: v for k, v in hashes.items() if k != relative(annotation)}
        previous_hashes = {
            k: v
            for k, v in reuse["source_hashes"].items()
            if not k.endswith(".annotation.json")
        }
        previous = Path(reuse["source_hdf5"])
        if (
            native_hashes == previous_hashes
            and sha256(previous) == reuse["materialized_sha256"]
        ):
            with h5py.File(previous, "r") as h:
                if (
                    not h.attrs.get("complete")
                    or h.attrs.get("fps") != 30
                    or not np.array_equal(h["joint_action/vector"][:], states)
                    or any(len(h[f"cameras/{c}"]) != n for c in CAMERAS)
                ):
                    raise ValueError("reused native materialization differs")
            temporary = destination.with_suffix(".partial")
            copy_verified_file(previous, temporary)
            with h5py.File(temporary, "r+") as h:
                h.attrs["source_identity"] = identity
            temporary.replace(destination)
            reused = dict(
                source_hdf5=relative(previous),
                sha256=reuse["materialized_sha256"],
                native_source_hashes="PASS",
                full_state_parity="PASS",
            )
    cached = False
    if destination.exists():
        with h5py.File(destination, "r") as handle:
            cached = handle.attrs.get(
                "source_identity"
            ) == identity and handle.attrs.get("complete", False)
        if not cached:
            raise ValueError(f"materialized source changed: {destination}")
    if not cached:
        temporary = destination.with_suffix(".partial")
        with h5py.File(temporary, "w") as handle:
            handle.create_dataset("joint_action/vector", data=states)
            for camera, video in zip(CAMERAS, videos):
                size = (320, 256) if camera == "head_camera" else (160, 128)
                capture = subprocess.Popen(
                    [
                        imageio_ffmpeg.get_ffmpeg_exe(),
                        "-v",
                        "error",
                        "-threads",
                        "1",
                        "-i",
                        str(video),
                        "-vf",
                        f"scale={size[0]}:{size[1]}",
                        "-threads",
                        "1",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "bgr24",
                        "pipe:1",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                dataset = handle.create_dataset(
                    f"cameras/{camera}", (n,), dtype=h5py.vlen_dtype(np.dtype("uint8"))
                )
                for index in range(n):
                    payload = capture.stdout.read(size[0] * size[1] * 3)
                    if len(payload) != size[0] * size[1] * 3:
                        raise ValueError(f"{video}: missing frame {index}")
                    bgr = np.frombuffer(payload, np.uint8).reshape(size[1], size[0], 3)
                    # Store model camera sizes once; decoder explicitly restores RGB.
                    ok, encoded = cv2.imencode(
                        ".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]
                    )
                    if not ok:
                        raise ValueError("JPEG encoding failed")
                    dataset[index] = encoded
                if capture.stdout.read(1):
                    raise ValueError(f"{video}: extra frames beyond parquet")
                capture.stdout.close()
                error = capture.stderr.read().decode()
                if capture.wait() != 0:
                    raise ValueError(f"{video}: {error}")
                capture.stderr.close()
            handle.attrs.update(source_identity=identity, complete=True, fps=30)
        temporary.replace(destination)
    return dict(
        task=task,
        source_task=source_task,
        source_partition=partition,
        source_id=source_id,
        lineage_id=lineage,
        split_group=source_split_group,
        episode=episode,
        split=split,
        frames=n,
        source_hdf5=relative(destination),
        materialized_sha256=sha256(destination),
        source_hashes=hashes,
        annotation=relative(annotation),
        compositions=parts,
        reused_materialization=reused,
        source_instruction=d.get("instruction_native") or d.get("source_instruction"),
        instruction=(
            load_spec(instruction_spec)[0][task]
            if instruction_spec
            else task_definition(task)["instruction"]
        ),
        review_status=d.get("review_status"),
        source_flag_policy="ignore_for_training" if all_data else "respect",
        vector_audit=vector_audit,
        recovered_annotation=recovery,
        state_moments=_moments(states[:-1]),
        action_moments=_moments(actions[:-1]),
    )


def _moments(values):
    values = values.astype(np.float64)
    return dict(
        count=len(values),
        sum=values.sum(0).tolist(),
        square=(values**2).sum(0).tolist(),
        minimum=values.min(0).tolist(),
        maximum=values.max(0).tolist(),
    )


def statistics(episodes, key):
    moments = [e[key] for e in episodes if e["split"] == "train"]
    count = sum(m["count"] for m in moments)
    mean = np.sum([m["sum"] for m in moments], axis=0) / count
    variance = np.maximum(
        np.sum([m["square"] for m in moments], axis=0) / count - mean**2, 0
    )
    return dict(
        count=count,
        global_mean=mean.tolist(),
        global_std=np.maximum(np.sqrt(variance), 1e-6).tolist(),
        global_min=np.min([m["minimum"] for m in moments], axis=0).tolist(),
        global_max=np.max([m["maximum"] for m in moments], axis=0).tolist(),
    )


def build(
    source,
    output,
    workers=8,
    validation_fraction=0.05,
    *,
    labels=None,
    main_only=False,
    early_simple_limit=200,
    min_valid_steps=8,
    equation_start_episode=0,
    reuse_release=None,
    all_data=True,
    selection_profile=None,
    instruction_spec=None,
):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation fraction must be between zero and one")
    if (output / "dataset_manifest.json").exists():
        raise ValueError("release already exists; preserve its identity")
    output.mkdir(parents=True, exist_ok=True)
    selected, omitted = select_annotations(
        source,
        labels,
        main_only=main_only,
        early_simple_limit=early_simple_limit,
        all_data=all_data,
    )
    if selection_profile == "four-task-uniform-200":
        if not all_data:
            raise ValueError("user profile requires source flags ignored")
        selected, omitted = uniform_four_task_selection(selected, omitted)
    kept = []
    for record in selected:
        d = record["document"]
        if (
            not all_data
            and canonical_task(d["task"]) == "complete_equation"
            and record["partition"] not in NEW_PARTITIONS
            and d["episode"] < equation_start_episode
        ):
            omitted.append(
                dict(
                    annotation=relative(record["annotation"]),
                    sha256=sha256(record["annotation"]),
                    partition=record["partition"],
                    reason="complete_equation_before_start_episode",
                )
            )
        else:
            kept.append(record)
    selected = kept
    write_json(
        output / "source_selection.json",
        dict(
            labels=relative(labels or source / "label_data"),
            task_episode_filters=(
                {}
                if all_data
                else {
                    "complete_equation": dict(
                        minimum_partition_episode=equation_start_episode
                    )
                }
            ),
            instruction_spec=(
                dict(path=relative(instruction_spec), sha256=sha256(instruction_spec))
                if instruction_spec
                else None
            ),
            selection_profile=selection_profile,
            uniform_rule=(
                "sort by original source episode; round(linspace(0,N-1,200)); includes both endpoints"
                if selection_profile
                else None
            ),
            all_data=all_data,
            source_flags="ignored" if all_data else "respected",
            main_only=main_only and not all_data,
            early_simple_layout_limit=(
                early_simple_limit if main_only and not all_data else None
            ),
            early_selection="all" if all_data else "lowest_numeric_partition_episode",
            selected=[
                dict(
                    annotation=relative(r["annotation"]),
                    sha256=sha256(r["annotation"]),
                    partition=r["partition"],
                    lineage_id=r["lineage"],
                )
                for r in selected
            ],
            omitted=omitted,
        ),
    )
    tasks = {}
    for record in selected:
        d = record["document"]
        tasks.setdefault(
            (
                Path(record["partition"]).parts[0]
                if d.get("derived_media")
                else record["partition"] or d["task"]
            ),
            [],
        ).append(record)
    if not tasks:
        raise ValueError("no real annotations")
    jobs = []
    reuse = {}
    if reuse_release:
        previous_manifest = json.loads(
            (reuse_release / "dataset_manifest.json").read_text()
        )
        if (
            previous_manifest["fps"] != 30
            or sha256(reuse_release / "episodes.jsonl")
            != previous_manifest["artifacts_sha256"]["episodes.jsonl"]
        ):
            raise ValueError("reuse release identity/rate mismatch")
        reuse = {
            e["lineage_id"]: e
            for e in map(
                json.loads, (reuse_release / "episodes.jsonl").read_text().splitlines()
            )
        }
    for task, values in sorted(tasks.items()):
        groups = {split_group(r["document"], r["partition"]) for r in values}
        ordered = sorted(
            groups, key=lambda group: hashlib.sha256(f"42:{group}".encode()).hexdigest()
        )
        held = set(ordered[: max(1, round(len(groups) * validation_fraction))])
        for record in values:
            jobs.append(
                (
                    str(record["annotation"]),
                    str(source),
                    str(output),
                    (
                        "development"
                        if split_group(record["document"], record["partition"]) in held
                        else "train"
                    ),
                    record["partition"],
                    reuse.get(record["lineage"]),
                    all_data,
                    str(instruction_spec) if instruction_spec else None,
                )
            )
    episodes, excluded = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(_episode, jobs, chunksize=1):
            (excluded if result.get("excluded") else episodes).append(result)
            processed = len(episodes) + len(excluded)
            if processed % 10 == 0:
                print(
                    f"processed {processed}/{len(jobs)}; excluded {len(excluded)}",
                    flush=True,
                )
    publish(
        source,
        output,
        episodes,
        excluded,
        validation_fraction,
        min_valid_steps=min_valid_steps,
    )


def publish(
    source,
    output,
    episodes,
    excluded,
    validation_fraction=0.05,
    *,
    fps=30,
    temporal_sampling=None,
    min_valid_steps=8,
):
    """One release/index/norm implementation for native and resampled Piper data."""
    if not 1 <= min_valid_steps <= 32:
        raise ValueError("min_valid_steps must be in 1..32")
    write_json(
        output / "excluded_episodes.json",
        dict(source_count=len(episodes) + len(excluded), excluded=excluded),
    )
    write_jsonl(output / "episodes.jsonl", episodes)
    write_jsonl(
        output / "split_assignments.jsonl",
        [
            dict(
                task=e["task"],
                source_task=e["source_task"],
                source_partition=e["source_partition"],
                lineage_id=e["lineage_id"],
                episode=e["episode"],
                split=e["split"],
            )
            for e in episodes
        ],
    )
    from train_wam.data.construction.robodojo_primitive import select_validation_windows

    candidates = []
    for e in episodes:
        if e["split"] != "development":
            continue
        for card, part in enumerate(e["compositions"]):
            if not part["instruction"] or part.get("training_eligible") is False:
                continue
            a, b = part["interval"]
            for frame in range(a, b - min_valid_steps + 1):
                candidates.append(
                    dict(
                        sample_id=f"real:{e['source_id']}:{e['episode']}:{frame}",
                        split="development",
                        task=e["task"],
                        source_partition=e["source_partition"],
                        episode=e["episode"],
                        frame_index=frame,
                        card=card,
                        repeat=False,
                    )
                )
    fixed_validation = select_validation_windows(candidates, 1000, seed=42)
    validation_ids = {r["sample_id"] for r in fixed_validation}
    counts = {"train": 0, "development": 0}
    with (output / "samples.jsonl").open("w") as samples, (
        output / "train_index.jsonl"
    ).open("w") as train, (output / "validation_index.jsonl").open("w") as val:
        for e in episodes:
            for card, part in enumerate(e["compositions"]):
                if not part["instruction"] or part.get("training_eligible") is False:
                    continue
                a, b = part["interval"]
                for frame in range(a, b - min_valid_steps + 1):
                    valid = min(32, b - frame)
                    sid = f"real:{e['source_id']}:{e['episode']}:{frame}"
                    if e["split"] == "development" and sid not in validation_ids:
                        continue
                    row = dict(
                        schema="piper-real-primitive-record",
                        schema_version="1.0",
                        sample_id=sid,
                        task=e["task"],
                        source_task=e["source_task"],
                        source_partition=e["source_partition"],
                        task_instruction=e["instruction"],
                        episode=e["episode"],
                        card=card,
                        frame_index=frame,
                        split=e["split"],
                        benchmark_origin="real_robot",
                        training_eligible=e["split"] == "train",
                        global_lineage_id=e["lineage_id"],
                        composition_interval=[a, b],
                        wam_condition=part["instruction"],
                        provenance=dict(source_hdf5=e["source_hdf5"]),
                        model_visible=dict(
                            step=part["primitive_action"],
                            proprio_ref=dict(
                                dataset="/joint_action/vector", frame=frame
                            ),
                            rgb_refs=[
                                dict(
                                    source=e["source_hdf5"],
                                    dataset=f"/cameras/{c}",
                                    encoding="jpeg_rgb",
                                )
                                for c in CAMERAS
                            ],
                        ),
                        target=dict(
                            action_ref=dict(
                                source=e["source_hdf5"],
                                dataset="/joint_action/vector",
                                start=frame + 1,
                                valid_length=valid,
                                horizon=32,
                                dimension=14,
                            ),
                            prefix_valid_mask=[1] * valid + [0] * (32 - valid),
                        ),
                    )
                    samples.write(json.dumps(row) + "\n")
                    index = dict(
                        sample_id=sid,
                        split=e["split"],
                        task=e["task"],
                        source_partition=e["source_partition"],
                        episode=e["episode"],
                        frame_index=frame,
                        card=card,
                        repeat=False,
                    )
                    (train if e["split"] == "train" else val).write(
                        json.dumps(index) + "\n"
                    )
                    counts[e["split"]] += 1
    write_jsonl(output / "validation_index.jsonl", fixed_validation)
    write_jsonl(output / "validation_typical_1000_index.jsonl", fixed_validation)
    from train_wam.data.normalization import (
        REAL_NORMALIZATION,
        validate_real_normalization,
    )

    validate_real_normalization()
    if (output / "normalization.json").resolve() != REAL_NORMALIZATION.resolve():
        copy_verified_file(REAL_NORMALIZATION, output / "normalization.json")
    selection = json.loads((output / "source_selection.json").read_text())
    write_json(
        output / "training_coverage.json",
        dict(
            episodes=len(episodes),
            without_labeled_manipulation=[
                dict(annotation=e["annotation"], lineage_id=e["lineage_id"])
                for e in episodes
                if not any(
                    p["instruction"]
                    and p["interval"][1] - p["interval"][0] >= min_valid_steps
                    for p in e["compositions"]
                )
            ],
            instruction_exclusions=[
                dict(
                    annotation=e["annotation"],
                    interval=p["interval"],
                    source_instruction=p.get("source_rendered_instruction"),
                    reason=p["instruction_exclusion"],
                )
                for e in episodes
                for p in e["compositions"]
                if p.get("instruction_exclusion")
            ],
            recovered_annotations=[
                e["recovered_annotation"]
                for e in episodes
                if e.get("recovered_annotation")
            ],
            source_command_mismatches=[
                e["vector_audit"] for e in episodes if e.get("vector_audit")
            ],
            supervision="actual observed next state; source commands retained only in provenance when inconsistent",
        ),
    )
    artifacts = {p.name: sha256(p) for p in output.iterdir() if p.is_file()}
    write_json(
        output / "dataset_manifest.json",
        dict(
            schema=SCHEMA,
            benchmark="real_robot",
            robot_model="piper_x_dual",
            status="PASS",
            training_authorized=False,
            fps=fps,
            minimum_valid_steps=min_valid_steps,
            supervise_endpoint_padding=True,
            counts=counts,
            episodes=len(episodes),
            validation_panel_windows=1000,
            validation_selection=dict(
                candidate_windows=len(candidates),
                retained_windows=1000,
                seed=42,
                rule="task-balanced then episode/composition round-robin; source-recording held out; unselected dev windows not emitted",
            ),
            instruction_spec=selection.get("instruction_spec"),
            normalization_policy=dict(
                mode="fixed",
                source=relative(REAL_NORMALIZATION),
                sha256=sha256(REAL_NORMALIZATION),
            ),
            source_selection_policy=dict(
                all_data=selection.get("all_data", False),
                source_flags=selection.get("source_flags", "respected"),
            ),
            text_cache_policy=dict(
                required_for_dataset_release=False, build_phase="training_preparation"
            ),
            camera_codec="ffmpeg-bicubic-head320x256-wrists160x128-jpeg95-rgb/v1",
            release_gates=dict(
                source_vectors="PASS",
                next_state_alignment="PASS",
                video_frame_counts="PASS",
                episode_split="PASS",
                fixed_normalization="PASS",
                model_input_review="NOT_RUN",
                text_cache="NOT_RUN",
            ),
            task_semantics_sha256=sha256(
                Path(__file__).resolve().parents[3] / "awam/adapters/real_tasks.json"
            ),
            instruction_contract=INSTRUCTION_CONTRACT,
            instruction_renderer_sha256=sha256(
                Path(__file__).resolve().parents[3] / "awam/adapters/real.py"
            ),
            artifacts_sha256=artifacts,
            source=relative(source),
            validation_fraction=validation_fraction,
            temporal_sampling=temporal_sampling,
            boundary_rule="shared contact frame assigned to Place observation; Grasp may target contact state",
            acceptance="offline held-out native joint/gripper error; physical task success requires live evaluation",
        ),
    )
    print(json.dumps(counts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("data/datasets/piper_real_data")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/datasets/real_primitive_6_all_data")
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--fps", type=int, choices=(30,), default=30)
    parser.add_argument("--min-valid-steps", type=int, default=8)
    parser.add_argument("--complete-equation-start-episode", type=int, default=200)
    parser.add_argument("--labels", type=Path)
    parser.add_argument(
        "--reuse-release",
        type=Path,
        help="reuse hash-verified unchanged native RGB/state, rebuilding all annotations/indices/norm",
    )
    parser.add_argument(
        "--instruction-spec",
        type=Path,
        help="enforce the supplied user Primitive standard; record unsupported source segments without rewriting intent",
    )
    parser.add_argument("--selection-profile", choices=["four-task-uniform-200"])
    parser.add_argument(
        "--all-data",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include every partition and ignore source eligibility/exclusion flags; preserve flags as provenance",
    )
    parser.add_argument(
        "--main-only", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--early-simple-layout-limit", type=int, default=200)
    args = parser.parse_args()
    build(
        args.source,
        args.output,
        args.workers,
        labels=args.labels,
        main_only=args.main_only,
        early_simple_limit=args.early_simple_layout_limit,
        min_valid_steps=args.min_valid_steps,
        equation_start_episode=args.complete_equation_start_episode,
        reuse_release=args.reuse_release,
        all_data=args.all_data,
        selection_profile=args.selection_profile,
        instruction_spec=args.instruction_spec,
    )


if __name__ == "__main__":
    main()
