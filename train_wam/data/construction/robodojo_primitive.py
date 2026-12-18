"""Build a source-bound Primitive release from RoboDojo human annotations."""

from __future__ import annotations
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from copy import deepcopy
import hashlib
import h5py
import numpy as np
from train_wam.data.construction.robodojo_source import (
    audit_episode,
    load_vectors,
    STATE_DATASETS,
    ACTION_DATASETS,
    _moments,
    combine_moments,
)
from train_wam.data.artifacts import ROOT, sha256, relative, write_json, write_jsonl
from awam.contracts.robodojo import composition, REQUIRED, QUIET
from train_wam.data.construction.robodojo_slots import (
    parse_whitelist,
    slot_issues,
    validate_lane,
    annotation_segments,
)
from awam.planner.primitives import source_primitive_action
from awam.contracts.common import copy_verified_file

SCHEMA = "robodojo-primitive-release/v1"
MIN_VALID_STEPS = 8


def sample_index_record(row):
    """Persist the grouping identity used by fixed validation sampling."""
    return dict(
        sample_id=row["sample_id"],
        split=row["split"],
        task=row["task"],
        episode=row["episode"],
        frame_index=row["frame_index"],
        card=row["card"],
        repeat=False,
    )


def select_validation_windows(rows, count, seed=20261031):
    """Deterministic task/condition round-robin; never sample training rows."""
    groups = {}
    for row in rows:
        groups.setdefault(
            (
                row["task"],
                row["card"],
                row["episode"],
                row.get("source_partition") or "",
            ),
            [],
        ).append(row)
    for values in groups.values():
        values.sort(
            key=lambda r: hashlib.sha256(
                f"{seed}:{r['sample_id']}".encode()
            ).hexdigest()
        )
    selected = []
    tasks = sorted({key[0] for key in groups})
    lanes = {
        task: [groups[key] for key in sorted(groups) if key[0] == task]
        for task in tasks
    }
    offsets = dict.fromkeys(tasks, 0)
    while len(selected) < count:
        progress = False
        for task in tasks:
            available = [g for g in lanes[task] if g]
            if available:
                selected.append(available[offsets[task] % len(available)].pop())
                offsets[task] += 1
                progress = True
                if len(selected) == count:
                    break
        if not progress:
            raise ValueError(
                f"only {len(selected)} validation windows available; requested {count}"
            )
    return selected


def merge_xylophone_handover(document):
    """Fold only the mallet transfer preparation into its adjacent handover.

    Keep the source document unchanged; return explicit interval provenance.
    """
    d = deepcopy(document)
    changes = []
    if d["task"] != "play_Xylophone":
        return d, changes
    left, right = d["lanes"]["left"], d["lanes"]["right"]
    for carry in list(left):
        if carry["primitive"] != "Carry":
            continue
        following = next(
            (x for x in left if x["start_frame"] == carry["end_frame"] + 1), None
        )
        if not following or following["primitive"] != "Handover":
            continue
        args = following.get("arguments") or {}
        if (args.get("giver_arm"), args.get("receiver_arm")) != ("left", "right"):
            continue
        if (carry.get("arguments") or {}).get("target") != args.get("target"):
            raise ValueError("xylophone Carry/Handover object mismatch")
        old, new = following["start_frame"], carry["start_frame"]
        peer = next(
            (
                x
                for x in right
                if x["primitive"] == "Handover"
                and x["start_frame"] == old
                and x["end_frame"] == following["end_frame"]
            ),
            None,
        )
        before = next((x for x in right if x["end_frame"] == old - 1), None)
        if (
            peer is None
            or before is None
            or before["primitive"].lower() not in ("observe", "inactive")
            or before["start_frame"] >= new
        ):
            raise ValueError(
                "xylophone transfer preparation has conflicting right-arm action"
            )
        before["end_frame"] = new - 1
        following["start_frame"] = peer["start_frame"] = new
        left.remove(carry)
        for skill in d["skills"]:
            if skill["end_frame"] == old - 1:
                skill["end_frame"] = new - 1
            elif skill["start_frame"] == old:
                skill["start_frame"] = new
        changes.append(
            dict(
                task=d["task"],
                episode=d["episode"],
                rule="xylophone_carry_into_handover",
                carry_interval=[new, old - 1],
                handover_interval=[new, following["end_frame"]],
            )
        )
    return d, changes


def training_frames(start, end, total_frames):
    """Keep starts with at least one native transition in the composition."""
    return range(start, max(start, min(end, total_frames - 1) - MIN_VALID_STEPS + 1))


def normalize_source_annotation(document):
    d, changes = merge_xylophone_handover(document)
    if d["task"] == "stack_blocks":
        old = "on top of the first blockin the center of the table"
        new = "on top of the first block in the center of the table"
        for arm, segments in d["lanes"].items():
            for segment in segments:
                args = segment.get("arguments") or {}
                if (
                    segment["primitive"] == "Place"
                    and args.get("placement_relation") == old
                ):
                    args["placement_relation"] = new
                    if isinstance(segment.get("instruction"), str):
                        segment["instruction"] = segment["instruction"].replace(
                            old, new
                        )
                    changes.append(
                        dict(
                            task=d["task"],
                            episode=d["episode"],
                            rule="stack_blocks_placement_spelling",
                            lane=arm,
                            interval=[segment["start_frame"], segment["end_frame"]],
                            slot="placement_relation",
                            old=old,
                            new=new,
                        )
                    )
    return d, changes


def select_annotations(paths, excluded_episodes=()):
    """Keep explicit source exclusions hash-bound, without modifying labels."""
    excluded = set(excluded_episodes)
    selected, omitted, found = [], [], set()
    for path in paths:
        d = json.loads(path.read_text())
        key = f"{d['task']}/{d['episode']}"
        if key in excluded:
            found.add(key)
            omitted.append(
                dict(
                    task=d["task"],
                    episode=d["episode"],
                    annotation=relative(path),
                    sha256=sha256(path),
                    reason="explicit_user_exclusion",
                )
            )
        else:
            selected.append(path)
    if excluded - found:
        raise ValueError(f"unknown excluded episodes: {sorted(excluded - found)}")
    return selected, omitted


def partition_valid_annotation_lanes(paths, *, primitive_only=False):
    """Quarantine structurally invalid episodes without guessing lane boundaries."""
    selected, rejected = [], []
    for path in paths:
        document, _ = normalize_source_annotation(json.loads(path.read_text()))
        try:
            validate_annotation_lanes(document, primitive_only=primitive_only)
        except ValueError as error:
            rejected.append(
                dict(
                    task=document["task"],
                    episode=document["episode"],
                    annotation=relative(path),
                    sha256=sha256(path),
                    reason="invalid_annotation_lanes",
                    detail=str(error),
                )
            )
        else:
            selected.append(path)
    return selected, rejected


def validate_annotation_lanes(document, *, primitive_only=False):
    for arm in ("left", "right"):
        validate_lane(document["lanes"][arm], document["total_frames"], arm)
    if not primitive_only:
        validate_lane(document["skills"], document["total_frames"], "skill")


def published_composition(left, right):
    """Keep new release language consistent with the public dual_arm action.

    Old frozen composition() readers remain unchanged. The original source
    segments stay in original_lanes; only the new normalized projection is
    marked shared when both public roles are completely identical.
    """
    text, lanes, mode = composition(left, right)
    if (
        text
        and mode == "parallel_roles"
        and "dual_arm" in source_primitive_action(**lanes)
    ):
        for lane in lanes.values():
            lane["arguments"]["collaborate"] = True
        text, lanes, mode = composition(**lanes)
    return text, lanes, mode


def annotation_coverage(document, episode, allow_terminal_observation_omission=False):
    omitted = episode["num_frames"] - document["total_frames"]
    if document["frequency_hz"] != episode["fps"] or omitted not in (
        (0, 1) if allow_terminal_observation_omission else (0,)
    ):
        raise ValueError("annotation/source length or frequency mismatch")
    return omitted


def build(
    labels: Path,
    reference: Path | None,
    output: Path,
    workers: int = 4,
    whitelist: Path | None = None,
    *,
    primitive_only: bool = False,
    excluded_episodes=(),
    reject_invalid_primitives: bool = False,
    validation_samples: int | None = None,
    allow_terminal_observation_omission: bool = False,
    reject_invalid_episodes: bool = False,
    source: Path | None = None,
    rules: Path | None = None,
    jpeg_decoded_color_order: str | None = None,
    color_order_evidence: str | None = None,
):
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    if (reference is None) == (source is None):
        raise ValueError("choose exactly one frozen reference or native source")
    reference_rows = {}
    if reference is not None:
        task_manifest = json.loads((reference / "dataset_manifest.json").read_text())
        for name in ("episodes.jsonl", "split_assignments.jsonl"):
            if sha256(reference / name) != task_manifest["artifacts_sha256"][name]:
                raise ValueError(f"reference hash mismatch: {name}")
        reference_rows = {
            (r["task"], r["episode"]): r
            for r in map(
                json.loads, (reference / "episodes.jsonl").read_text().splitlines()
            )
        }
    elif (
        jpeg_decoded_color_order not in {"rgb", "bgr"}
        or not color_order_evidence
        or not color_order_evidence.strip()
    ):
        raise ValueError(
            "native construction requires explicit JPEG color convention and evidence"
        )
    rules = rules or ROOT / "data/datasets/robodojo_anno/HTMINE-manu 数据标注规范.md"
    if not rules.is_file():
        raise FileNotFoundError(rules)
    paths = sorted(labels.glob("*.annotation.json"))
    if not paths:
        raise ValueError("no annotations")
    source_count = len(paths)
    paths, omitted = select_annotations(paths, excluded_episodes)
    if reject_invalid_episodes:
        paths, structural_rejections = partition_valid_annotation_lanes(
            paths, primitive_only=primitive_only
        )
        omitted.extend(structural_rejections)
    if not paths:
        raise ValueError("no eligible annotations")
    output.mkdir(parents=True)
    (output / "annotations").mkdir()
    write_json(
        output / "source_selection.json",
        dict(
            source_count=source_count,
            included_count=len(paths),
            excluded=omitted,
            skill_validation="NOT_RUN_PRIMITIVE_ONLY" if primitive_only else "REQUIRED",
            invalid_episode_policy=(
                "QUARANTINE_WITH_REASON" if reject_invalid_episodes else "FAIL"
            ),
            invalid_primitive_policy=(
                "EXCLUDE_WITH_REASON" if reject_invalid_primitives else "FAIL"
            ),
            slot_authority=(
                "source_annotations" if whitelist is None else relative(whitelist)
            ),
        ),
    )
    allowed = parse_whitelist(whitelist) if whitelist else None
    issues = []
    if allowed:
        write_json(output / "slot_whitelist.json", allowed)
        copy_verified_file(whitelist, output / "slot_whitelist.md")
    documents = []
    jobs = []
    transformations = []
    coverage = []
    for p in paths:
        d, changes = normalize_source_annotation(json.loads(p.read_text()))
        transformations.extend(
            dict(change, annotation=relative(p), annotation_sha256=sha256(p))
            for change in changes
        )
        if source is None:
            e = deepcopy(reference_rows[(d["task"], d["episode"])])
        else:
            from train_wam.data.construction.robodojo_source import released_hash_split

            native = (
                source / d["task"] / "arx_x5/data" / f"episode_{d['episode']:07d}.hdf5"
            )
            e = audit_episode(
                (str(native), str(ROOT), jpeg_decoded_color_order, None, 1e-6)
            )
            if e["status"] != "PASS":
                raise ValueError(f'native source audit failed: {e["errors"]}')
            e["split"] = released_hash_split(d["task"], d["episode"])
        omitted_frames = annotation_coverage(d, e, allow_terminal_observation_omission)
        coverage.append(
            dict(
                task=d["task"],
                episode=d["episode"],
                annotation_frames=d["total_frames"],
                native_frames=e["num_frames"],
                omitted_terminal_observations=omitted_frames,
            )
        )
        validate_annotation_lanes(d, primitive_only=primitive_only)
        if changes:
            (output / "source_annotations").mkdir(exist_ok=True)
            copy_verified_file(p, output / "source_annotations" / p.name)
            write_json(output / "annotations" / p.name, d)
        else:
            copy_verified_file(p, output / "annotations" / p.name)
        documents.append((p, d, e))
        if allowed:
            issues.extend(
                i
                for i in slot_issues(d, allowed)
                if not primitive_only or i["kind"] == "Primitive"
            )
        color = e["camera_refs"]["external_rgb"]["decoded_color_order"]
        jobs.append((str(ROOT / e["source"]), str(ROOT), color, None, 1e-6))
    if validation_samples is not None:
        if validation_samples < len({d["task"] for _, d, _ in documents}):
            raise ValueError("validation sample budget must cover every task")
        # One complete eligible episode per task is held out before normalization.
        eligible = {}
        for _, d, e in documents:
            eligible.setdefault(d["task"], []).append(e)
        heldout = set()
        for task, rows in eligible.items():
            chosen = min(
                rows, key=lambda e: (e["split"] != "development", e["episode"])
            )
            heldout.add((task, chosen["episode"]))
        for _, d, e in documents:
            e["source_split"] = e["split"]
            e["split"] = (
                "development" if (d["task"], d["episode"]) in heldout else "train"
            )
    write_json(output / "annotation_transformations.json", transformations)
    write_json(
        output / "annotation_coverage.json",
        dict(
            allow_terminal_observation_omission=allow_terminal_observation_omission,
            policy="Preserve source intervals; no samples or normalization outside annotated compositions; never extend labels.",
            episodes=coverage,
        ),
    )
    audits = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for audit, (_, d, e) in zip(
            pool.map(audit_episode, jobs, chunksize=1), documents
        ):
            if (
                audit["status"] != "PASS"
                or audit["source_sha256"] != e["source_sha256"]
            ):
                raise ValueError(
                    f'source audit failed: {d["task"]}/{d["episode"]}: {audit["errors"]}'
                )
            audit["split"] = e["split"]
            audits.append(audit)
            print(f'audited {d["task"]}/{d["episode"]}', flush=True)
    write_jsonl(output / "source_audit.jsonl", audits)
    counts = Counter()
    excluded = Counter()
    conditions = set()
    compositions = []
    norm_rows = []
    episode_rows = []
    splits = (
        ("train", "development")
        if validation_samples is not None
        else ("train", "development", "confirmation")
    )
    index_files = {
        split: (output / f"{split}_index.jsonl").open("w") for split in splits
    }

    def line(stream, row):
        stream.write(
            json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            + "\n"
        )

    try:
        with (output / "samples.jsonl").open("w") as stream:
            for p, d, e in documents:
                task, episode = d["task"], d["episode"]
                split = e["split"]
                n = d["total_frames"]
                mask = np.zeros(e["num_frames"], dtype=bool)
                ep_id = f"robodojo/{task}/arx_x5/{episode}"
                episode_rows.append({k: v for k, v in e.items() if k != "instruction"})
                for c in annotation_segments(d):
                    errors = [
                        i
                        for i in issues
                        if i["task"] == task
                        and i["episode"] == episode
                        and i["kind"] == "Primitive"
                        and i["interval"][0] <= c["start"] <= i["interval"][1]
                    ]
                    try:
                        text, lanes, mode = published_composition(c["left"], c["right"])
                        if text:
                            source_primitive_action(lanes["left"], lanes["right"])
                    except ValueError as error:
                        if not allowed and not reject_invalid_primitives:
                            raise
                        text = None
                        lanes = {a: c[a] for a in ("left", "right")}
                        mode = "INVALID_ANNOTATION"
                        issue = dict(
                            task=task,
                            episode=episode,
                            kind="Primitive",
                            interval=[c["start"], c["end"]],
                            reason=str(error),
                        )
                        issues.append(issue)
                        errors.append(issue)
                    if errors:
                        text = None
                        mode = "SLOT_POLICY_REJECTED"
                    public = (
                        source_primitive_action(lanes["left"], lanes["right"])
                        if text
                        else {}
                    )
                    start, end = c["start"], c["end"]
                    valid_frames = max(0, min(end, n - 1) - start)
                    status = (
                        mode
                        if not text
                        else (
                            "NO_WITHIN_COMPONENT_TRANSITION"
                            if not valid_frames
                            else (
                                "BELOW_MIN_VALID_STEPS"
                                if valid_frames < MIN_VALID_STEPS
                                else "INCLUDED"
                            )
                        )
                    )
                    entry = dict(
                        task=task,
                        episode=episode,
                        split=split,
                        card=c["card"],
                        interval=[start, end],
                        source_segments={
                            a: [c[a]["start_frame"], c[a]["end_frame"]]
                            for a in ("left", "right")
                        },
                        original_lanes={a: c[a] for a in ("left", "right")},
                        normalized_lanes=lanes,
                        instruction=text,
                        mode=mode,
                        status=status,
                        primitive_action=public,
                        slot_issues=errors,
                        annotation=relative(output / "annotations" / p.name),
                        annotation_sha256=sha256(output / "annotations" / p.name),
                        source_annotation=relative(p),
                        source_annotation_sha256=sha256(p),
                    )
                    compositions.append(entry)
                    if status != "INCLUDED":
                        excluded[status] += 1
                        continue
                    conditions.add(text)
                    mask[start:end] = True
                    step = public
                    for frame in training_frames(start, end, n):
                        valid = min(32, end - frame, n - 1 - frame)
                        sample_id = f"robodojo__{task}__arx_x5__{episode}__f{frame}"
                        row = dict(
                            schema="robodojo-primitive-record",
                            schema_version="1.0",
                            sample_id=sample_id,
                            benchmark_origin="robodojo",
                            task=task,
                            episode=episode,
                            episode_id=ep_id,
                            global_lineage_id=ep_id,
                            split=split,
                            frame_index=frame,
                            card=c["card"],
                            composition_interval=[start, end],
                            wam_condition=text,
                            training_eligible=True,
                            model_visible=dict(
                                step=step,
                                rgb_refs=[
                                    e["camera_refs"][a]
                                    for a in (
                                        "external_rgb",
                                        "left_wrist_rgb",
                                        "right_wrist_rgb",
                                    )
                                ],
                                proprio_ref=dict(
                                    source=e["source"],
                                    dataset=STATE_DATASETS,
                                    frame=frame,
                                    shape=[14],
                                ),
                            ),
                            target=dict(
                                action_ref=dict(
                                    source=e["source"],
                                    dataset=ACTION_DATASETS,
                                    start=frame,
                                    valid_length=valid,
                                    horizon=32,
                                    dimension=14,
                                    index_semantics="native_action[t]=state[t+1]",
                                ),
                                prefix_valid_mask=[1] * valid + [0] * (32 - valid),
                            ),
                            provenance=dict(
                                source_hdf5=e["source"],
                                source_sha256=e["source_sha256"],
                                annotation_source=entry["annotation"],
                                annotation_sha256=entry["annotation_sha256"],
                                original_annotation_source=relative(p),
                                original_annotation_sha256=sha256(p),
                            ),
                        )
                        line(stream, row)
                        line(index_files[split], sample_index_record(row))
                        counts[split] += 1
                if split == "train" and mask.any():
                    with h5py.File(ROOT / e["source"], "r") as h:
                        norm_rows.append(
                            dict(
                                status="PASS",
                                split="train",
                                moments={
                                    "state": _moments(
                                        load_vectors(h, STATE_DATASETS)[mask]
                                    ),
                                    "action": _moments(
                                        load_vectors(h, ACTION_DATASETS)[mask]
                                    ),
                                },
                            )
                        )
    finally:
        for stream in index_files.values():
            stream.close()
    corpus_counts = dict(counts)
    if validation_samples is not None:
        candidates = [
            json.loads(line)
            for line in (output / "development_index.jsonl").read_text().splitlines()
        ]
        chosen = select_validation_windows(candidates, validation_samples)
        write_jsonl(output / "development_index.jsonl", chosen)
        counts["development"] = len(chosen)
        write_json(
            output / "validation_selection.json",
            dict(
                seed=20261031,
                selected_samples=len(chosen),
                candidate_samples=len(candidates),
                policy="task-balanced, composition-balanced deterministic sampling from one held-out episode per task",
                unused_heldout_windows="not scheduled; never moved into training",
                source_split_policy="explicit user-authorized two-way repartition; original split retained in episodes.source_split",
                tasks=sorted({r["task"] for r in chosen}),
            ),
        )
    if not counts["train"] or not counts["development"]:
        raise ValueError("empty training/development split")
    normalization = {
        key: {"default": combine_moments(norm_rows, key, 1e-6)}
        for key in ("state", "action")
    }
    normalization["_meta"] = dict(
        schema="robodojo-primitive-normalization/v1",
        mode="z-score",
        split="train",
        weighting="each included original frame once; no overlapping-window or padded-row weighting",
        clip=[-5, 5],
        eps=1e-8,
        gripper="previous normalized command; not measured aperture",
    )
    write_json(output / "normalization.json", normalization)
    write_jsonl(output / "episodes.jsonl", episode_rows)
    write_jsonl(output / "compositions.jsonl", compositions)
    write_jsonl(
        output / "split_assignments.jsonl",
        [
            dict(
                episode_id=e["episode_id"],
                task=e["task"],
                episode=e["episode"],
                split=e["split"],
            )
            for _, _, e in documents
        ],
    )
    copy_verified_file(
        output / "development_index.jsonl", output / "validation_index.jsonl"
    )
    copy_verified_file(
        ROOT / "train_wam/data/instruction_templates.md",
        output / "instruction_templates.md",
    )
    copy_verified_file(rules, output / "annotation_rules.md")
    report = dict(
        status="PASS",
        annotations=len(documents),
        tasks=len({d["task"] for _, d, _ in documents}),
        source_checks="all selected HDF5 rehashed and native state/action/camera/frequency audited",
        source_annotations=source_count,
        excluded_source_episodes=omitted,
        primitive_only=primitive_only,
        compositions=len(compositions),
        included_compositions=sum(c["status"] == "INCLUDED" for c in compositions),
        excluded_compositions=dict(excluded),
        samples=dict(counts),
        conditions=len(conditions),
        normalization_rows=normalization["state"]["default"]["count"],
        physical_boundaries="SOURCE_ANNOTATIONS_NOT_INDEPENDENTLY_VERIFIED",
        human_review="NOT_RUN",
    )
    report["slot_issue_count"] = len(issues)
    write_json(
        output / "slot_validation.json",
        dict(
            status="PASS_WITH_EXCLUSIONS" if issues else "PASS",
            issues=issues,
            policy="reject compositions with invalid Primitive slots; Skill-only issues are review metadata",
        ),
    )
    write_json(output / "audit_report.json", report)
    write_json(
        output / "ontology_contract.json",
        dict(
            schema="robodojo-source-primitive-ontology/v1",
            semantic_scope="source annotation labels; not a replacement for current AWAM runtime ontology",
            primitives={
                name: dict(
                    required_slots=slots,
                    optional_slots=[],
                    collaborate="annotation-only boolean consumed into both",
                )
                for name, slots in REQUIRED.items()
            },
            context_labels=sorted(QUIET),
            roles={"Insert": {"object": "manipulated object", "target": "receptacle"}},
            boundary_evidence="source annotations; not independently physically verified",
        ),
    )
    (output / "README.md").write_text(
        "# RoboDojo Primitive dataset\n\n"
        + f"{report['tasks']} tasks; {len(documents)} annotated episodes; {sum(counts.values())} samples.\n\n"
        + f"Scheduled split counts: {dict(counts)}. "
        + (
            "Two-way episode-isolated split; validation_selection.json records the fixed sample selection.\n\n"
            if validation_samples is not None
            else "Frozen reference splits or deterministic native episode splits.\n\n"
        )
        + "Native 25 Hz action[t]=state[t+1], 32x14 bimanual targets masked at current component end; "
        + "native RoboDojo task camera processing; train-only normalization over included rows once.\n\n"
        + "Reset contributes no instruction clause and does not exclude an active opposite arm; full bimanual action targets remain intact.\n\n"
        + "Publication does not authorize training. Physical boundaries and human visual review remain unverified. "
        + "See dataset_manifest.json, audit_report.json, compositions.jsonl and frozen instruction_templates.md.\n"
    )
    from train_wam.data.physical_head import build_targets

    physical_head = build_targets(output)
    manifest = dict(
        dataset_components=["wam", "physical_head"],
        publication_scope="WAM+PhysicalHead",
        physical_head=physical_head,
        schema=SCHEMA,
        status="PASS",
        publication_status="PUBLISHED_DATA",
        training_authorized=False,
        annotation_source=relative(labels),
        annotation_transformations="annotation_transformations.json",
        primitive_action_contract="robodojo-planner-action/v1",
        slot_whitelist_source=relative(whitelist) if whitelist else None,
        benchmark_origins=["robodojo"],
        tasks=report["tasks"],
        episodes=len(documents),
        split_counts=dict(counts),
        samples="samples.jsonl",
        normalization="normalization.json",
        indices={s: f"{s}_index.jsonl" for s in index_files},
        corpus_split_counts=corpus_counts,
        validation_samples=validation_samples,
        condition_cache="text_cache",
        text_cache_status="NOT_RUN",
        template_contract="robodojo-natural-language-templates/v1",
        reset_policy="omit_reset_clause_without_excluding_other_arm_operation; retain_full_bimanual_targets",
        action_contract=dict(
            min_valid_steps=MIN_VALID_STEPS,
            shape=[32, 14],
            frequency_hz=25,
            index_semantics="native_action[t]=state[t+1]",
            valid_length="min(32, composition_end-frame, num_frames-1-frame)",
            padding="repeat final valid action; masked",
            order=["left6", "left_gripper", "right6", "right_gripper"],
        ),
        image_contract=dict(
            layout="head_above_left_and_right_wrist",
            processor="awam.execution.observation.compose_robodojo_cameras",
            time_offsets=list(range(0, 33, 4)),
            padding="repeat component final observation; masked",
        ),
        reference_datasets=(
            {relative(reference): sha256(reference / "dataset_manifest.json")}
            if reference is not None
            else {}
        ),
        source_color_order_evidence=color_order_evidence,
        source_code_sha256=sha256(Path(__file__)),
        release_gates=dict(
            structure="PASS",
            native_source="PASS",
            split_lineage="PASS",
            normalization="PASS",
            text_cache="NOT_RUN",
            reader_smoke="NOT_RUN",
            model_input_review="NOT_RUN",
            human_review="NOT_RUN",
            physical_head_supervision="PASS_ANNOTATION_DERIVED",
        ),
        artifacts_sha256={
            relative(p, output): sha256(p)
            for p in sorted(output.rglob("*"))
            if p.is_file()
        },
    )
    write_json(output / "dataset_manifest.json", manifest)
    return manifest
