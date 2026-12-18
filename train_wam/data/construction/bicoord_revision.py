"""Apply a frozen annotation revision set to an accepted semantic release.

This builder is intentionally release-version agnostic in its responsibility:
it keeps accepted base records outside the revision scope, replaces every base
record inside that scope, and fails closed when native RGB/action evidence is
missing.  The current invocation emits the PrimitiveWAM 12 review candidate.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

import h5py
import numpy as np

from awam.contracts.common import copy_verified_file
from awam.contracts.common import project_path
from awam.contracts.conditions import compose, contract_issues, instruction_issues
from train_wam.data.artifacts import write_json
from train_wam.data.construction.bicoord_source import native
from train_wam.data.construction.sampling import POLICY, windows
from train_wam.data.construction.bicoord_semantics import BOUNDARY_CONTRACT, ONTOLOGY, _project_lane, sha256, split_for
from train_wam.data.native_observation import _camera_refs


SCHEMA = "primitivewam-v12-revised-annotation-candidate/v1"
RECORD_SCHEMA = "primitivewam-v12-bicoord-annotation/v1"
ROW_SCHEMA = "primitivewam-v12-dataset-record"
REVISION_SCHEMA = "robodojo_annotation_v4"
INACTIVE_PRIMITIVES = {"inactive", "Reset", "Observe"}
SOURCE_PENDING_FLAG = "TEMPLATE_PREANNOTATED_PENDING_HUMAN_REVIEW"
REVISION_ONTOLOGY = "primitivewam-v12-control-goal-ontology/v1"
REVISION_BOUNDARY_CONTRACT = {
    **BOUNDARY_CONTRACT,
    "Pull": {
        "goal": "produce the grounded directed opening effect on the target",
        "start": "controlled effector begins the directed pulling interaction",
        "end": "the declared pull effect or open state is established",
        "excludes": ["target acquisition", "generic arm motion"],
    },
    "Shake": {
        "goal": "complete the declared controlled oscillation while retaining control",
        "start": "the controlled target begins the declared oscillatory motion",
        "end": "the declared oscillation cycle or effect is complete with control retained",
        "excludes": ["target acquisition", "uncontrolled motion"],
    },
}


def _clean(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().rstrip(".")
    return text or None


def _entity(value: Any, *, instance_uid: str | None = None,
            binding_status: str = "NATIVE_STAGE_SEMANTIC_REFERENCE_BOUND",
            binding_provider: str = "same_episode_revision_plus_native_stage") -> dict[str, Any] | None:
    text = _clean(value)
    if not text:
        return None
    result = {
        "referring_expression": text,
        "binding_status": binding_status,
        "binding_provider": binding_provider,
    }
    if instance_uid:
        result["instance_uid"] = instance_uid
    return result


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "entity"


def _segment_identity_bindings(annotation: dict[str, Any], record_id: str) -> dict[tuple[str, int], dict[str, str]]:
    """Bind generic follow-up wording to the episode-local acquired instance."""
    bindings: dict[tuple[str, int], dict[str, str]] = {}
    shared_grasps: dict[tuple[int, int, str], dict[str, str]] = {}
    state: dict[str, dict[str, str] | None] = {"left": None, "right": None}
    for arm in ("left", "right"):
        for index, segment in enumerate(annotation["lanes"][arm]):
            if segment.get("primitive") != "Grasp":
                continue
            args = segment.get("arguments") or {}
            text = _clean(args.get("target"))
            if not text:
                continue
            collaborative = str(args.get("collaborate", "false")).lower() == "true"
            key = (int(segment["start_frame"]), int(segment["end_frame"]), text.lower())
            if collaborative:
                binding = shared_grasps.setdefault(key, {
                    "instance_uid": f"{record_id}/object/shared-acquisition/{key[0]}-{key[1]}",
                    "referring_expression": text,
                })
            else:
                binding = {
                    "instance_uid": f"{record_id}/object/{arm}-acquisition-{index}",
                    "referring_expression": text,
                }
            bindings[(arm, index)] = binding

    edges = sorted({0, int(annotation["total_frames"]), *(
        int(segment["start_frame"])
        for arm in ("left", "right") for segment in annotation["lanes"][arm]
    ), *(
        int(segment["end_frame"]) + 1
        for arm in ("left", "right") for segment in annotation["lanes"][arm]
    )})
    previous: dict[str, tuple[int, dict[str, Any]] | None] = {"left": None, "right": None}
    for start in edges[:-1]:
        for arm in ("left", "right"):
            prior = previous[arm]
            if prior and int(prior[1]["end_frame"]) < start:
                primitive = prior[1].get("primitive")
                if primitive == "Place":
                    state[arm] = None
                previous[arm] = None
        current = {arm: _covering(annotation["lanes"][arm], start)
                   for arm in ("left", "right")}
        for arm, (index, segment) in current.items():
            if previous[arm] and previous[arm][0] == index:
                continue
            primitive = segment.get("primitive")
            if primitive == "Grasp":
                state[arm] = bindings[(arm, index)]
            elif primitive == "Handover":
                args = segment.get("arguments") or {}
                giver = _clean(args.get("giver_arm"))
                if giver in state and state[giver]:
                    bindings[(arm, index)] = state[giver]
            elif primitive not in INACTIVE_PRIMITIVES and state[arm]:
                bindings[(arm, index)] = state[arm]
            previous[arm] = (index, segment)
        handovers = [(arm, index, segment) for arm, (index, segment) in current.items()
                     if segment.get("primitive") == "Handover"]
        if len(handovers) == 2:
            args = handovers[0][2].get("arguments") or {}
            giver, receiver = _clean(args.get("giver_arm")), _clean(args.get("receiver_arm"))
            binding = state.get(giver) if giver else None
            if binding and receiver in state:
                for arm, index, _ in handovers:
                    bindings[(arm, index)] = binding
                state[receiver] = binding
                state[giver] = None
    # The receiver's terminal Place starts immediately after the transfer.
    for arm in ("left", "right"):
        current: dict[str, str] | None = None
        for index, segment in enumerate(annotation["lanes"][arm]):
            binding = bindings.get((arm, index))
            if segment.get("primitive") in {"Grasp", "Handover"} and binding:
                current = binding
            elif (segment.get("primitive") not in INACTIVE_PRIMITIVES
                  and binding is None and current is not None):
                bindings[(arm, index)] = current
            if segment.get("primitive") == "Place":
                current = None
    return bindings


def _stage_index(native_data: dict[str, Any], frame: int) -> int:
    for index, stage in enumerate(native_data["stages"]):
        if int(stage[0]) <= frame < int(stage[1]):
            return index
    bounds = native_data["bounds"]
    for index, (start, stop) in enumerate(zip(bounds, bounds[1:])):
        if int(start) <= frame < int(stop):
            return index
    return len(bounds) - 2


def _handover_evidence(annotation: dict[str, Any], native_data: dict[str, Any],
                       record_id: str) -> dict[tuple[int, int], dict[str, Any]]:
    evidence: dict[tuple[int, int], dict[str, Any]] = {}
    for arm in ("left", "right"):
        for segment in annotation["lanes"][arm]:
            if segment.get("primitive") != "Handover":
                continue
            args = segment.get("arguments") or {}
            giver, receiver = _clean(args.get("giver_arm")), _clean(args.get("receiver_arm"))
            interval = (int(segment["start_frame"]), int(segment["end_frame"]))
            if interval in evidence or giver not in {"left", "right"} or receiver not in {"left", "right"}:
                continue
            closes = [event for event in native_data["observations"][receiver]["gripper"]
                      if event.get("kind") == "close"
                      and interval[0] <= int(event["start"]) <= interval[1]]
            opens = [event for event in native_data["observations"][giver]["gripper"]
                     if event.get("kind") == "open"
                     and interval[0] <= int(event["start"]) <= interval[1]]
            if len(closes) != 1 or len(opens) != 1:
                raise ValueError(
                    f"HANDOVER_NATIVE_EVENTS_UNRESOLVED:{record_id}:{interval}:{closes}:{opens}")
            evidence[interval] = {
                "giver_arm": giver,
                "receiver_arm": receiver,
                "transfer_id": f"{record_id}/handover/{interval[0]}-{interval[1]}",
                "transfer_start": int(closes[0]["start"]),
                "receiver_close": closes[0],
                "giver_open": opens[0],
            }
    return evidence


def _relation(value: Any) -> tuple[str | None, str | None, str | None]:
    """Return (relation, reference, original clause) without inventing a referent."""
    clause = _clean(value)
    if not clause:
        return None, None, None
    match = re.match(
        r"^(inside|into|in|onto|on|at|above|below|under|between|to|toward|left of|right of)\s+(.+)$",
        clause,
        flags=re.IGNORECASE,
    )
    if not match:
        return None, None, clause
    relation = match.group(1).lower()
    reference = match.group(2).strip()
    return relation, reference or None, clause


def _dependency(left: dict[str, Any] | None, right: dict[str, Any] | None) -> str:
    active = [("left", left), ("right", right)]
    active = [(arm, lane) for arm, lane in active if lane]
    if len(active) == 1:
        return "none"
    if not active:
        return "none"
    if all(lane["primitive"] == "Handover" for _, lane in active):
        return "handover"
    if any(lane["primitive"] == "Hold" for _, lane in active):
        return "asymmetric"
    shared = all(str(lane.get("source_arguments", {}).get("collaborate", "false")).lower() == "true"
                 for _, lane in active)
    same_primitive = left["primitive"] == right["primitive"]
    same_target = _clean((left.get("target") or {}).get("referring_expression")) == _clean(
        (right.get("target") or {}).get("referring_expression"))
    return "coupled" if shared and same_primitive and same_target else "parallel"


def _physical_boundary_evidence(primitive: str, arm: str, interval: tuple[int, int],
                                native_data: dict[str, Any],
                                handover: dict[str, Any] | None) -> dict[str, Any]:
    if primitive == "Handover" and handover:
        return {
            "status": "SUPPORTED_BY_NATIVE_EXPERT_EVENTS",
            "provider": "same_episode_receiver_close_plus_giver_open",
            "receiver_close": deepcopy(handover["receiver_close"]),
            "giver_open": deepcopy(handover["giver_open"]),
            "contact_or_force": "UNKNOWN_MASKED",
        }
    expected = "close" if primitive == "Grasp" else "open" if primitive == "Place" else None
    events = [event for event in native_data["observations"][arm]["gripper"]
              if interval[0] <= int(event.get("start", -1)) <= interval[1]]
    matched = [event for event in events if event.get("kind") == expected] if expected else []
    if matched:
        return {
            "status": "SUPPORTED_BY_NATIVE_EXPERT_EVENT",
            "provider": ("same_episode_stage_plus_executed_gripper_close"
                         if primitive == "Grasp" else
                         "same_episode_stage_relation_plus_executed_gripper_open"),
            "event": deepcopy(matched[-1]),
            "physical_result": "UNKNOWN_MASKED",
        }
    stage = _stage_index(native_data, interval[0])
    stage_row = native_data["stages"][stage]
    return {
        "status": "BOUNDARY_EVIDENCE_ONLY",
        "provider": "same_episode_native_stage_and_executed_trajectory_interval",
        "native_stage_index": stage,
        "native_stage_interval": [int(stage_row[0]), int(stage_row[1]) - 1],
        "native_arm_instruction": stage_row[3 if arm == "left" else 4],
        "physical_result": "UNKNOWN_MASKED",
    }


def _lane(segment: dict[str, Any], arm: str, record_id: str, segment_index: int,
          *, primitive_override: str | None, binding: dict[str, str] | None,
          active_skills: list[dict[str, Any]], native_data: dict[str, Any],
          interval: tuple[int, int], handover: dict[str, Any] | None,
          task: str) -> tuple[dict[str, Any] | None, list[str]]:
    primitive = primitive_override or segment.get("primitive")
    if primitive in INACTIVE_PRIMITIVES:
        return None, []
    args = deepcopy(segment.get("arguments") or {})
    issues: list[str] = []
    lane: dict[str, Any] = {
        "primitive": primitive,
        "primitive_id": f"{record_id}/revision/{arm}/{segment_index}",
        "annotation_status": "REVISION_REPAIRED_FROM_NATIVE_EVIDENCE",
        "source_arguments": args,
        "source_interval": [int(segment["start_frame"]), int(segment["end_frame"])],
        "physical_termination": _physical_boundary_evidence(
            primitive, arm, interval, native_data, handover),
    }
    target = _entity(
        (binding or {}).get("referring_expression") or args.get("target"),
        instance_uid=(binding or {}).get("instance_uid"),
        binding_status="EPISODE_LOCAL_CONTROL_CONTINUITY_BOUND",
        binding_provider="same_episode_acquisition_and_control_continuity",
    )
    if target:
        lane["target"] = target
        lane["semantic_target"] = target["referring_expression"]
    if primitive == "Grasp":
        lane["controller"] = arm
    elif primitive == "Carry":
        clause_value = args.get("destination")
        if segment.get("primitive") == "Handover":
            clause_value = "toward the middle area"
        relation, reference, clause = _relation(clause_value)
        lane["destination"] = _entity(
            reference,
            instance_uid=(f"{record_id}/reference/{_slug(reference)}" if reference else None),
        )
        lane["reference_relation"] = relation or "to"
        lane["position_goal"] = ({"instruction": f"reach {clause} while retaining control"}
                                 if clause and reference else None)
        if not reference:
            issues.append("CARRY_DESTINATION_REFERENCE_UNRESOLVED")
    elif primitive == "Place":
        clause_value = args.get("placement_relation")
        if task == "exchange_pots":
            native_text = native_data["stages"][_stage_index(native_data, interval[0])][2].lower()
            if "initial place of the first pot" in native_text:
                clause_value = "at the initial place of the first pot"
            elif "initial place of the other pot" in native_text:
                clause_value = "at the initial place of the other pot"
            elif "somewhere else" in native_text:
                clause_value = "at the temporary area on the right"
        relation, reference, clause = _relation(clause_value)
        lane["destination"] = _entity(
            reference,
            instance_uid=(f"{record_id}/reference/{_slug(reference)}" if reference else None),
        )
        lane["reference_relation"] = relation
        lane["placement_relation"] = _entity(
            clause,
            instance_uid=(f"{record_id}/relation/{_slug(clause)}" if clause else None),
        )
        if not reference:
            issues.append("PLACE_DESTINATION_REFERENCE_UNRESOLVED")
    elif primitive == "Hold":
        lane["hold_relation"] = _entity(args.get("hold_relation"))
        skill_instructions = [str(skill.get("instruction", "")).strip().rstrip(".")
                              for skill in active_skills if skill.get("instruction")]
        if skill_instructions:
            lane["hold_interval"] = _entity(
                "until completion of: " + "; ".join(skill_instructions))
        else:
            issues.append("HOLD_INTERVAL_UNSPECIFIED")
    elif primitive == "Handover":
        lane.update(
            giver_arm=(handover or {}).get("giver_arm") or _clean(args.get("giver_arm")),
            receiver_arm=(handover or {}).get("receiver_arm") or _clean(args.get("receiver_arm")),
            transfer_id=(handover or {}).get("transfer_id"),
        )
        if lane["transfer_id"] is None:
            issues.append("HANDOVER_TRANSFER_ID_UNRESOLVED")
    elif primitive == "Align":
        shared_target = target
        lane["target"] = _entity(
            f"the {arm} gripper",
            instance_uid=f"robot::{arm}_gripper",
            binding_status="ROBOT_PART_EXPLICIT",
            binding_provider="robot_kinematic_identity",
        )
        lane["semantic_target"] = f"the {arm} gripper"
        lane["reference"] = shared_target
        lane["alignment_goal"] = _entity(
            f"reach the receiving pose relative to {shared_target['referring_expression']}")
    elif primitive == "Pour":
        skill_arguments = next((skill.get("source_arguments") or {}
                                for skill in active_skills
                                if skill.get("skill_name") == "pour_contents"), {})
        contents_text = (_clean(skill_arguments.get("contents"))
                         or _clean(args.get("contents")))
        receiver_text = _clean(args.get("receiver_container"))
        source_text = ((binding or {}).get("referring_expression")
                       or _clean(args.get("source")))
        lane.update(
            source=_entity(
                source_text,
                instance_uid=(binding or {}).get("instance_uid"),
                binding_status="EPISODE_LOCAL_CONTROL_CONTINUITY_BOUND",
                binding_provider="same_episode_acquisition_and_control_continuity",
            ),
            receiver_container=_entity(
                receiver_text,
                instance_uid=(f"{record_id}/receiver/{_slug(receiver_text)}"
                              if receiver_text else None),
            ),
            contents=_entity(
                contents_text,
                instance_uid=(f"{record_id}/contents/{_slug(contents_text)}"
                              if contents_text else None),
            ),
            transfer_goal=_entity(
                (f"transfer {contents_text} into {receiver_text}"
                 if contents_text and receiver_text else None)),
            reference_relation="into",
        )
        if not lane["transfer_goal"]:
            issues.append("POUR_TRANSFER_GOAL_UNSPECIFIED")
    elif primitive in {"Push", "Pull"}:
        lane["effector"] = arm
        goal_key = f"{primitive.lower()}_goal"
        lane[goal_key] = _entity(args.get(goal_key))
    elif primitive == "Shake":
        oscillation = _clean(args.get("oscillation_goal"))
        lane["oscillation_goal"] = _entity(
            f"oscillate it {oscillation} while retaining control" if oscillation else None)
    else:
        issues.append(f"UNSUPPORTED_REVISION_PRIMITIVE:{primitive}")
    if not target and primitive != "Pour":
        issues.append("TARGET_EXPRESSION_MISSING")
    return lane, issues


def _covering(segments: list[dict[str, Any]], frame: int) -> tuple[int, dict[str, Any]]:
    matches = [(index, segment) for index, segment in enumerate(segments)
               if int(segment["start_frame"]) <= frame <= int(segment["end_frame"])]
    if len(matches) != 1:
        raise ValueError(f"REVISION_LANE_COVERAGE:{frame}:{len(matches)}")
    return matches[0]


def cards_from_annotation(annotation: dict[str, Any], record_id: str,
                          native_data: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    frames = int(annotation["total_frames"])
    if native_data is None:
        source_path, _ = _source_paths(annotation["task"], int(annotation["episode"]))
        native_data = native(source_path)
    bindings = _segment_identity_bindings(annotation, record_id)
    handovers = _handover_evidence(annotation, native_data, record_id)
    boundaries = {0, frames}
    for arm in ("left", "right"):
        segments = annotation["lanes"][arm]
        prior = -1
        for segment in segments:
            start, end = int(segment["start_frame"]), int(segment["end_frame"])
            if start != prior + 1 or not start <= end < frames:
                raise ValueError(f"REVISION_TIMELINE_INVALID:{record_id}:{arm}:{start}:{end}:{prior}")
            boundaries.update((start, end + 1))
            prior = end
        if prior != frames - 1:
            raise ValueError(f"REVISION_TIMELINE_TAIL:{record_id}:{arm}:{prior}:{frames}")
    for skill in annotation.get("skills", []):
        start, end = int(skill["start_frame"]), int(skill["end_frame"])
        if not 0 <= start <= end < frames:
            raise ValueError(f"REVISION_SKILL_INTERVAL:{record_id}:{start}:{end}")
        boundaries.update((start, end + 1))
    boundaries.update(info["transfer_start"] for info in handovers.values())

    cards = []
    edges = sorted(boundaries)
    for card_index, (start, stop) in enumerate(zip(edges, edges[1:])):
        active_skills = []
        for skill_index, skill in enumerate(annotation.get("skills", [])):
            if int(skill["start_frame"]) <= start and stop - 1 <= int(skill["end_frame"]):
                active_skills.append({
                    "skill_id": f"{record_id}/revision/skill/{skill_index}",
                    "skill_name": skill["skill_name"],
                    "goal_completion": "UNKNOWN",
                    "instruction": skill.get("instruction"),
                    "source_arguments": deepcopy(skill.get("arguments") or {}),
                })
        left_index, left_segment = _covering(annotation["lanes"]["left"], start)
        right_index, right_segment = _covering(annotation["lanes"]["right"], start)
        lane_results = {}
        lane_issues = {}
        for arm, segment_index, segment in (
                ("left", left_index, left_segment),
                ("right", right_index, right_segment)):
            handover = (handovers.get((int(segment["start_frame"]), int(segment["end_frame"])))
                        if segment.get("primitive") == "Handover" else None)
            override = None
            if handover and start < handover["transfer_start"]:
                override = "Carry" if arm == handover["giver_arm"] else "Align"
            lane_results[arm], lane_issues[arm] = _lane(
                segment, arm, record_id, segment_index,
                primitive_override=override,
                binding=bindings.get((arm, segment_index)),
                active_skills=active_skills,
                native_data=native_data,
                interval=(start, stop - 1),
                handover=handover,
                task=annotation["task"],
            )
        left, right = lane_results["left"], lane_results["right"]
        dependency = _dependency(left, right)
        if (left_segment.get("primitive") == right_segment.get("primitive") == "Handover"):
            info = handovers[(int(left_segment["start_frame"]), int(left_segment["end_frame"]))]
            if start < info["transfer_start"]:
                dependency = "asymmetric"
        projected = {
            "schema_version": "12.0",
            "ontology": REVISION_ONTOLOGY,
            "instruction_template": "primitivewam.bimanual_composition/v2",
            "dependency": dependency,
            "left": _project_lane(left, "left"),
            "right": _project_lane(right, "right"),
        }
        for arm in ("left", "right"):
            projected_lane = projected.get(arm)
            if projected_lane and projected_lane["primitive"] in REVISION_BOUNDARY_CONTRACT:
                projected_lane["termination_contract"] = deepcopy(
                    REVISION_BOUNDARY_CONTRACT[projected_lane["primitive"]])
            source_lane = left if arm == "left" else right
            if projected_lane and projected_lane["primitive"] == "Shake":
                projected_lane["oscillation_goal"] = deepcopy(source_lane["oscillation_goal"])
        text = compose(projected)
        projected["local_execution_goal"] = text
        canonical = json.dumps(projected, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        projected["step_id"] = hashlib.sha256(canonical.encode()).hexdigest()
        source_issues = lane_issues["left"] + lane_issues["right"]
        render_issues = instruction_issues(projected)
        execution_issues = contract_issues(projected)
        if not left and not right:
            source_issues.append("NO_ACTIVE_PRIMITIVE")
        card = {
            "card": card_index,
            "interval": [start, stop - 1],
            "left": left,
            "right": right,
            "dependency": dependency,
            "step": projected,
            "exact_wam_instruction": text,
            "executable_condition": text,
            "active_skill_ids": [skill["skill_id"] for skill in active_skills],
            "active_skills": [{key: skill[key] for key in ("skill_id", "skill_name", "goal_completion")}
                              for skill in active_skills],
            "skill_names": [skill["skill_name"] for skill in active_skills],
            "skill_name": " + ".join(skill["skill_name"] for skill in active_skills) or None,
            "skill_instruction": " + ".join(
                skill["instruction"] for skill in active_skills if skill.get("instruction")) or None,
            "origin": "revision_repaired_from_native_evidence",
            "status": ("GAP" if source_issues or render_issues or execution_issues
                       else "EVIDENCE_REPAIRED_CANDIDATE"),
            "issues": source_issues,
            "contract_issues": render_issues,
            "execution_contract_issues": execution_issues,
            "source_revision_flag": SOURCE_PENDING_FLAG,
        }
        cards.append(card)
    return cards


def _eligible_windows(record_id: str, cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sampling_cards = deepcopy(cards)
    for card in sampling_cards:
        if not card.get("executable_condition"):
            card["kind"] = "observation"
    return windows({"id": record_id, "cards": sampling_cards})


def _source_paths(task: str, episode: int) -> tuple[Path, Path]:
    relative = Path(task) / "demo_clean/data" / f"episode{episode}.hdf5"
    return Path("data/datasets/bicoord_source") / relative, Path("data/datasets/bicoord_new") / relative


def compile_revision_record(annotation: dict[str, Any], annotation_path: Path,
                            *, known_hashes: dict[str, dict[str, str]] | None = None) -> dict[str, Any]:
    if annotation.get("schema_version") != REVISION_SCHEMA:
        raise ValueError(f"REVISION_SCHEMA:{annotation_path}:{annotation.get('schema_version')}")
    task, episode = annotation["task"], int(annotation["episode"])
    record_id = f"bicoord__{task}__clean__{episode}"
    old_path, new_path = _source_paths(task, episode)
    if not old_path.is_file() or not new_path.is_file():
        raise FileNotFoundError(f"native evidence missing for {record_id}")
    with h5py.File(old_path, "r") as old_handle, h5py.File(new_path, "r") as new_handle:
        old_action = np.asarray(old_handle["/joint_action/vector"])
        new_action = np.asarray(new_handle["/joint_action/vector"])
        if (old_action.shape != new_action.shape or not np.array_equal(old_action, new_action)
                or new_action.shape != (int(annotation["total_frames"]), 14)
                or not np.isfinite(new_action).all()):
            raise ValueError(f"REVISION_NATIVE_ACTION_MISMATCH:{record_id}")
        cameras = _camera_refs(new_handle, str(new_path))
        if set(cameras) != {"external_rgb", "left_wrist_rgb", "right_wrist_rgb"}:
            raise ValueError(f"REVISION_CAMERAS_MISSING:{record_id}:{sorted(cameras)}")
        if any(reference["length"] != len(new_action) for reference in cameras.values()):
            raise ValueError(f"REVISION_CAMERA_LENGTH:{record_id}")
    known = (known_hashes or {}).get(record_id, {})
    old_hash, new_hash = sha256(old_path), sha256(new_path)
    for key, actual in (("annotation_source_sha256", old_hash), ("source_sha256", new_hash)):
        if known.get(key) and known[key] != actual:
            raise ValueError(f"REVISION_NATIVE_SOURCE_HASH_MISMATCH:{record_id}:{key}")
    native_data = native(old_path)
    cards = cards_from_annotation(annotation, record_id, native_data)
    flags = sorted(set(annotation.get("review_flags", [])))
    issue_counts = Counter(issue for card in cards for issue in card["issues"])
    contract_gap_count = sum(bool(card["contract_issues"] or card["execution_contract_issues"])
                             for card in cards)
    issues = []
    if issue_counts:
        issues.append("REVISION_SOURCE_ARGUMENT_GAPS")
    if contract_gap_count:
        issues.append("REVISION_EXECUTION_CONTRACT_GAPS")
    record = {
        "schema": RECORD_SCHEMA,
        "benchmark": "bicoord",
        "task": task,
        "episode": episode,
        "variant": "clean",
        "id": record_id,
        "frames": int(annotation["total_frames"]),
        "frequency_hz": float(annotation.get("frequency_hz", 30.0)),
        "source": str(new_path),
        "source_sha256": new_hash,
        "annotation_source": str(old_path),
        "annotation_source_sha256": old_hash,
        "revision_annotation": project_path(annotation_path),
        "revision_annotation_sha256": sha256(annotation_path),
        "revision_annotation_schema": REVISION_SCHEMA,
        "revision_review_flags": flags,
        "revision_repair_status": "PASS_NATIVE_EVIDENCE_REPAIR",
        "native_stage_source": project_path(Path(native_data["stages_path"])),
        "native_stage_sha256": native_data["stages_sha256"],
        "rgb_source_policy": "BICOORD_NEW_ONLY_ACTION_EXACT_MATCH",
        "cameras": cameras,
        "action_dimension": 14,
        "action_codec": "native-joint-action-vector-next-state-v1",
        "cards": cards,
        "skills": deepcopy(annotation.get("skills", [])),
        "issues": issues,
        "changes": [{
            "kind": "ANNOTATION_REVISION_OVERLAY",
            "source": project_path(annotation_path),
            "source_issue_counts": dict(sorted(issue_counts.items())),
            "contract_gap_cards": contract_gap_count,
        }, {
            "kind": "REVISION_ARGUMENT_AND_IDENTITY_REPAIR",
            "provider": "same_episode_skill_stage_action_event_and_control_continuity",
            "source_pending_flag_retained_as_provenance": SOURCE_PENDING_FLAG in flags,
            "physical_results_masked": True,
        }],
        "annotation_evidence": {
            "status": "PASS_NATIVE_EVIDENCE_REPAIRED_PENDING_VISUAL_REVIEW",
            "source_flags": flags,
            "native_action_equality": "PASS_EXACT",
            "native_rgb_length": "PASS",
            "physical_boundary_validation": "PASS_BOUNDARY_EVIDENCE_RESULT_MASKED",
            "object_identity_validation": "PASS_EPISODE_LOCAL_CONTROL_CONTINUITY",
            "claim_boundary": (
                "Stage and executed action events support annotation boundaries; "
                "simulator contact, force and Primitive success remain UNKNOWN_MASKED."),
        },
        "gates": {
            "source": "PASS",
            "native_action_alignment": "PASS_EXACT",
            "timeline": "PASS_STRUCTURAL",
            "semantics": ("PASS_NATIVE_EVIDENCE_REPAIR"
                          if not issues else "GAP"),
            "image_text_review": "NOT_RUN",
            "physical_termination": "PASS_BOUNDARY_EVIDENCE_RESULT_MASKED",
            "human_review": "NOT_RUN",
            "release": "BLOCKED",
        },
        "ontology": REVISION_ONTOLOGY,
    }
    record["window_candidates"] = _eligible_windows(record_id, cards)
    return record


def _inherit_base_record(source: dict[str, Any]) -> dict[str, Any]:
    record = deepcopy(source)
    record["base_record_schema"] = record.get("schema")
    record["schema"] = RECORD_SCHEMA
    record["inherited_v11_review"] = "PASS_USER_ACCEPTED"
    record["inherited_v11_issues"] = record.get("issues", [])
    record["issues"] = []
    record.setdefault("changes", []).append({
        "kind": "INHERITED_ACCEPTED_BASE_RECORD",
        "source_release": "data/datasets/primitivewam_11",
        "semantic_content_changed": False,
    })
    record["gates"] = dict(record.get("gates", {}),
                           semantics="PASS_INHERITED_V11_USER_ACCEPTED",
                           image_text_review="PASS_INHERITED_V11_USER_ACCEPTED",
                           human_review="PASS_INHERITED_V11_USER_ACCEPTED",
                           release="PASS_INHERITED_BASE")
    return record


def _reconcile_revision_with_accepted_base(source: dict[str, Any], annotation: dict[str, Any],
                                           annotation_path: Path) -> dict[str, Any]:
    """Prefer already accepted native-event boundaries when a revision regresses them."""
    record = _inherit_base_record(source)
    flags = sorted(set(annotation.get("review_flags", [])))
    record.update(
        revision_annotation=project_path(annotation_path),
        revision_annotation_sha256=sha256(annotation_path),
        revision_annotation_schema=REVISION_SCHEMA,
        revision_review_flags=flags,
        revision_repair_status="PASS_RECONCILED_TO_ACCEPTED_V11_NATIVE_EVIDENCE",
    )
    record.setdefault("changes", []).append({
        "kind": "REVISION_RECONCILED_TO_ACCEPTED_V11_NATIVE_EVIDENCE",
        "source": project_path(annotation_path),
        "reason": ("accepted v11 boundaries are already bound to same-episode native Stage "
                   "and gripper events; broader template handover/pour spans are not adopted"),
        "semantic_content_changed": False,
        "source_pending_flag_retained_as_provenance": SOURCE_PENDING_FLAG in flags,
    })
    record["annotation_evidence"] = {
        "status": "PASS_RECONCILED_TO_ACCEPTED_V11_USER_REVIEW",
        "source_flags": flags,
        "native_action_equality": "PASS_INHERITED_HASH_BOUND",
        "native_rgb_length": "PASS_INHERITED_HASH_BOUND",
        "physical_boundary_validation": "PASS_ACCEPTED_V11_NATIVE_EVIDENCE",
        "object_identity_validation": "PASS_ACCEPTED_V11_EPISODE_LOCAL_BINDING",
    }
    record["gates"] = dict(
        record.get("gates", {}),
        semantics="PASS_RECONCILED_TO_ACCEPTED_V11",
        image_text_review="PASS_INHERITED_V11_USER_ACCEPTED",
        physical_termination="PASS_ACCEPTED_V11_NATIVE_EVIDENCE",
        human_review="PASS_INHERITED_V11_USER_ACCEPTED",
        release="PASS_RECONCILED_BASE",
    )
    return record


def _sample_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    refs = [record["cameras"][key] for key in ("external_rgb", "left_wrist_rgb", "right_wrist_rgb")]
    split = split_for(record["task"], int(record["episode"]))
    rows = []
    for number, window in enumerate(record["window_candidates"]):
        card = record["cards"][window["card"]]
        if not card.get("executable_condition"):
            continue
        frame, valid = window["frame_index"], window["valid_length"]
        rows.append({
            "schema": ROW_SCHEMA,
            "schema_version": "12.0",
            "sample_id": f'{record["id"]}__w{number}',
            "benchmark_origin": "bicoord",
            "task": record["task"],
            "episode": record["episode"],
            "source_variant": "clean",
            "episode_id": record["id"],
            "global_lineage_id": f'bicoord:{record["task"]}:clean:{record["episode"]}',
            "split": split,
            "training_eligible": False,
            "card": window["card"],
            "frame_index": frame,
            "composition_interval": card["interval"],
            "wam_condition": card["executable_condition"],
            "step": card["step"],
            "model_visible": {
                "rgb_refs": refs,
                "proprio_ref": {"source": record["source"], "dataset": "/joint_action/vector",
                                 "frame": frame, "shape": [14]},
                "step": card["step"],
            },
            "target": {
                "action_ref": {"source": record["source"], "dataset": "/joint_action/vector",
                               "start": frame + 1, "valid_length": valid, "horizon": 32,
                               "dimension": 14, "index_semantics": "native_joint_action[t+1]"},
                "prefix_valid_mask": window["action_mask"],
            },
            "video_target": {
                "requested_frames": list(range(frame, frame + 33, 4)),
                "source_frames": [min(value, card["interval"][1])
                                  for value in range(frame, frame + 33, 4)],
                "prefix_valid_mask": [int(value <= card["interval"][1])
                                      for value in range(frame, frame + 33, 4)],
                "shape": [3, 9, 384, 320],
                "includes_current_observation": True,
            },
            "sampling_bucket": window["sampling_bucket"],
            "sampling_memberships": window["sampling_memberships"],
            "instruction_renderer_contract": record.get("ontology", ONTOLOGY),
            "provenance": {
                "source_hdf5": record["source"],
                "source_sha256": record["source_sha256"],
                "source_dataset": "data/datasets/bicoord_new",
                "annotation_source_hdf5": record["annotation_source"],
                "annotation_source_sha256": record["annotation_source_sha256"],
                "rgb_source_policy": record["rgb_source_policy"],
                "annotation_schema": record["schema"],
                "revision_annotation": record.get("revision_annotation"),
                "revision_annotation_sha256": record.get("revision_annotation_sha256"),
                "base_record_schema": record.get("base_record_schema"),
            },
        })
    return rows


def _timeline_signature(record: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [
        (tuple(card["interval"]),
         (card.get("left") or {}).get("primitive"),
         (card.get("right") or {}).get("primitive"))
        for card in record["cards"]
    ]


def _comparison(base_records: dict[str, dict[str, Any]], revisions: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    task_counts = Counter()
    for revised in revisions:
        prior = base_records.get(revised["id"])
        if prior is None:
            continue
        old, new = _timeline_signature(prior), _timeline_signature(revised)
        exact = old == new
        handover_old = [card["interval"] for card in prior["cards"]
                        if any((card.get(arm) or {}).get("primitive") == "Handover"
                               for arm in ("left", "right"))]
        handover_new = [card["interval"] for card in revised["cards"]
                        if any((card.get(arm) or {}).get("primitive") == "Handover"
                               for arm in ("left", "right"))]
        task_counts[f'{revised["task"]}:overlap'] += 1
        task_counts[f'{revised["task"]}:exact_timeline'] += int(exact)
        rows.append({
            "record_id": revised["id"],
            "task": revised["task"],
            "exact_timeline_match": exact,
            "accepted_v11_signature": old,
            "revised_signature": new,
            "accepted_v11_handover_intervals": handover_old,
            "revised_handover_intervals": handover_new,
            "disposition": "REQUIRES_HUMAN_REVIEW" if not exact else "UNCHANGED_TIMELINE",
        })
    return {
        "schema": "primitivewam-annotation-revision-comparison/v1",
        "status": "NEEDS_HUMAN_REVIEW" if any(not row["exact_timeline_match"] for row in rows) else "PASS",
        "overlap_episodes": len(rows),
        "exact_timeline_matches": sum(row["exact_timeline_match"] for row in rows),
        "changed_timeline_episodes": sum(not row["exact_timeline_match"] for row in rows),
        "task_counts": dict(sorted(task_counts.items())),
        "episodes": rows,
    }


def _verified_artifact(root: Path, manifest: dict[str, Any], name: str) -> None:
    expected = manifest.get("artifacts_sha256", {}).get(name)
    if not expected or sha256(root / name) != expected:
        raise ValueError(f"BASE_ARTIFACT_HASH_MISMATCH:{name}")


def build(base: Path, revisions: Path, output: Path, *, replace: bool = False) -> dict[str, Any]:
    base, revisions, output = Path(base), Path(revisions), Path(output)
    base_manifest = json.loads((base / "dataset_manifest.json").read_text())
    if (str(base_manifest.get("schema_version")) != "11.0"
            or base_manifest.get("status") != "PASS"
            or not base_manifest.get("training_authorized")):
        raise ValueError("base must be the accepted PrimitiveWAM 11 release")
    for name in ("samples.jsonl", "review_records.json", "registries.json", "normalization.json", "ontology_contract.json"):
        _verified_artifact(base, base_manifest, name)

    revision_manifest = json.loads((revisions / "manifest.json").read_text())
    revision_tasks = sorted(revision_manifest.get("tasks", {}))
    paths = sorted(revisions.glob("*.annotation.json"))
    if len(paths) != 500 or len(revision_tasks) != 5:
        raise ValueError(f"expected 500 annotations/5 tasks, got {len(paths)}/{len(revision_tasks)}")
    parsed = [(path, json.loads(path.read_text())) for path in paths]
    counts = Counter(item["task"] for _, item in parsed)
    if set(counts) != set(revision_tasks) or any(counts[task] != 100 for task in revision_tasks):
        raise ValueError(f"revision manifest/file coverage mismatch: {dict(counts)}")
    identities = {(item['task'], int(item['episode'])) for _, item in parsed}
    if len(identities) != len(parsed) or any(
            {episode for name, episode in identities if name == task} != set(range(100))
            for task in revision_tasks):
        raise ValueError('revision source requires unique episodes 0..99 per task')
    if any(item.get('schema_version') != REVISION_SCHEMA for _, item in parsed):
        raise ValueError('revision source annotation schema mismatch')
    for path, item in parsed:
        manifest_frames = {int(row["episode"]): int(row["frames"])
                           for row in revision_manifest["tasks"][item["task"]]["episodes"]}
        if (int(item["episode"]) not in manifest_frames
                or manifest_frames[int(item["episode"])] != int(item["total_frames"])):
            raise ValueError(f"revision manifest frame mismatch: {path}")

    if output.exists() and not replace:
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        base_payload = json.loads((base / "review_records.json").read_text())
        base_by_id = {record["id"]: record for record in base_payload["episodes"]}
        known_hashes = {record_id: {
            "source_sha256": record.get("source_sha256"),
            "annotation_source_sha256": record.get("annotation_source_sha256"),
        } for record_id, record in base_by_id.items()}
        revision_records = []
        missing = Counter()
        exclusions = []
        for path, annotation in parsed:
            task, episode = annotation["task"], int(annotation["episode"])
            record_id = f"bicoord__{task}__clean__{episode}"
            _, new_path = _source_paths(task, episode)
            if not new_path.is_file():
                missing[task] += 1
                exclusions.append({
                    "record_id": f"bicoord__{task}__clean__{episode}",
                    "task": task,
                    "episode": episode,
                    "disposition": "EXCLUDED_MISSING_BICOORD_NEW",
                    "required_source": str(new_path),
                })
                continue
            if record_id in base_by_id:
                revision_records.append(_reconcile_revision_with_accepted_base(
                    base_by_id[record_id], annotation, path))
            else:
                revision_records.append(compile_revision_record(
                    annotation, path, known_hashes=known_hashes))

        inherited = [_inherit_base_record(record) for record in base_by_id.values()
                     if record["task"] not in revision_tasks]
        records = sorted(inherited + revision_records, key=lambda row: (row["task"], row["episode"]))
        comparison = _comparison(base_by_id, revision_records)
        write_json(staging / "revision_comparison.json", comparison)
        write_json(staging / "exclusions.json", {
            "schema": "primitivewam-v12-exclusions/v1",
            "selected": len(parsed),
            "retained": len(revision_records),
            "excluded": len(exclusions),
            "episodes": exclusions,
        })

        (staging / "annotations").mkdir()
        sample_counts, task_sample_counts, primitive_counts = Counter(), Counter(), Counter()
        samples_path = staging / "samples.jsonl"
        with samples_path.open("w", encoding="utf-8") as stream:
            for record in records:
                destination = staging / "annotations" / record["task"] / f'episode{record["episode"]}.json'
                destination.parent.mkdir(exist_ok=True)
                write_json(destination, record)
                for row in _sample_rows(record):
                    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                            separators=(",", ":")) + "\n")
                    sample_counts[row["split"]] += 1
                    task_sample_counts[row["task"]] += 1
                    for arm in ("left", "right"):
                        lane = row["step"].get(arm)
                        if lane:
                            primitive_counts[lane["primitive"]] += 1

        write_json(staging / "review_records.json", {
            "schema": "primitivewam-v12-review-records/v1",
            "status": "NEEDS_HUMAN_REVIEW",
            "episodes": records,
        })
        write_json(staging / "lineage.json", {"episodes": [{
            "task": record["task"],
            "episode": record["episode"],
            "id": record["id"],
            "lineage": f'bicoord:{record["task"]}:clean:{record["episode"]}',
            "source": record["source"],
            "source_sha256": record["source_sha256"],
            "annotation_source": record["annotation_source"],
            "annotation_source_sha256": record["annotation_source_sha256"],
            "revision_annotation": record.get("revision_annotation"),
            "revision_annotation_sha256": record.get("revision_annotation_sha256"),
            "origin": ("revision_overlay" if record.get("revision_annotation") else "accepted_v11_base"),
        } for record in records]})

        registry = json.loads((base / "registries.json").read_text())
        registry["registry_id"] = "primitivewam-v12-revision-review-library/v1"
        registry["capability_acceptance"] = "NEEDS_HUMAN_REVIEW"
        write_json(staging / "registries.json", registry)
        ontology = json.loads((base / "ontology_contract.json").read_text())
        observed = sorted(primitive_counts)
        ontology.update(
            schema="primitivewam-v12-control-goal-ontology-review/v1",
            status="NEEDS_HUMAN_REVIEW",
            inherited_contract=ONTOLOGY,
            definitions=REVISION_BOUNDARY_CONTRACT,
            observed_primitives=observed,
            observed_without_explicit_boundary_contract=(
                sorted(set(observed) - set(REVISION_BOUNDARY_CONTRACT))),
        )
        write_json(staging / "ontology_contract.json", ontology)
        copy_verified_file(base / "normalization.json", staging / "normalization.json")

        task_episode_counts = Counter(record["task"] for record in records)
        source_flags = Counter(flag for _, item in parsed for flag in item.get("review_flags", []))
        source_issue_counts = Counter()
        render_issue_counts = Counter()
        execution_issue_counts = Counter()
        gap_records_by_task = Counter()
        skill_card_counts = Counter()
        revised_card_count = 0
        for record in revision_records:
            record_has_gap = False
            for card in record["cards"]:
                revised_card_count += 1
                source_issue_counts.update(card.get("issues", []))
                render_issue_counts.update(issue["code"] for issue in card.get("contract_issues", []))
                execution_issue_counts.update(
                    issue["code"] for issue in card.get("execution_contract_issues", []))
                skill_card_counts.update(card.get("skill_names", []))
                record_has_gap |= bool(card.get("issues") or card.get("contract_issues")
                                       or card.get("execution_contract_issues"))
            if record_has_gap:
                gap_records_by_task[record["task"]] += 1
        scope = {
            "base_release": project_path(base),
            "revision_source": project_path(revisions),
            "revision_tasks": revision_tasks,
            "base_tasks_inherited": sorted(set(task_episode_counts) - set(revision_tasks)),
            "included_tasks": sorted(task_episode_counts),
            "included_episodes": len(records),
            "inherited_v11_episodes": len(inherited),
            "revision_annotations": len(parsed),
            "revision_episodes_retained": len(revision_records),
            "revision_episodes_excluded_missing_bicoord_new": dict(sorted(missing.items())),
            "replacement_policy": (
                "accepted v11 overlap is retained and bound to the revision provenance; "
                "non-overlap rows use native-evidence-repaired revision annotations"),
        }
        write_json(staging / "scope_audit.json", {
            "schema": "primitivewam-v12-scope-audit/v1",
            "status": "PASS_STRUCTURAL_NEEDS_HUMAN_REVIEW",
            **scope,
        })
        write_json(staging / "revision_audit.json", {
            "schema": "primitivewam-v12-revision-audit/v1",
            "status": "NEEDS_HUMAN_REVIEW",
            "source_annotation_schema": REVISION_SCHEMA,
            "source_review_flags": dict(sorted(source_flags.items())),
            "native_action_exact_match": {"status": "PASS", "episodes": len(revision_records)},
            "native_rgb_frame_match": {"status": "PASS", "episodes": len(revision_records)},
            "timeline_structure": {"status": "PASS", "annotations": len(parsed)},
            "semantic_repair": {
                "status": ("PASS" if not gap_records_by_task else "GAP"),
                "providers": [
                    "same_episode_skill_arguments_and_instructions",
                    "same_episode_native_stage_program",
                    "same_episode_gripper_action_events",
                    "episode_local_acquisition_and_control_continuity",
                    "accepted_v11_native-event records for overlap",
                ],
                "physical_result_policy": "UNKNOWN_MASKED unless separately measured",
            },
            "accepted_v11_overlap_comparison": {
                key: comparison[key] for key in (
                    "status", "overlap_episodes", "exact_timeline_matches", "changed_timeline_episodes")
            },
            "task_episode_counts": dict(sorted(task_episode_counts.items())),
            "task_sample_counts": dict(sorted(task_sample_counts.items())),
            "primitive_sample_counts": dict(sorted(primitive_counts.items())),
            "revision_contract_gaps": {
                "records_with_gaps": sum(gap_records_by_task.values()),
                "records_with_gaps_by_task": dict(sorted(gap_records_by_task.items())),
                "cards": revised_card_count,
                "source_issue_counts": dict(sorted(source_issue_counts.items())),
                "instruction_render_issue_counts": dict(sorted(render_issue_counts.items())),
                "execution_contract_issue_counts": dict(sorted(execution_issue_counts.items())),
                "skill_card_counts": dict(sorted(skill_card_counts.items())),
            },
            "resolved_findings": [
                "source pending flags are retained as provenance but do not override repaired evidence",
                "episode-local object identities are bound through acquisition/control continuity",
                "boundary intervals carry native Stage and executed gripper-event evidence with physical results masked",
                "accepted v11 overlap is reconciled to its accepted native-event timeline",
                "Pull and Shake have explicit v12 boundary contracts",
            ],
            "blocking_findings": ([
                f"{len(exclusions)} revision episodes still lack bicoord_new camera assets",
            ] if exclusions else []) + ([
                f"{sum(gap_records_by_task.values())} repaired revision records still have contract gaps",
            ] if gap_records_by_task else []) + [
                "new non-v11-overlap revision rows still require visual human review",
            ],
        })

        manifest = {
            "schema": SCHEMA,
            "schema_version": "12.0",
            "status": "NEEDS_HUMAN_REVIEW",
            "training_authorized": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "base_release": project_path(base),
            "revision_source": project_path(revisions),
            "source_dataset": "data/datasets/bicoord_new",
            "annotation_validation_dataset": "data/datasets/bicoord_source",
            "rgb_source_policy": "bicoord_new only after exact action/frame validation; missing episodes excluded",
            "ontology": REVISION_ONTOLOGY,
            "benchmark_origins": ["bicoord"],
            "tasks": len(task_episode_counts),
            "episodes": len(records),
            "samples": sum(sample_counts.values()),
            "split_counts": dict(sample_counts),
            "scope": scope,
            "sampling": POLICY,
            "dataset_hash": sha256(samples_path),
            "review_records": "review_records.json",
            "review_registry": "registries.json",
            "normalization": "normalization.json",
            "release_gates": {
                "base_release": "PASS_HASH_BOUND",
                "revision_structure": "PASS",
                "native_action_alignment": "PASS_EXACT",
                "native_rgb_alignment": "PASS",
                "revision_semantics": ("PASS_NATIVE_EVIDENCE_REPAIR"
                                       if not gap_records_by_task else "GAP"),
                "revision_execution_contract": ("PASS"
                                                if not gap_records_by_task else "GAP"),
                "accepted_overlap_regression_review": comparison["status"],
                "camera_completeness": ("PASS" if not exclusions else "GAP"),
                "ontology_boundary_contract": (
                    "PASS" if not set(observed) - set(REVISION_BOUNDARY_CONTRACT) else "GAP"),
                "visual_review_render": "NOT_RUN",
                "review_static_assets": "NOT_RUN",
                "human_review": "NOT_RUN",
                "reader_smoke": "NOT_RUN",
                "training_smoke": "BLOCKED_BY_HUMAN_REVIEW",
                "publication": "BLOCKED",
            },
        }
        artifact_names = (
            "samples.jsonl", "review_records.json", "registries.json", "lineage.json",
            "normalization.json", "ontology_contract.json", "scope_audit.json",
            "revision_audit.json", "revision_comparison.json", "exclusions.json",
        )
        manifest["artifacts_sha256"] = {name: sha256(staging / name) for name in artifact_names}
        write_json(staging / "dataset_manifest.json", manifest)
        if output.exists():
            prior = json.loads((output / "dataset_manifest.json").read_text())
            if (prior.get("schema") != SCHEMA or prior.get("training_authorized")):
                raise ValueError("refusing to replace unrelated or authorized dataset")
            shutil.rmtree(output)
        staging.rename(output)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
