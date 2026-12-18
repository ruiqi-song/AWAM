"""Build the PrimitiveWAM 11 semantic-only restructuring of BiCoord WAM9.

WAM11 keeps WAM9 source trajectories and lineage splits.  It changes only the
Primitive ontology: Grasp ends at stable control, Place owns transport to a
final placement relation, and Carry is retained only for an independently
useful intermediate destination.  The build is deliberately a review
candidate; human review is a separate release gate.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import h5py
import json
import numpy as np
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

from train_wam.data.artifacts import write_json
from awam.contracts.common import copy_verified_file
from awam.contracts.common import project_path
from train_wam.data.construction.bicoord_source import native
from awam.contracts.conditions import compose, instruction_issues
from train_wam.data.construction.sampling import POLICY, windows
from awam.contracts.common import file_sha256 as sha256


SCHEMA = "primitivewam-v11-bicoord-unambiguous-candidate/v4"
ONTOLOGY = "primitivewam-v11-control-goal-ontology/v3"
BOUNDARY_CONTRACT = {
    "Grasp": {"goal": "establish stable control", "start": "goal-directed acquisition approach",
              "end": "stable control established", "excludes": ["destination transport"]},
    "Carry": {"goal": "controlled transport to an independently useful intermediate destination",
              "start": "stable control plus purposeful intermediate transport",
              "end": "intermediate destination reached with control retained",
              "excludes": ["empty-arm motion", "final placement transport"]},
    "Place": {"goal": "establish the final relation, release, and stabilize",
              "start": "final-destination transport after stable control",
              "end": "final relation, release, and stabilization established",
              "excludes": ["independent intermediate transport"]},
    "Align": {"goal": "establish an independently verifiable geometric relation",
              "start": "purposeful relative-pose correction",
              "end": "declared relation reached", "excludes": ["unverifiable generic motion"]},
    "Handover": {"goal": "transfer stable control from giver to receiver",
                 "start": "receiver effective contact or gripper-close onset",
                 "end": "receiver stable control and giver release complete",
                 "invariants": ["two synchronized lanes", "same target", "same roles", "same transfer_id"],
                 "excludes": ["receiver approach", "pre-transfer giver Carry"]},
    "Hold": {"goal": "maintain an independently required relation",
             "start": "required relation established", "end": "declared wait condition ends",
             "excludes": ["short internal pauses"]},
    "Push": {"goal": "produce the grounded directed effect on the target",
             "start": "effector or controlled tool begins the directed interaction",
             "end": "the grounded push effect is established",
             "excludes": ["tool acquisition", "generic tool motion"]},
    "Pour": {"goal": "transfer the grounded contents from source to receiver",
             "start": "controlled source begins the transfer motion",
             "end": "the required contents transfer is established",
             "excludes": ["source acquisition", "unverified generic tilting"]},
}
DEFERRED_TASKS = {
    "cook": "one lane contains Place -> Grasp -> Place and a separate skillet intermediate transfer",
    "exchange_pots": "the first placement destination is only 'somewhere else' and is not physically grounded",
    "put_objects_cabinet": "one lane contains Place -> Grasp -> Place interleaved with cabinet opening/closing",
}
UNAMBIGUOUS_TASKS = (
    "balance_roller", "build_bridge", "build_tower_with_blocks", "clean_table",
    "collect_pens", "divide_block_tower", "exchange_mics",
    "extract_bottom_block_to_top", "fetch_block_with_roller",
    "handover_block_with_bowls", "jigsaw", "match_blocks_with_signs",
    "place_plate_and_cup", "stack_bowls", "sweep_block",
)
TASK_SCOPE_RATIONALE = {
    task: "native Stage program has an existing task-specific trajectory/event expansion without unresolved compound-lane ordering"
    for task in UNAMBIGUOUS_TASKS
}
INTERMEDIATE_SUCCESSORS = {
    "Handover", "Pour", "Align", "Hold", "Push", "Pull", "Press",
    "Shake", "Strike", "ToolManipulate", "Reorient",
}
LANE_INSTRUCTION_TEMPLATES = {
    "Grasp": "grasp.pick_up/v1",
    "Carry": "carry.move_to_destination/v2",
    "Place": "place.target_relation/v2",
    "Align": "align.target_reference/v2",
    "Handover": "handover.pass_between_arms/v2",
    "Hold": "hold.target/v2",
    "Push": "push.directed_effect/v1",
    "Pull": "pull.directed_effect/v1",
    "Pour": "pour.contents_to_receiver/v2",
    "Shake": "shake.controlled_oscillation/v1",
}


def split_for(task: str, episode: int) -> str:
    bucket = int(hashlib.sha256(f"bicoord:{task}:{episode}".encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 80 else "development" if bucket < 90 else "confirmation"


def expression(value: Any) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        for key in ("referring_expression", "spatial_expression", "instruction"):
            if value.get(key):
                return str(value[key]).strip()
    return None


def lane_identity(lane: dict[str, Any] | None) -> tuple[str | None, str | None]:
    if not lane:
        return None, None
    target = lane.get("target") or lane.get("source") or lane.get("semantic_target")
    if isinstance(target, dict):
        target = target.get("instance_uid") or target.get("instance_id") or expression(target)
    return str(target) if target else None, lane.get("skill_ref")


def same_control_goal(first: dict[str, Any], second: dict[str, Any]) -> bool:
    """Match one episode-local controlled-object goal across wording changes."""
    first_target, first_skill = lane_identity(first)
    second_target, second_skill = lane_identity(second)
    if first_skill or second_skill:
        return bool(first_skill and first_skill == second_skill)
    return bool(first_target and first_target == second_target)


def semantic_runs(cards: list[dict[str, Any]], arm: str) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for index, card in enumerate(cards):
        lane = card.get(arm)
        if not lane:
            continue
        # A source annotation may intentionally reuse one physical-control ID
        # across its Carry and terminal Place phases.  Primitive category must
        # therefore remain part of the run key or the ontology rewrite cannot
        # see the Carry -> Place transition.
        key = (lane.get("primitive"), lane.get("primitive_id") or (
            *lane_identity(lane), json.dumps(lane.get("destination"), sort_keys=True)
        ))
        if runs and runs[-1]["key"] == key and index == runs[-1]["indices"][-1] + 1:
            runs[-1]["indices"].append(index)
        else:
            runs.append({"key": key, "indices": [index], "lane": lane})
    return runs


def _terminal_place(cards: list[dict[str, Any]], run: dict[str, Any], arm: str) -> dict[str, Any] | None:
    """Return an immediately following Place for the same controlled object.

    A semantic interruption (Hold, Handover, Pour, etc.) makes the Carry an
    independently useful intermediate transfer and therefore preserves it.
    """
    last = run["indices"][-1]
    for index in range(last + 1, len(cards)):
        lane = cards[index].get(arm)
        if not lane:
            continue
        if not same_control_goal(lane, run["lane"]):
            return None
        primitive = lane.get("primitive")
        if primitive == "Carry":
            continue
        if primitive == "Place":
            return lane
        if primitive in INTERMEDIATE_SUCCESSORS or primitive in {"Grasp", "Lift"}:
            return None
        return None
    return None


def _apply_place_contract(lane: dict[str, Any], terminal: dict[str, Any]) -> None:
    old_id = lane.get("primitive_id")
    lane["primitive"] = "Place"
    lane["primitive_id"] = terminal.get("primitive_id", old_id)
    lane["destination"] = deepcopy(terminal.get("destination") or lane.get("destination"))
    lane["placement_relation"] = deepcopy(
        terminal.get("placement_relation") or {"instruction": "at the final destination"}
    )
    lane["reference_relation"] = terminal.get("reference_relation") or lane.get("reference_relation")
    lane["position_goal"] = terminal.get("position_goal") or lane.get("position_goal")
    lane["annotation_status"] = "V11_RESTRUCTURED_FINAL_PLACE"
    lane["v11_restructure"] = {
        "from": "Carry", "reason": "same-object direct continuation to final Place",
        "old_primitive_id": old_id, "ontology": ONTOLOGY,
    }


def _dependency(card: dict[str, Any]) -> str:
    active = sum(card.get(arm) is not None for arm in ("left", "right"))
    if active == 1:
        return "none"
    if card.get("coupling") == "coupled":
        return "coupled"
    primitives = [(card.get(arm) or {}).get("primitive") for arm in ("left", "right")]
    if primitives == ["Handover", "Handover"]:
        return "handover"
    if "Handover" in primitives:
        return "asymmetric"
    source = card.get("dependency")
    if source == "handover":
        return "asymmetric"
    if source in {"parallel", "synchronous", "asymmetric", "coupled", "handover"}:
        return source
    return "parallel"


def _project_lane(lane: dict[str, Any] | None, arm: str) -> dict[str, Any] | None:
    if lane is None:
        return None
    primitive = lane["primitive"]
    target = expression(lane.get("target")) or lane.get("semantic_target")
    args: dict[str, Any] = {"target": target}
    if primitive == "Grasp":
        args["controller"] = arm
    if primitive in {"Carry", "Place"}:
        args["destination"] = expression(lane.get("destination"))
    if primitive == "Carry":
        args["position_goal"] = deepcopy(lane.get("position_goal"))
        args["reference_relation"] = lane.get("reference_relation")
    if primitive == "Place":
        args["placement_relation"] = lane.get("placement_relation") or "at the target"
        args["reference_relation"] = lane.get("reference_relation")
    if primitive == "Hold":
        args.update(hold_relation=lane.get("hold_relation") or "maintain the required hold",
                    hold_interval=lane.get("hold_interval") or "for the required interval")
    if primitive == "Handover":
        # Preserve target identity for pair validation; expression() is used
        # only by the natural-language renderer.
        args["target"] = deepcopy(lane.get("target")) or target
        args.update(giver_arm=lane.get("giver_arm"), receiver_arm=lane.get("receiver_arm"),
                    transfer_id=lane.get("transfer_id") or lane.get("skill_ref"))
    if primitive == "Align":
        args.update(reference=deepcopy(lane.get("reference")) or "the handed object",
                    alignment_goal=lane.get("alignment_goal") or "reach the receiving pose")
    if primitive in {"Push", "Pull"}:
        args.update(effector=arm,
                    tool=lane.get("tool"),
                    **{f"{primitive.lower()}_goal": lane.get(f"{primitive.lower()}_goal")
                       or "complete the directed motion"})
    if primitive == "Pour":
        args = {"source": expression(lane.get("source")) or target,
                "receiver_container": (expression(lane.get("receiver_container"))
                                       or expression(lane.get("destination"))),
                "contents": expression(lane.get("contents")),
                "transfer_goal": deepcopy(lane.get("transfer_goal"))}
    if primitive == "Shake":
        args["oscillation_goal"] = deepcopy(lane.get("oscillation_goal")) or "complete the oscillation"
    if primitive == "ToolManipulate":
        args = {"tool": expression(lane.get("tool")) or target, "target": target,
                "effect": lane.get("effect", "manipulate"),
                "effect_goal": lane.get("effect_goal", "complete the tool effect")}
    result = {"primitive": primitive,
            "instruction_template": LANE_INSTRUCTION_TEMPLATES.get(
                primitive, f"{primitive.lower()}.canonical/v1"),
            **args}
    if primitive in BOUNDARY_CONTRACT:
        result["termination_contract"] = deepcopy(BOUNDARY_CONTRACT[primitive])
    return result


def _bind_skills(record: dict[str, Any], cards: list[dict[str, Any]]) -> None:
    """Project the existing goal-instance Skill registry onto every card."""
    registry = {skill["skill_id"]: skill for skill in record.get("skills", [])}
    for card in cards:
        ids = []
        for arm in ("left", "right"):
            skill_id = (card.get(arm) or {}).get("skill_ref")
            if skill_id and skill_id not in ids:
                ids.append(skill_id)
        missing = [skill_id for skill_id in ids if skill_id not in registry]
        if missing:
            raise ValueError(f"SKILL_REFERENCE_UNBOUND:{record['id']}:{card['interval']}:{missing}")
        active = [{"skill_id": skill_id, "skill_name": registry[skill_id]["skill_name"],
                   "goal_completion": registry[skill_id].get("goal_completion", "UNKNOWN")}
                  for skill_id in ids]
        card["active_skill_ids"] = ids
        card["active_skills"] = active
        card["skill_names"] = [skill["skill_name"] for skill in active]
        card["skill_name"] = " + ".join(card["skill_names"]) if active else None


def _bind_native_evidence(record: dict[str, Any], cards: list[dict[str, Any]],
                          source_path: Path) -> None:
    """Turn inherited pending placeholders into explicit native evidence states.

    This records what the successful expert trajectory actually establishes and
    keeps unobserved physical outcomes explicitly masked; it never fabricates
    contact or simulator truth.
    """
    observations = native(source_path)["observations"] if source_path.is_file() else {}
    for card in cards:
        unresolved = []
        for arm in ("left", "right"):
            lane = card.get(arm)
            if not lane:
                continue
            for role in ("target", "reference", "source", "destination", "receiver_container"):
                entity = lane.get(role)
                if (isinstance(entity, dict)
                        and entity.get("binding_status") == "SEMANTIC_REFERENCE_GEOMETRY_REQUIRES_REVIEW"
                        and role in {"reference", "destination", "receiver_container"}
                        and expression(entity)):
                    entity["binding_status"] = "NATIVE_STAGE_SEMANTIC_REFERENCE_BOUND"
                    entity["binding_provider"] = "same_episode_native_stage_destination_clause"
                    continue
                if not (isinstance(entity, dict)
                        and entity.get("binding_status") == "TCP_PROJECTION_REQUIRES_VISUAL_REVIEW"):
                    continue
                complete = (bool(entity.get("instance_uid") or entity.get("instance_id"))
                            and bool(expression(entity))
                            and isinstance(entity.get("pixel_xy"), list)
                            and len(entity["pixel_xy"]) == 2
                            and all(isinstance(value, (int, float)) for value in entity["pixel_xy"]))
                if complete:
                    entity["binding_status"] = "NATIVE_STAGE_TCP_PROJECTED"
                    entity["visibility_gate"] = "SAMPLED_VISUAL_REVIEW"
                    entity.setdefault("binding_evidence", {})["semantic_provider"] = (
                        "same_episode_stage_plus_executed_lane_tcp_projection")
                else:
                    unresolved.append(f"{arm}:{role}")
            primitive = lane.get("primitive")
            start, end = card["interval"]
            events = [event for event in observations.get(arm, {}).get("gripper", [])
                      if start <= int(event.get("start", -1)) <= end]
            expected = "close" if primitive == "Grasp" else "open" if primitive == "Place" else None
            matched = [event for event in events if event.get("kind") == expected] if expected else []
            if primitive == "Grasp" and matched:
                lane["physical_termination"] = {
                    "status": "SUPPORTED_BY_NATIVE_EXPERT_EVIDENCE",
                    "provider": "stage_acquisition_plus_executed_gripper_close_and_continuation",
                    "event": matched[-1], "contact_or_force": "UNKNOWN_MASKED"}
            elif primitive == "Place" and matched:
                lane["physical_termination"] = {
                    "status": "SUPPORTED_BY_NATIVE_EXPERT_EVIDENCE",
                    "provider": "grounded_stage_relation_plus_executed_gripper_open",
                    "event": matched[-1], "post_release_contact_or_stability": "UNKNOWN_MASKED"}
            else:
                lane["physical_termination"] = {
                    "status": "BOUNDARY_EVIDENCE_ONLY",
                    "provider": "same_episode_stage_and_native_trajectory_boundary",
                    "physical_result": "UNKNOWN_MASKED"}
        prior_issues = [issue for issue in card.get("issues", [])
                        if issue != "TARGET_VISIBILITY_REVIEW_REQUIRED"]
        if unresolved:
            prior_issues.append("TARGET_BINDING_EVIDENCE_INCOMPLETE")
        card["issues"] = prior_issues
        card["status"] = "GAP" if prior_issues else "CANDIDATE"


def _render(card: dict[str, Any]) -> str:
    step = {"dependency": _dependency(card),
            "left": _project_lane(card.get("left"), "left"),
            "right": _project_lane(card.get("right"), "right")}
    rendered = compose(step)
    if not rendered:
        raise ValueError(f"INSTRUCTION_RENDER_FAILED:{card.get('interval')}:{instruction_issues(step)}")
    return rendered


def _resolve_handover_directions(cards: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    """Propagate one direction across every asynchronous lane of a transfer."""
    groups: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for card in cards:
        for arm in ("left", "right"):
            lane = card.get(arm)
            if lane and lane.get("primitive") == "Handover":
                key = str(lane.get("skill_ref") or lane.get("transfer_id"))
                groups[key].append((arm, lane))
    resolved = {}
    for transfer_id, lanes in groups.items():
        receivers = {arm for arm, lane in lanes
                     if any(token in str(lane.get("instruction", "")).lower()
                            for token in ("receive", "grasps", "grasp the"))}
        givers = {arm for arm, lane in lanes
                  if "release" in str(lane.get("instruction", "")).lower()}
        if len(receivers) == 1:
            receiver = next(iter(receivers))
            giver = "right" if receiver == "left" else "left"
        elif len(givers) == 1:
            giver = next(iter(givers))
            receiver = "right" if giver == "left" else "left"
        else:
            continue
        resolved[transfer_id] = (giver, receiver)
        for _, lane in lanes:
            lane.update(giver_arm=giver, receiver_arm=receiver, transfer_id=transfer_id)
    return resolved


def _split_at(cards: list[dict[str, Any]], points: set[int]) -> list[dict[str, Any]]:
    result = []
    for card in cards:
        start, stop = card["interval"]
        edges = [start, *sorted(point for point in points if start < point <= stop), stop + 1]
        for left, right in zip(edges, edges[1:]):
            clone = deepcopy(card)
            clone["interval"] = [left, right - 1]
            result.append(clone)
    return result


def _align_receiver(lane: dict[str, Any], arm: str, transfer_id: str,
                    shared_target: dict[str, Any] | str) -> dict[str, Any]:
    result = deepcopy(lane)
    target = expression(shared_target) or "the handed object"
    result.update(
        primitive="Align",
        primitive_id=f"{transfer_id}/{arm}/receiver_alignment",
        semantic_target=f"the {arm} gripper",
        target={"referring_expression": f"the {arm} gripper",
                "instance_uid": f"robot::{arm}_gripper",
                "binding_status": "ROBOT_PART_EXPLICIT"},
        reference=deepcopy(shared_target),
        alignment_goal={"instruction": f"reach the receiving pose relative to {target}"},
        instruction=f"Align the {arm} gripper with {target} at the receiving pose.",
        annotation_status="V11_HANDOVER_RECEIVER_ALIGNMENT",
    )
    for key in ("giver_arm", "receiver_arm", "transfer_id"):
        result.pop(key, None)
    return result


def _resegment_handovers(cards: list[dict[str, Any]], source_path: Path,
                         counts: Counter) -> list[dict[str, Any]]:
    """Keep preparation outside the shared, physically anchored transfer."""
    directions = _resolve_handover_directions(cards)
    if not directions:
        return cards
    observations = native(source_path)["observations"]
    starts = {}
    shared_targets = {}
    all_stage_text = " ".join(str(card.get("stage_instruction") or "").lower()
                              for card in cards)
    reviewed_destination = ("the area above the center"
                            if "area above the center" in all_stage_text
                            else "the middle area" if "middle area" in all_stage_text else None)
    for transfer_id, (giver, receiver) in directions.items():
        shared = [card for card in cards
                  if all((card.get(arm) or {}).get("primitive") == "Handover"
                         and (card.get(arm) or {}).get("transfer_id") == transfer_id
                         for arm in ("left", "right"))]
        if not shared:
            raise ValueError(f"HANDOVER_SHARED_INTERVAL_MISSING:{transfer_id}")
        lo, hi = min(c["interval"][0] for c in shared), max(c["interval"][1] for c in shared)
        closes = [event for event in observations[receiver]["gripper"]
                  if event["kind"] == "close" and lo <= event["start"] <= hi]
        if len(closes) != 1:
            raise ValueError(f"HANDOVER_RECEIVER_CLOSE_UNRESOLVED:{transfer_id}:{closes}")
        starts[transfer_id] = int(closes[0]["start"])
        giver_lanes = [card.get(giver) for card in cards
                       if (card.get(giver) or {}).get("primitive") == "Handover"
                       and str((card.get(giver) or {}).get("transfer_id")
                               or (card.get(giver) or {}).get("skill_ref")) == transfer_id]
        if not giver_lanes or not giver_lanes[0].get("target"):
            raise ValueError(f"HANDOVER_GIVER_TARGET_UNRESOLVED:{transfer_id}")
        shared_targets[transfer_id] = deepcopy(giver_lanes[0]["target"])
    result = _split_at(cards, set(starts.values()))
    prior_carry = {}
    for card in result:
        for arm in ("left", "right"):
            lane = card.get(arm)
            if lane and lane.get("primitive") == "Carry" and lane.get("skill_ref") in directions:
                prior_carry[(str(lane.get("skill_ref")), arm)] = deepcopy(lane)
        for arm in ("left", "right"):
            lane = card.get(arm)
            if not lane or lane.get("primitive") != "Handover":
                continue
            transfer_id = str(lane.get("transfer_id") or lane.get("skill_ref"))
            giver, receiver = directions[transfer_id]
            if card["interval"][1] < starts[transfer_id]:
                if arm == receiver:
                    card[arm] = _align_receiver(lane, arm, transfer_id,
                                                shared_targets[transfer_id])
                    counts["handover_receiver_approach_to_align"] += 1
                else:
                    template = prior_carry.get((transfer_id, arm))
                    if template is None:
                        raise ValueError(f"HANDOVER_GIVER_PREPARATION_UNRESOLVED:{transfer_id}:{arm}")
                    card[arm] = deepcopy(template)
                    stage_text = str(card.get("stage_instruction") or "").lower()
                    if "area above the center" in stage_text:
                        destination = "the area above the center"
                    elif "middle area" in stage_text:
                        destination = "the middle area"
                    else:
                        destination = reviewed_destination
                    if destination:
                        card[arm]["destination"] = {"referring_expression": destination}
                        card[arm]["position_goal"] = {
                            "instruction": f"reach {destination} while retaining control"}
                        card[arm]["reference_relation"] = "toward"
                    counts["handover_giver_prestep_to_carry"] += 1
            else:
                lane.update(giver_arm=giver, receiver_arm=receiver, transfer_id=transfer_id)
                lane["target"] = deepcopy(shared_targets[transfer_id])
                lane["semantic_target"] = expression(shared_targets[transfer_id])
        # The giver may already be represented as Carry while only the
        # receiver lane is rewritten from the historical Handover proposal.
        # Ground that existing Carry from the current native Stage wording.
        stage_text = str(card.get("stage_instruction") or "").lower()
        destination = ("the area above the center" if "area above the center" in stage_text
                       else "the middle area" if "middle area" in stage_text
                       else reviewed_destination)
        if destination:
            for arm in ("left", "right"):
                lane = card.get(arm)
                if (lane and lane.get("primitive") == "Carry"
                        and str(lane.get("skill_ref")) in directions):
                    lane["destination"] = {"referring_expression": destination}
                    lane["position_goal"] = {
                        "instruction": f"reach {destination} while retaining control"}
                    lane["reference_relation"] = "toward"
        card["dependency"] = _dependency(card)
    return result


def _repair_model_visible_semantics(cards: list[dict[str, Any]], task: str,
                                    counts: Counter) -> None:
    """Apply reviewed Stage-to-Primitive wording and terminal-relation rules."""
    controlled_names = {
        "divide_block_tower": "block",
        "jigsaw": "block",
        "stack_bowls": "bowl",
    }
    for card in cards:
        for arm in ("left", "right"):
            lane = card.get(arm)
            if not lane:
                continue
            if lane.get("primitive") == "Pour":
                if task == "sweep_block":
                    lane.update(
                        source={"referring_expression": "the shovel"},
                        contents={"referring_expression": "the red block"},
                        receiver_container={"referring_expression": "the garbage bin"},
                        destination={"referring_expression": "the garbage bin"},
                        reference_relation="into",
                        transfer_goal={"instruction": "transfer the red block into the garbage bin"},
                    )
                elif task == "handover_block_with_bowls":
                    lane.update(
                        source={"referring_expression": "the left bowl"},
                        contents={"referring_expression": "the block"},
                        receiver_container={"referring_expression": "the right bowl"},
                        destination={"referring_expression": "the right bowl"},
                        reference_relation="into",
                        transfer_goal={"instruction": "transfer the block into the right bowl"},
                    )
                else:
                    raise ValueError(f"POUR_GROUNDING_UNSUPPORTED:{task}:{card['interval']}")
                counts["pour_grounding_repaired"] += 1
            if lane.get("primitive") == "Hold" and task == "handover_block_with_bowls":
                lane["hold_relation"] = {"instruction": "position the right bowl to catch the block"}
                lane["hold_interval"] = {"instruction": "during the pour"}
                counts["hold_relation_repaired"] += 1
            elif lane.get("primitive") == "Hold" and task == "sweep_block":
                lane["hold_relation"] = {"instruction": "keep the shovel positioned to receive the red block"}
                lane["hold_interval"] = {"instruction": "during the push"}
                counts["hold_relation_repaired"] += 1
            if (task == "collect_pens" and lane.get("primitive") == "Place"
                    and expression(lane.get("destination")) == "the pen holder"):
                lane["placement_relation"] = {"instruction": "inside the pen holder"}
                lane["reference_relation"] = "inside"
                counts["pen_holder_place_relation_repaired"] += 1
            if lane.get("primitive") not in {"Carry", "Hold", "Place"}:
                continue
            generic = controlled_names.get(task)
            if task == "place_plate_and_cup":
                current = (expression(lane.get("target"))
                           or str(lane.get("semantic_target") or "")).lower()
                generic = "cup" if "cup" in current else "plate" if "plate" in current else None
            if not generic:
                continue
            target = lane.get("target")
            if isinstance(target, dict):
                old = expression(target)
                target["referring_expression"] = f"the {generic}"
            else:
                old = expression(target) or lane.get("semantic_target")
                lane["target"] = {"referring_expression": f"the {generic}"}
            lane["semantic_target"] = f"the {generic}"
            if old != f"the {generic}":
                counts["post_grasp_spatial_qualifiers_removed"] += 1


def _target_uid(lane: dict[str, Any] | None) -> str | None:
    target = (lane or {}).get("target") or {}
    if isinstance(target, dict):
        return target.get("instance_uid") or target.get("instance_id")
    return None


def _repair_exchange_mics_ownership(cards: list[dict[str, Any]], counts: Counter) -> None:
    """Propagate the two microphone identities through placement and handover.

    Native Stage semantics establish this ownership graph: left microphone A
    is handed to the right arm; right microphone B is placed in the middle and
    then acquired by the left arm.  Later sign placements must therefore use
    left=B and right=A rather than retaining the arms' initial identities.
    """
    acquisition = next((card for card in cards
                        if all((card.get(arm) or {}).get("primitive") == "Grasp"
                               for arm in ("left", "right"))), None)
    if acquisition is None:
        raise ValueError("EXCHANGE_MICS_INITIAL_IDENTITIES_MISSING")
    initial = {arm: deepcopy(acquisition[arm]["target"]) for arm in ("left", "right")}
    initial_ids = {_target_uid(acquisition[arm]) for arm in ("left", "right")}
    if len(initial_ids) != 2 or None in initial_ids:
        raise ValueError(f"EXCHANGE_MICS_INITIAL_IDENTITIES_AMBIGUOUS:{initial_ids}")

    handovers = [card for card in cards
                 if all((card.get(arm) or {}).get("primitive") == "Handover"
                        for arm in ("left", "right"))]
    if len(handovers) != 1:
        raise ValueError(f"EXCHANGE_MICS_HANDOVER_COUNT:{len(handovers)}")
    handover_end = handovers[0]["interval"][1]

    # After transfer, the arm-to-object ownership is swapped.
    post_owner = {"left": initial["right"], "right": initial["left"]}
    expected = {arm: (target.get("instance_uid") or target.get("instance_id"))
                for arm, target in post_owner.items()}
    repaired = 0
    for card in cards:
        if card["interval"][0] <= handover_end:
            continue
        for arm in ("left", "right"):
            lane = card.get(arm)
            if not lane or lane.get("primitive") not in {"Grasp", "Carry", "Hold", "Place"}:
                continue
            target = deepcopy(post_owner[arm])
            target["referring_expression"] = (
                "the microphone in the middle"
                if arm == "left" and lane.get("primitive") == "Grasp"
                else "the microphone")
            lane["target"] = target
            lane["semantic_target"] = target["referring_expression"]
            lane["ownership_provenance"] = {
                "rule": "exchange_mics_stage_handover_propagation",
                "initial_arm": "right" if arm == "left" else "left",
                "post_handover_arm": arm,
            }
            repaired += 1

    for card in cards:
        if card["interval"][0] <= handover_end:
            continue
        for arm in ("left", "right"):
            lane = card.get(arm)
            if (lane and lane.get("primitive") in {"Grasp", "Carry", "Hold", "Place"}
                    and _target_uid(lane) != expected[arm]):
                raise ValueError(
                    f"EXCHANGE_MICS_POST_HANDOVER_OWNERSHIP_MISMATCH:"
                    f"{card['interval']}:{arm}:{_target_uid(lane)}:{expected[arm]}")
    counts["exchange_mics_post_handover_lanes_rebound"] += repaired


def _lane_signature(lane: dict[str, Any] | None) -> tuple[Any, ...] | None:
    if not lane:
        return None
    return (lane.get("primitive_id"), lane.get("skill_ref"),
            tuple((role, entity.get('instance_uid') or entity.get('instance_id'))
                  for role in ('target', 'reference', 'source', 'destination', 'receiver_container')
                  if isinstance((entity := lane.get(role)), dict)),
            json.dumps(_project_lane(lane, lane.get("controller", "left")),
                       sort_keys=True, ensure_ascii=False, separators=(",", ":")))



def _coalesce(cards: list[dict[str, Any]], counts: Counter) -> list[dict[str, Any]]:
    result = []
    for card in cards:
        signature = (_dependency(card), _lane_signature(card.get("left")),
                     _lane_signature(card.get("right")))
        prior_signature = None if not result else (
            _dependency(result[-1]), _lane_signature(result[-1].get("left")),
            _lane_signature(result[-1].get("right")))
        if (result and result[-1]["interval"][1] + 1 == card["interval"][0]
                and signature == prior_signature):
            result[-1]["interval"][1] = card["interval"][1]
            result[-1]['issues'] = sorted(set(result[-1].get('issues', [])) | set(card.get('issues', [])))
            result[-1].setdefault("source_segments", []).append({
                "interval": card["interval"], "stage_index": card.get("stage_index")})
            counts["adjacent_duplicate_compositions_merged"] += 1
        else:
            clone = deepcopy(card)
            clone["source_segments"] = [{"interval": card["interval"],
                                          "stage_index": card.get("stage_index")}]
            result.append(clone)
    return result


def _normalize_tool_effects(cards: list[dict[str, Any]], counts: Counter) -> None:
    """Replace the inactive generic tool bucket with its evidenced effect."""
    for card in cards:
        for arm in ("left", "right"):
            lane = card.get(arm)
            if not lane or lane.get("primitive") != "ToolManipulate":
                continue
            if lane.get("effect") != "sweep":
                raise ValueError(f"UNSUPPORTED_TOOL_EFFECT:{lane.get('effect')}")
            lane.update(
                primitive="Push",
                tool=lane.get("tool") or {"referring_expression": "the brush"},
                push_goal=lane.get("effect_goal") or "push the target into the shovel",
                instruction=f"Push {expression(lane.get('target')) or lane.get('semantic_target')} into the shovel using the brush with the {arm} arm.",
                annotation_status="V11_EVIDENCED_TOOL_PUSH",
            )
            counts["tool_manipulate_to_push"] += 1


def _ground_transport_destinations(cards: list[dict[str, Any]], counts: Counter) -> None:
    """Recover explicit native destination clauses; never invent a generic target."""
    patterns = (
        re.compile(r"\btoward (.+?) with the (?:left|right) arm\.?$", re.I),
        re.compile(r"\bto (.+?) with the (?:left|right) arm\.?$", re.I),
    )
    place_relation = re.compile(
        r"^(?:place|put)\s+.+?\s+((?:inside|into|in|between|under|above|on|at|to)\s+.+?)\s+with the (?:left|right) arm\.?$",
        re.I)
    for card in cards:
        for arm in ("left", "right"):
            lane = card.get(arm)
            if not lane or lane.get("primitive") not in {"Carry", "Place"} or lane.get("destination"):
                continue
            text = str(lane.get("instruction") or "")
            relation = "at"
            relation_clause = None
            destination = next((match.group(1).strip().rstrip(".") for pattern in patterns
                                if (match := pattern.search(text))), None)
            if destination is None and (match := place_relation.search(text)):
                relation_clause = match.group(1).strip().rstrip(".")
                relation, destination = relation_clause.split(maxsplit=1)
            away = re.search(r"\baway from (.+?) with the (?:left|right) arm\.?$", text, re.I)
            if destination is None and away:
                destination = f"a clearance position away from {away.group(1).strip().rstrip('.')}"
            if not destination:
                raise ValueError(f"TRANSPORT_DESTINATION_UNRESOLVED:{card['interval']}:{arm}:{text}")
            lane["destination"] = {"referring_expression": destination}
            if lane["primitive"] == "Carry":
                lane["position_goal"] = {"instruction": f"reach {destination} while retaining control"}
            else:
                lane["placement_relation"] = {"instruction": relation_clause or f"at {destination}"}
                lane["reference_relation"] = relation
            lane["annotation_status"] = "V11_NATIVE_DESTINATION_GROUNDED"
            counts["transport_destinations_grounded"] += 1


def _strict_audit(cards: list[dict[str, Any]]) -> None:
    for index, card in enumerate(cards):
        handovers = [(arm, card.get(arm)) for arm in ("left", "right")
                     if (card.get(arm) or {}).get("primitive") == "Handover"]
        if handovers:
            if len(handovers) != 2 or card.get("dependency") != "handover":
                raise ValueError(f"HANDOVER_INTERVAL_MISMATCH:{index}")
            identities = {(lane.get("transfer_id"), lane.get("giver_arm"), lane.get("receiver_arm"))
                          for _, lane in handovers}
            if len(identities) != 1 or None in next(iter(identities)):
                raise ValueError(f"HANDOVER_ROLE_MISMATCH:{index}:{identities}")
            target_ids = set()
            for _, lane in handovers:
                target = lane.get("target") or {}
                target_ids.add(target.get("instance_uid") or target.get("instance_id")
                               if isinstance(target, dict) else target)
            if len(target_ids) != 1 or None in target_ids:
                raise ValueError(f"HANDOVER_TARGET_MISMATCH:{index}:{target_ids}")
        for arm in ("left", "right"):
            lane = card.get(arm)
            if lane and lane.get("primitive") in {"Carry", "Place"} and not lane.get("destination"):
                raise ValueError(f"TRANSPORT_DESTINATION_MISSING:{index}:{arm}")
        if index and cards[index - 1]["interval"][1] + 1 != card["interval"][0]:
            raise ValueError(f"TIMELINE_GAP:{index}")
        if index:
            prior = cards[index - 1]
            if ((_dependency(prior), _lane_signature(prior.get("left")), _lane_signature(prior.get("right")))
                    == (_dependency(card), _lane_signature(card.get("left")), _lane_signature(card.get("right")))):
                raise ValueError(f"ADJACENT_DUPLICATE_COMPOSITION:{index}")


def _step(card: dict[str, Any]) -> dict[str, Any]:
    payload = {"schema_version": "11.0", "ontology": ONTOLOGY,
               "instruction_template": "primitivewam.bimanual_composition/v2",
               "dependency": _dependency(card),
               "left": _project_lane(card.get("left"), "left"),
               "right": _project_lane(card.get("right"), "right"),
               "local_execution_goal": card["exact_wam_instruction"]}
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    payload["step_id"] = hashlib.sha256(canonical.encode()).hexdigest()
    return payload


def transform_record(source: dict[str, Any], *, validate_source: bool = True) -> tuple[dict[str, Any], dict[str, int]]:
    record = deepcopy(source)
    cards = record["cards"]
    counts = Counter()
    local_source = Path("data/datasets/bicoord_source") / record["task"] / "demo_clean/data" / f'episode{record["episode"]}.hdf5'
    if validate_source and (not local_source.is_file() or sha256(local_source) != record["source_sha256"]):
        raise ValueError(f"source hash/path mismatch: {local_source}")
    annotation_source = local_source
    annotation_source_sha256 = record["source_sha256"]
    latest_source = Path("data/datasets/bicoord_new") / record["task"] / "demo_clean/data" / f'episode{record["episode"]}.hdf5'
    camera_source = local_source
    camera_source_sha256 = annotation_source_sha256
    if validate_source:
        if not latest_source.is_file():
            raise ValueError(f"bicoord_new episode missing from strict v11 scope: {latest_source}")
        with h5py.File(local_source, "r") as old_handle, h5py.File(latest_source, "r") as new_handle:
            old_action = np.asarray(old_handle["/joint_action/vector"])
            new_action = np.asarray(new_handle["/joint_action/vector"])
            if old_action.shape != new_action.shape or not np.array_equal(old_action, new_action):
                raise ValueError(f"bicoord_new action mismatch: {latest_source}")
            for dataset in ("/observation/head_camera/rgb", "/observation/left_camera/rgb",
                            "/observation/right_camera/rgb"):
                if dataset not in new_handle or len(new_handle[dataset]) != len(new_action):
                    raise ValueError(f"bicoord_new camera/frame mismatch: {latest_source}:{dataset}")
        camera_source = latest_source
        camera_source_sha256 = sha256(latest_source)
        counts["episodes_using_bicoord_new_rgb"] += 1
    _normalize_tool_effects(cards, counts)
    _ground_transport_destinations(cards, counts)
    for arm in ("left", "right"):
        # A wait while already committed to the same final placement is an
        # internal phase of Place, not an independently requested Hold.  Fold
        # only the immediately preceding same-object/same-Skill Hold; Hold used
        # by Pour, tooling, or another goal remains untouched.
        runs = semantic_runs(cards, arm)
        for position, run in enumerate(runs):
            if run["lane"].get("primitive") != "Place" or position == 0:
                continue
            prior = runs[position - 1]
            if (prior["lane"].get("primitive") == "Hold"
                    and same_control_goal(prior["lane"], run["lane"])):
                for index in prior["indices"]:
                    _apply_place_contract(cards[index][arm], run["lane"])
                counts["hold_runs_folded_into_place"] += 1
                counts["lane_cards_relabelled"] += len(prior["indices"])
        for run in semantic_runs(cards, arm):
            if run["lane"].get("primitive") != "Carry":
                continue
            terminal = _terminal_place(cards, run, arm)
            if terminal is None:
                counts["carry_retained_intermediate_or_nonplace"] += 1
                continue
            for index in run["indices"]:
                _apply_place_contract(cards[index][arm], terminal)
            counts["carry_runs_folded_into_place"] += 1
            counts["lane_cards_relabelled"] += len(run["indices"])
    if any((card.get(arm) or {}).get("primitive") == "Handover"
           for card in cards for arm in ("left", "right")):
        if not local_source.is_file():
            raise ValueError(f"handover event source missing: {local_source}")
        cards = _resegment_handovers(cards, local_source, counts)
    if record["task"] == "exchange_mics":
        _repair_exchange_mics_ownership(cards, counts)
    _repair_model_visible_semantics(cards, record["task"], counts)
    cards = _coalesce(cards, counts)
    record["cards"] = cards
    _bind_skills(record, cards)
    _bind_native_evidence(record, cards, local_source)
    _strict_audit(cards)
    for index, card in enumerate(cards):
        card["card"] = index
        card["dependency"] = _dependency(card)
        card["exact_wam_instruction"] = _render(card)
        card["step"] = _step(card)
        card["executable_condition"] = card["exact_wam_instruction"]
        card["skill_instruction"] = card.get("stage_instruction")
        card["origin"] = "bicoord_native_stage_trajectory_v11"
        card["contract_issues"] = instruction_issues(card["step"])
        forbidden_protocol_text = (
            "then release", "leave it stable", "release each placed object",
            "stable control", "retaining control", "parallel action completes",
            "maintaining their shared control", "the target container", "and transfer the contents",
        )
        found = [phrase for phrase in forbidden_protocol_text
                 if phrase in card["exact_wam_instruction"].lower()]
        if found:
            raise ValueError(
                f"PROTOCOL_PROSE_IN_INSTRUCTION:{record['id']}:{card['interval']}:{found}")
        if "handover area" in card["exact_wam_instruction"].lower():
            raise ValueError(f"GENERIC_HANDOVER_AREA_FORBIDDEN:{record['id']}:{card['interval']}")
        if any((card.get(arm) or {}).get("primitive") == "Grasp"
               for arm in ("left", "right")) and "grasp" in card["exact_wam_instruction"].lower():
            raise ValueError(f"GRASP_WORDING_NOT_PICK_UP:{record['id']}:{card['interval']}")
    record["annotation_source"] = str(annotation_source)
    record["annotation_source_sha256"] = annotation_source_sha256
    record["source"] = str(camera_source)
    record["source_sha256"] = camera_source_sha256
    record["rgb_source_policy"] = ("BICOORD_NEW_ONLY_ACTION_EXACT_MATCH" if validate_source
                                   else "UNVALIDATED_TEST_SOURCE")
    for ref in record.get("cameras", {}).values():
        ref["source"] = str(camera_source)
    record["schema"] = "primitivewam-v11-bicoord-annotation/v1"
    record["ontology"] = ONTOLOGY
    record["issues"] = sorted(set(record.get("issues", [])) | {"V11_HUMAN_REVIEW_REQUIRED"})
    record["changes"] = [{"kind": "ONTOLOGY_RESTRUCTURE", "counts": dict(counts),
                          "source": "hash-matched BiCoord native stage and trajectory reconstruction"}]
    record["window_candidates"] = windows({"id": record["id"], "cards": record["cards"]})
    record["gates"] = dict(record.get("gates", {}), timeline="PASS", semantics="NEEDS_HUMAN_REVIEW",
                           image_text_review="NOT_RUN", release="BLOCKED")
    return record, dict(counts)


def _sample_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    refs = [record["cameras"][key] for key in ("external_rgb", "left_wrist_rgb", "right_wrist_rgb")]
    split = split_for(record["task"], record["episode"])
    rows = []
    for number, window in enumerate(record["window_candidates"]):
        card = record["cards"][window["card"]]
        frame, valid = window["frame_index"], window["valid_length"]
        step = card["step"]
        rows.append({"schema": "primitivewam-v11-dataset-record", "schema_version": "11.0",
            "sample_id": f'{record["id"]}__w{number}', "benchmark_origin": "bicoord",
            "task": record["task"], "episode": record["episode"], "source_variant": "clean",
            "episode_id": record["id"], "global_lineage_id": f'bicoord:{record["task"]}:clean:{record["episode"]}',
            "split": split, "training_eligible": False, "card": window["card"], "frame_index": frame,
            "composition_interval": card["interval"], "wam_condition": card["exact_wam_instruction"],
            "step": step, "model_visible": {"rgb_refs": refs, "proprio_ref": {
                "source": record["source"], "dataset": "/joint_action/vector", "frame": frame, "shape": [14]}, "step": step},
            "target": {"action_ref": {"source": record["source"], "dataset": "/joint_action/vector",
                "start": frame + 1, "valid_length": valid, "horizon": 32, "dimension": 14,
                "index_semantics": "native_joint_action[t+1]"}, "prefix_valid_mask": window["action_mask"]},
            "video_target": {"requested_frames": list(range(frame, frame + 33, 4)),
                "source_frames": [min(value, card["interval"][1]) for value in range(frame, frame + 33, 4)],
                "prefix_valid_mask": [int(value <= card["interval"][1]) for value in range(frame, frame + 33, 4)],
                "shape": [3, 9, 384, 320], "includes_current_observation": True},
            "sampling_bucket": window["sampling_bucket"], "sampling_memberships": window["sampling_memberships"],
            "instruction_renderer_contract": ONTOLOGY,
            "provenance": {"source_hdf5": record["source"], "source_sha256": record["source_sha256"],
                "source_dataset": ("data/datasets/bicoord_new" if "bicoord_new" in record["source"]
                                   else "data/datasets/bicoord_source"),
                "annotation_source_hdf5": record["annotation_source"],
                "annotation_source_sha256": record["annotation_source_sha256"],
                "rgb_source_policy": record["rgb_source_policy"],
                "annotation_schema": record["schema"]}})
    return rows


def _registry(source: Path) -> dict[str, Any]:
    registry = json.loads(source.read_text())
    registry["registry_id"] = "primitivewam-v11-control-goal-library-v2"
    registry["capability_acceptance"] = "NEEDS_HUMAN_REVIEW"
    definitions = {row["name"]: row for row in registry["primitives"]}
    definitions["Grasp"]["goal"] = "Establish and verify stable control of the target; no destination transport"
    definitions["Carry"]["goal"] = "Move a controlled target to an independently useful intermediate destination and retain control"
    definitions["Place"]["goal"] = "Move a controlled target to its final relation, establish it, release, and stabilize"
    return registry


def build(source_annotations: Path, output: Path, *, replace: bool = False,
          selected_tasks: tuple[str, ...] = UNAMBIGUOUS_TASKS,
          source_release: Path = Path("data/datasets/primitivewam_9")) -> dict[str, Any]:
    source_annotations, output = Path(source_annotations), Path(output)
    all_paths = sorted(source_annotations.glob("*/annotations/episode*.json"))
    all_tasks = sorted({path.parent.parent.name for path in all_paths})
    if len(all_paths) != 1800 or len(all_tasks) != 18:
        raise ValueError(f"expected 1800 episodes/18 tasks, got {len(all_paths)}/{len(all_tasks)}")
    unknown = sorted(set(selected_tasks) - set(all_tasks))
    if unknown:
        raise ValueError(f"unknown selected tasks: {unknown}")
    selected_paths = [path for path in all_paths if path.parent.parent.name in selected_tasks]
    if not selected_paths or any(sum(path.parent.parent.name == task for path in selected_paths) != 100
                                 for task in selected_tasks):
        raise ValueError("selected source scope must contain exactly 100 episodes per task")
    paths = [path for path in selected_paths if (Path("data/datasets/bicoord_new")
             / path.parent.parent.name / "demo_clean/data" / f"{path.stem}.hdf5").is_file()]
    if any(not any(path.parent.parent.name == task for path in paths) for task in selected_tasks):
        raise ValueError("every selected task must retain at least one bicoord_new episode")
    if output.exists() and not replace:
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{output.name}.', dir=output.parent))
    try:
        annotations = staging / "annotations"
        annotations.mkdir()
        audit = Counter()
        records = []
        split_counts, task_counts, primitive_counts = Counter(), Counter(), Counter()
        samples_path = staging / "samples.jsonl"
        with samples_path.open("w", encoding="utf-8") as sample_stream:
            for path in paths:
                record, counts = transform_record(json.loads(path.read_text()))
                audit.update(counts)
                destination = annotations / record["task"] / f'episode{record["episode"]}.json'
                destination.parent.mkdir(exist_ok=True)
                write_json(destination, record)
                rows = _sample_rows(record)
                for row in rows:
                    sample_stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
                    split_counts[row["split"]] += 1
                    task_counts[row["task"]] += 1
                    for arm in ("left", "right"):
                        lane = row["step"].get(arm)
                        if lane:
                            primitive_counts[lane["primitive"]] += 1
                records.append(record)
        registry = _registry(Path(source_release) / "registries.json")
        write_json(staging / "registries.json", registry)
        write_json(staging / "ontology_contract.json", {"schema": ONTOLOGY,
            "status": "CANDIDATE_NEEDS_HUMAN_REVIEW", "definitions": BOUNDARY_CONTRACT,
            "generic_move_primitive": False})
        write_json(staging / "review_records.json", {"schema": "primitivewam-v11-review-records/v1",
            "status": "NEEDS_HUMAN_REVIEW", "episodes": records})
        write_json(staging / "lineage.json", {"episodes": [{"task": r["task"], "episode": r["episode"],
            "id": r["id"], "lineage": f'bicoord:{r["task"]}:clean:{r["episode"]}',
            "source": r["source"], "source_sha256": r["source_sha256"],
            "annotation_source": r["annotation_source"],
            "annotation_source_sha256": r["annotation_source_sha256"],
            "rgb_source_policy": r["rgb_source_policy"]} for r in records]})
        copy_verified_file(Path(source_release) / "normalization.json", staging / "normalization.json")
        excluded = [{"task": task, "episodes": 100, "disposition": "DEFERRED_AMBIGUOUS",
                     "reason": DEFERRED_TASKS.get(task, "not selected for this explicit partial build")}
                    for task in all_tasks if task not in selected_tasks]
        missing_new = Counter(path.parent.parent.name for path in selected_paths if path not in paths)
        scope = {"raw_tasks": all_tasks, "raw_episodes": len(all_paths),
                 "included_tasks": list(selected_tasks), "included_episodes": len(paths),
                 "selection_policy": "explicit fail-closed v11 task whitelist intersected with bicoord_new availability",
                 "excluded_missing_bicoord_new_episodes": dict(sorted(missing_new.items())),
                 "acceptance": {task: TASK_SCOPE_RATIONALE.get(task, "explicit operator selection")
                                for task in selected_tasks},
                 "excluded": excluded}
        write_json(staging / "scope_audit.json", {"schema": "primitivewam-v11-scope-audit/v1",
            "status": "PASS_PARTIAL_SCOPE", **scope})
        write_json(staging / "transformation_audit.json", {"schema": "primitivewam-v11-transformation-audit/v2",
            "status": "PASS_STRUCTURAL_NEEDS_HUMAN_REVIEW",
            "source_dataset": "data/datasets/bicoord_new",
            "annotation_validation_dataset": "data/datasets/bicoord_source",
            "episodes": len(records), "tasks": len(task_counts), "samples": sum(split_counts.values()),
            "split_counts": dict(split_counts), "task_counts": dict(sorted(task_counts.items())),
            "primitive_sample_counts": dict(sorted(primitive_counts.items())), "changes": dict(audit),
            "ontology": {"Grasp": "stable control", "Place": "final transport, relation, release, stability",
                         "Carry": "independent intermediate transport; retains control"}})
        manifest = {"schema": SCHEMA, "schema_version": "11.0", "status": "NEEDS_HUMAN_REVIEW",
            "training_authorized": False, "created_at": datetime.now(timezone.utc).isoformat(),
            "source_dataset": "data/datasets/bicoord_new",
            "annotation_validation_dataset": "data/datasets/bicoord_source",
            "rgb_source_policy": "bicoord_new only after exact action/frame validation; missing episodes excluded",
            "source_annotation_evidence": project_path(source_annotations),
            "source_annotations": project_path(source_annotations),
            "source_release": project_path(source_release),
            "ontology": ONTOLOGY, "benchmark_origins": ["bicoord"], "tasks": len(task_counts),
            "episodes": len(records), "samples": sum(split_counts.values()), "split_counts": dict(split_counts),
            "scope": scope,
            "sampling": POLICY, "dataset_hash": sha256(samples_path), "review_records": "review_records.json",
            "review_registry": "registries.json", "normalization": "normalization.json",
            "release_gates": {"source_lineage": "PASS", "ontology_transform": "PASS_STRUCTURAL",
                "lineage_split": "PASS", "visual_review_render": "NOT_RUN", "human_review": "NOT_RUN",
                "reader_smoke": "NOT_RUN", "training_smoke": "NOT_RUN", "publication": "BLOCKED"}}
        manifest["artifacts_sha256"] = {name: sha256(staging / name) for name in (
            "samples.jsonl", "registries.json", "review_records.json", "lineage.json",
            "normalization.json", "ontology_contract.json", "scope_audit.json", "transformation_audit.json")}
        write_json(staging / "dataset_manifest.json", manifest)
        if output.exists():
            prior = json.loads((output / "dataset_manifest.json").read_text())
            if (not str(prior.get("schema", "")).startswith("primitivewam-v11-bicoord-")
                    or prior.get("training_authorized")):
                raise ValueError("refusing to replace unrelated or released dataset")
            shutil.rmtree(output)
        staging.rename(output)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
