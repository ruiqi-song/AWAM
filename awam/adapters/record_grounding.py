"""Ground released benchmark records into private physical evaluation contracts."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from awam.adapters.bicoord.record_bindings import (
    REGISTERED_BICOORD_TASKS,
    resolve_bicoord_reference,
)
from awam.adapters.robotwin.actor_bindings import _arm_for
from awam.contracts.termination import termination_contract
from awam.contracts.primitive import SEMANTIC_TO_NATIVE
from awam.execution.request import PrimitiveInstructionRenderer
from awam.memory.bindings import load_task_binding_row


def _identifier(value):
    if isinstance(value, dict):
        return value.get("instance_id") or value.get("object_id") or value.get("id")
    return value


def ground_record(record, registry, actors, task: str | None = None):
    """Rebind episode annotations to actors in this reset without changing semantics."""
    primitive = record["type"]
    mode = record["interaction_mode"]
    # Legacy physical rows collapse homogeneous dual Hold into one
    # ``dual_independent`` record, but Hold's termination contract is lane
    # local.  Project the already released left/right lanes exactly as we do
    # for heterogeneous mixed rows instead of inventing singular object/arm
    # arguments.
    lane_projected = mode == "bimanual_mixed" or (
        mode == "dual_independent"
        and primitive not in {"grasp", "lift", "move", "place"}
    )
    if lane_projected:
        released = record.get("released_step") or {}
        lane_specs = {}
        for side in ("left", "right"):
            lane = released.get(side)
            if not lane:
                continue
            v4 = lane["primitive"]
            target = lane.get("target") or lane.get("source") or lane.get("target_part")
            if not isinstance(target, dict) or not target.get("instance_id"):
                raise ValueError(f"mixed {side} lane lacks target identity")
            reference = (
                lane.get("support")
                if v4 == "Lift"
                else (
                    lane.get("receiver_container")
                    if v4 == "Pour"
                    else lane.get("destination") or lane.get("reference")
                )
            )
            arguments = {"object": target["instance_id"], "arm": side}
            if isinstance(reference, dict) and reference.get("instance_id"):
                arguments["target"] = reference["instance_id"]
            if v4 == "Push":
                tool = lane.get("tool")
                affected = arguments["object"]
                if isinstance(tool, dict) and tool.get("instance_id"):
                    arguments["object"] = tool["instance_id"]
                arguments["target"] = affected
            if v4 == "Lift" and arguments.get("target"):
                arguments["support"] = arguments["target"]
            if v4 == "Press":
                arguments.setdefault("target", arguments["object"])
            if SEMANTIC_TO_NATIVE[v4] == "move" and "target" not in arguments:
                # Handover approach/coordination rows are intentionally
                # undirected in the released program.  Object identity means
                # one bounded model chunk followed by mandatory re-observation;
                # it is not a fabricated geometric destination.
                arguments["target"] = arguments["object"]
            if v4 == "Handover":
                arguments.update(
                    source_arm=lane.get("giver_arm"),
                    target_arm=lane.get("receiver_arm"),
                )
            lane_specs[side] = {
                "primitive": SEMANTIC_TO_NATIVE[v4],
                "interaction_mode": "single_arm",
                "arguments": arguments,
                "argument_anchors": {
                    "object": (
                        lane.get("tool")
                        if v4 == "Push" and lane.get("tool")
                        else target
                    ),
                    "target": (target if v4 == "Push" else reference),
                },
                "released_lane": lane,
                "termination": termination_contract(
                    SEMANTIC_TO_NATIVE[v4], arguments, "single_arm"
                ),
            }
        return {
            "primitive_id": record["primitive_id"],
            "primitive": "bimanual_mixed",
            "condition_primitive": primitive,
            "interaction_mode": "bimanual_mixed",
            "arguments": {},
            "lane_specs": lane_specs,
            "condition": record["released_wam_condition"],
            "termination": {
                "contract": "awam/mixed-shadow/v1",
                "predicate": "all_lane_predicates",
                "lane_contracts": {
                    side: spec["termination"] for side, spec in lane_specs.items()
                },
            },
        }
    raw_arguments = deepcopy(record["arguments"])
    arguments = {name: _identifier(value) for name, value in raw_arguments.items()}
    released = record.get("released_step") or {}
    if (
        arguments.get("target") is None
        and mode == "bimanual_same_object"
        and primitive in {"move", "place", "pour"}
    ):
        lane_references = []
        for side in ("left", "right"):
            lane = released.get(side) or {}
            reference = (
                lane.get("support")
                if lane.get("primitive") == "Lift"
                else (
                    lane.get("receiver_container")
                    if lane.get("primitive") == "Pour"
                    else lane.get("destination") or lane.get("reference")
                )
            )
            if isinstance(reference, dict) and reference.get("instance_id"):
                lane_references.append(reference)
        reference_ids = {value["instance_id"] for value in lane_references}
        if len(reference_ids) == 1:
            raw_arguments["target"] = lane_references[0]
            arguments["target"] = lane_references[0]["instance_id"]
    if primitive == "move" and arguments.get("target") is None:
        # Same-object handover approach rows have no spatial destination in
        # the released expert program.  Keep their bounded-chunk semantics
        # aligned with the mixed-lane binder and re-observe after execution.
        arguments["target"] = arguments.get("object")
    if task == "beat_block_hammer" and primitive in {
        "press",
        "strike",
        "tool_manipulate",
    }:
        # The released review fallback stores the affected block as `object`,
        # while the executable Strike contract names both tool and target.
        # Recover the unique hammer from the same released registry; never
        # reintroduce synthetic hammer_0/block_0 identities.
        target_id = arguments.get("object")
        hammer_ids = [
            row["instance_id"]
            for row in registry
            if row.get("category") == "hammer" and row.get("instance_id") in actors
        ]
        if target_id is None or len(hammer_ids) != 1:
            raise ValueError(
                "released hammer Strike lacks unique tool/target grounding"
            )
        arguments["object"], arguments["target"] = hammer_ids[0], target_id
    elif primitive == "press" and arguments.get("target") is None:
        # Direct presses use the same grounded actor as effector target.
        arguments["target"] = arguments.get("object")
    elif primitive == "push" and arguments.get("target") is None:
        lane = next(
            (released.get(side) for side in ("left", "right") if released.get(side)), {}
        )
        affected = arguments.get("object")
        tool = lane.get("tool") if isinstance(lane, dict) else None
        if isinstance(tool, dict) and tool.get("instance_id"):
            raw_arguments["object"] = tool
            arguments["object"] = tool["instance_id"]
        raw_arguments["target"] = (
            lane.get("target")
            if isinstance(lane, dict)
            else raw_arguments.get("object")
        )
        arguments["target"] = affected
    object_id = arguments.get("object")
    if mode == "single_arm":
        # Tool use is assigned from the affected target side, not from a
        # historical synthetic ID.  Released bindings retain native actor IDs.
        actor_id = (
            (arguments.get("target") or object_id)
            if task == "beat_block_hammer"
            else object_id
        )
        arm_actor = actors[actor_id]
        arguments["arm"] = _arm_for(arm_actor, task)
    elif mode == "handover":
        arguments["source_arm"] = _arm_for(actors[object_id])
        arguments["target_arm"] = (
            "right" if arguments["source_arm"] == "left" else "left"
        )
    elif mode == "dual_independent" and primitive == "place":
        # Released V4 stores each lane's destination on the bimanual step,
        # whereas the legacy physics record only carried the two objects.
        # Bind those reviewed identities before validating termination; do not
        # synthesize a shared target from language or geometry.
        for side in ("left", "right"):
            lane = (released or {}).get(side) or {}
            anchor = lane.get("destination") or lane.get("reference")
            if not isinstance(anchor, dict) or not anchor.get("instance_id"):
                raise ValueError(
                    f"released dual Place lacks {side} destination identity"
                )
            arguments[f"{side}_target"] = anchor["instance_id"]
    condition_primitive = primitive
    # RoboTwin/Faster-WAM demonstrations express transport and release as one
    # grounded place tool. XPrimitive splits that tool into move/place and the
    # executor truncates the same condition at the earlier move predicate.
    if primitive == "move" and arguments.get("relation") in {"at", "onto"}:
        condition_primitive = "place"
    condition = record.get(
        "released_wam_condition"
    ) or PrimitiveInstructionRenderer().render(
        condition_primitive, arguments, registry, mode
    )
    termination = termination_contract(
        primitive,
        arguments,
        mode,
        predicate_override=record.get("termination_predicate"),
        predicate_parameters=record.get("termination_parameters"),
    )
    return {
        "primitive_id": record["primitive_id"],
        "primitive": primitive,
        "condition_primitive": condition_primitive,
        "interaction_mode": mode,
        "arguments": arguments,
        "condition": condition,
        "argument_anchors": {
            name: value
            for name, value in raw_arguments.items()
            if isinstance(value, dict)
        },
        "released_step": released,
        "target_pose_attribute": record.get("target_pose_attribute"),
        "target_resolver": record.get("target_resolver"),
        "object_functional_point": record.get("object_functional_point"),
        "target_functional_point": record.get("target_functional_point"),
        "termination": termination,
    }


def _target_binding(task: str, env, spec, actors):
    if spec.get("interaction_mode") == "bimanual_mixed":
        return None, None
    if spec.get("interaction_mode") == "dual_independent":
        released = spec.get("released_step") or {}
        object_ids = {
            "left": spec["arguments"].get("left_object"),
            "right": spec["arguments"].get("right_object"),
        }
        targets, xyz = {}, {}
        for side, object_id in object_ids.items():
            lane = released.get(side) or {}
            anchor = (
                lane.get("support")
                if lane.get("primitive") == "Lift"
                else (
                    lane.get("receiver_container")
                    if lane.get("primitive") == "Pour"
                    else lane.get("destination") or lane.get("reference")
                )
            )
            if not isinstance(anchor, dict):
                continue
            actor, position = _resolve_target_anchor(
                task, env, object_id, anchor, actors, spec
            )
            if actor is not None:
                targets[object_id] = actor
            if position is not None:
                xyz[object_id] = position
        return (targets or None), (xyz or None)
    target_id = spec["arguments"].get("target")
    if not target_id:
        return None, None
    if target_id == "table_center":
        return None, (
            [float(value) for value in env.block1_target_pose[:3]]
            if "block" in task
            else [float(value) for value in env.bowl1_target_pose[:3]]
        )
    if target_id not in actors:
        resolver = spec.get("target_resolver")
        if resolver == "left_eef_pose_v1":
            pose = np.asarray(env.robot.get_left_ee_pose(), dtype=np.float64)
            return None, [float(value) for value in pose[:3]]
        if resolver == "playingcards_outward_displacement_v1":
            object_id = spec["arguments"]["object"]
            pose = np.asarray(actors[object_id].get_pose().p, dtype=np.float64).copy()
            pose[0] += 0.3 if pose[0] > 0 else -0.3
            return None, [float(value) for value in pose[:3]]
        pose_attribute = spec.get("target_pose_attribute")
        if pose_attribute:
            pose = getattr(env, pose_attribute)
            values = pose.p if hasattr(pose, "p") else pose
            # A pose-only goal still has a physical support when the native
            # task declares one. Preserve the exact goal coordinates while
            # retaining that actor for contact classification.
            support_attributes = {
                ("move_stapler_pad", "semantic-reference:pad", "pad_pose"): "pad",
                ("place_fan", "semantic-reference:pad", "target_pose"): "pad",
                ("place_mouse_pad", "semantic-reference:pad", "target_pose"): "target",
            }
            support_attribute = support_attributes.get(
                (task, target_id, pose_attribute)
            )
            support = getattr(env, support_attribute) if support_attribute else None
            return support, [float(value) for value in values[:3]]
        anchor = spec.get("argument_anchors", {}).get("target", {})
        actor, position = _resolve_target_anchor(
            task, env, spec["arguments"].get("object"), anchor, actors, spec
        )
        if actor is not None or position is not None:
            return actor, position
        raise ValueError(
            f"target {target_id!r} has no runtime actor or source-declared position"
        )
    target = actors[target_id]
    if spec.get("target_functional_point") is not None:
        pose = target.get_functional_point(spec["target_functional_point"], "pose")
        if pose is None:
            raise ValueError("missing declared target functional point")
        return target, [float(value) for value in pose.p[:3]]
    if task == "handover_block":
        # RoboTwin evaluates this task at the blue target's functional point,
        # not at its actor origin.  The two differ by roughly 10.5 cm in Z.
        # Falling back to the origin previously let that fixed offset dominate
        # Carry/Place progress and caused a physically valid handover prefix to
        # run into the next ownership phase.
        pose = target.get_functional_point(1, "pose")
        if pose is None:
            raise ValueError("handover target lacks required functional point 1")
        return target, [float(value) for value in pose.p[:3]]
    if task in {"beat_block_hammer", "stack_blocks_two", "stack_blocks_three"}:
        functional = target.get_functional_point(1, "pose")
        # Some randomized RoboTwin assets expose the semantic actor but omit
        # the optional functional-point annotation. The actor pose is still a
        # real, grounded target and is the conservative physical fallback.
        point = functional.p if functional is not None else target.get_pose().p
        return target, [float(value) for value in point[:3]]
    return target, [float(value) for value in target.get_pose().p[:3]]


def _resolve_target_anchor(task: str, env, object_id: str | None, anchor, actors, spec):
    """Resolve only source-declared live actors/poses for one released lane."""
    if not isinstance(anchor, dict):
        return None, None
    target_id = anchor.get("instance_id")
    if target_id in actors:
        actor = actors[target_id]
        return actor, [float(value) for value in actor.get_pose().p[:3]]
    # Released v8 rows intentionally retain semantic reference identities.
    # Bind those identities to reset-local actors/poses declared by the native
    # task implementation.  This is execution-adapter glue only: it does not
    # change the released object wording, Primitive, arm, or model condition.
    native_references = {
        ("move_stapler_pad", "semantic-reference:pad"): ("pad", None),
        ("place_a2b_left", "semantic-reference:soap_bar"): ("target_object", None),
        ("place_a2b_right", "semantic-reference:green_car_shaped_toycar"): (
            "target_object",
            None,
        ),
        ("place_container_plate", "semantic-reference:plate"): ("plate", 0),
        ("place_empty_cup", "semantic-reference:coaster"): ("coaster", 0),
        ("place_phone_stand", "semantic-reference:phone_stand"): ("stand", 0),
        ("put_bottles_dustbin", "semantic-reference:dustbin"): ("dustbin", None),
        ("stack_bowls_two", "semantic-reference:first_bowl"): ("bowl1", None),
    }
    native = native_references.get((task, target_id))
    if native is not None:
        attribute, functional_point = native
        actor = getattr(env, attribute)
        if functional_point is None:
            values = actor.get_pose().p
        else:
            pose = actor.get_functional_point(functional_point, "pose")
            values = pose.p if hasattr(pose, "p") else pose
        return actor, [float(value) for value in values[:3]]
    holding_positions = {
        (
            "pick_dual_bottles",
            "semantic-reference:raised_left_holding_position_front_robot",
        ): "left_target_pose",
        (
            "pick_dual_bottles",
            "semantic-reference:raised_right_holding_position_front_robot",
        ): "right_target_pose",
    }
    pose_attribute = holding_positions.get((task, target_id))
    if pose_attribute is not None:
        values = getattr(env, pose_attribute)
        return None, [float(value) for value in values[:3]]
    position = anchor.get("position_m")
    if isinstance(position, list) and len(position) >= 3:
        return None, [float(value) for value in position[:3]]
    if task in REGISTERED_BICOORD_TASKS:
        actor, position = resolve_bicoord_reference(
            task, env, object_id, anchor, actors
        )
        if actor is not None or position is not None:
            return actor, position
    pose_attribute = spec.get("target_pose_attribute")
    candidates = [pose_attribute] if pose_attribute else []
    # Mixed released rows retain object identity but not the legacy per-row
    # pose attribute. Recover the native attribute through the reviewed actor
    # binding (for example block1 -> block1_target_pose).
    if object_id:
        try:
            native_attribute = (
                load_task_binding_row(task).get("actor_attributes", {}).get(object_id)
            )
        except Exception:
            native_attribute = None
        if isinstance(native_attribute, str):
            candidates.append(f"{native_attribute}_target_pose")
    if anchor.get("anchor_kind") == "goal_region":
        candidates.extend(("middle_pos", "target_pose"))
    for name in candidates:
        if name and hasattr(env, name):
            pose = getattr(env, name)
            values = pose.p if hasattr(pose, "p") else pose
            if len(values) >= 3:
                return None, [float(value) for value in values[:3]]
    return None, None


def _object_bindings(spec, actors):
    args, mode = spec["arguments"], spec["interaction_mode"]
    if mode == "bimanual_mixed":
        result = {}
        for lane in spec["lane_specs"].values():
            result.update(_object_bindings({**lane, "task": spec.get("task")}, actors))
        return result
    if mode == "dual_independent":
        ids = (args["left_object"], args["right_object"])
    else:
        ids = (args["object"],)
    bindings = {identifier: actors[identifier] for identifier in ids}
    if spec.get("object_functional_point") is not None:
        return {
            identifier: (actor, spec["object_functional_point"])
            for identifier, actor in bindings.items()
        }
    # RoboTwin moves these tools/blocks by functional point 0 rather than by
    # the actor origin. Termination must measure the same physical point.
    if spec.get("task") in {
        "beat_block_hammer",
        "stack_blocks_two",
        "stack_blocks_three",
        "handover_block",
    }:
        bindings = {identifier: (actor, 0) for identifier, actor in bindings.items()}
    return bindings
