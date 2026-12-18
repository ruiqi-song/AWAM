"""Bind a RoboTwin episode's released Primitive identities to its current scene."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import re
from typing import Any, Mapping

import numpy as np

from awam.adapters.record_grounding import ground_record
from awam.adapters.robotwin.actor_bindings import _arm_for, bind_task_actors, prepare_native_task_evaluator
from awam.contracts.conditions import GOAL_FIELDS, expression
from awam.contracts.primitive import (ObjectAnchor, PlannerSemanticStep,
    NATIVE_TO_SEMANTIC as TYPE_TO_V4, SEMANTIC_TO_NATIVE as _V4_TO_NATIVE)
from awam.adapters.robotwin.actor_bindings import project_point, spatial_names
from awam.contracts.termination import termination_contract
from awam.memory.bindings import load_task_records
from awam.planner.models.qwen_backend import PLANNER_CAMERAS


_PLANNER_PARAMETER_FIELDS = (
    "relation", "goal_relation", "goal", "orientation_goal", "motion_modifier",
    "hold_interval", "contents", "giver_arm", "receiver_arm", "transfer_id",
    "tool_id", "receiver_id", "reference_frame",
)

def _record_v4_types(record: Mapping[str, Any]) -> tuple[str, ...]:
    """Read Primitive identity from released V4 evidence, never from a task name."""
    released = record.get("released_step") or {}
    values = tuple(dict.fromkeys(
        lane["primitive"] for side in ("left", "right")
        if (lane := released.get(side))))
    if values:
        return values
    native = record.get("type")
    if native == "bimanual_mixed":
        raise ValueError("mixed record lacks released V4 lane identities")
    if native not in TYPE_TO_V4:
        raise ValueError(f"unsupported native Primitive type: {native}")
    return (TYPE_TO_V4[native],)


def _ground_directional_expression(expression: str, reachable_side: str) -> str:
    """Keep a released spatial referring expression true after reset.

    Homogeneous RoboTwin actors keep list identities while their randomized
    left/right positions may swap.  Lane migration without this projection
    creates contradictions such as ``upper-left ... with the right arm``.
    Only an already present directional token is projected; category-only
    names remain untouched and no new object semantics are invented.
    """
    if reachable_side not in {"left", "right"}:
        return expression
    opposite = "right" if reachable_side == "left" else "left"
    replacements = (
        (f"{opposite}most", f"{reachable_side}most"),
        (f"{opposite}-", f"{reachable_side}-"),
        (f"{opposite} ", f"{reachable_side} "),
    )
    result = expression
    for old, new in replacements:
        result = result.replace(old, new)
    return result


@dataclass
class RoboTwinEpisodeAdapter:
    task: str
    wrapper: Any
    seed: int

    def __post_init__(self):
        self.records, self.registry, self.source_episode = load_task_records(self.task)
        self.actors = bind_task_actors(self.task, self.wrapper.env)
        # Controller-role migration is resolved once from the reset state.
        # Recomputing it after a successful Carry lets the moved object's
        # world-x position rewrite the identity of later released lanes.
        self._reset_reachable_arms = {
            identifier: _arm_for(actor, self.task)
            for identifier, actor in self.actors.items()
        }
        prepare_native_task_evaluator(self.task, self.wrapper.env)
        if self.task == "open_laptop":
            # Native check_success expects play_once() to have populated this;
            # AWAM replaces play_once and therefore owns the same reset binding.
            lid_id = next((row["instance_id"] for row in self.registry
                           if row.get("category") == "laptop lid"), None)
            if lid_id not in self.actors:
                raise ValueError("open_laptop binding has no live lid actor")
            self.wrapper.env.arm_tag = _arm_for(self.actors[lid_id], self.task)
        self._handover_direction = None
        if self.task == "handover_block":
            block_id = next((row["instance_id"] for row in self.registry
                             if row["instance_id"] in self.actors and (
                                 row.get("category") == "block" or
                                 "block" in str(row.get(
                                     "referring_expression", "")).lower())), None)
            if block_id not in self.actors:
                raise ValueError("handover_block binding has no live block actor")
            source = "left" if float(self.actors[block_id].get_pose().p[0]) < 0 else "right"
            self._handover_direction = (source, "right" if source == "left" else "left")
        self._registry = {row["instance_id"]: row for row in self.registry}
        self._runtime_expressions = self._ground_runtime_expressions()
        self._released_shared_control_objects = set()
        released_control_sides: dict[str, set[str]] = {}
        for row in self.records:
            released = row.get("released_step") or {}
            for side in ("left", "right"):
                lane = released.get(side)
                if not lane:
                    continue
                target = lane.get("target") or lane.get("source") or lane.get("target_part")
                if isinstance(target, Mapping) and target.get("instance_id"):
                    released_control_sides.setdefault(target["instance_id"], set()).add(side)
            left, right = released.get("left"), released.get("right")
            if not left or not right:
                continue
            left_target = left.get("target") or left.get("source") or left.get("target_part")
            right_target = right.get("target") or right.get("source") or right.get("target_part")
            if (isinstance(left_target, Mapping) and isinstance(right_target, Mapping)
                    and left_target.get("instance_id") == right_target.get("instance_id")):
                self._released_shared_control_objects.add(left_target["instance_id"])
        # Some reviewed programs transfer one object between arms through a
        # Place→Grasp boundary rather than a simultaneous bimanual row.  The
        # complete released program is authoritative for those controller
        # roles; rewriting every lane to the object's reset-side arm destroys
        # the handoff and can create an instruction absent from the released
        # condition catalog.
        self._released_shared_control_objects.update(
            identifier for identifier, sides in released_control_sides.items()
            if len(sides) > 1)
        self._released_control_sides = released_control_sides

    def _ground_runtime_expressions(self) -> dict[str, str]:
        """Recompute released image-spatial identities on the live reset."""
        raw = self.wrapper.get_obs()["observation"]["head_camera"]
        intrinsic = raw["intrinsic_cv"]
        extrinsic = raw["extrinsic_cv"]
        height, width = np.asarray(raw["rgb"]).shape[:2]
        grouped: dict[str, list[str]] = {}
        for identifier, row in self._registry.items():
            if identifier in self.actors:
                grouped.setdefault(row.get("category", "object"), []).append(identifier)
        result = {}
        spatial = re.compile(
            r"\b(?:upper|lower|left|right|middle|uppermost|lowermost|leftmost|rightmost)"
        )
        for category, identifiers in grouped.items():
            if len(identifiers) < 2 or not all(spatial.search(
                    self._registry[name].get("referring_expression", ""))
                    for name in identifiers):
                continue
            try:
                points = {name: project_point(
                    self.actors[name].get_pose().p, intrinsic, extrinsic)
                          for name in identifiers}
                if any(not (0 <= xy[0] < width and 0 <= xy[1] < height)
                       for xy in points.values()):
                    continue
                result.update(spatial_names(
                    points, category, image_center_x=width / 2))
            except ValueError:
                continue
        return result

    def objects(self) -> dict[str, ObjectAnchor]:
        result = {}
        live_expressions = self.wrapper.instruction_provenance.get(
            "placeholder_expressions", {})
        live_info = self.wrapper.instruction_provenance.get("episode_info", {})

        def semantic_tokens(value: Any) -> set[str]:
            tokens = set(re.findall(r"[a-z0-9]+", str(value).lower()))
            return tokens - {"the", "a", "an", "object", "medium", "small",
                             "large", "with", "for", "of", "and"}

        # Some reviewed bindings use stable semantic IDs (for example
        # ``native_goal:can``) rather than RoboTwin's ``object_A`` placeholder.
        # Bind those IDs to the current official instruction phrase only when
        # there is a unique lexical role match; ambiguity remains fail-closed.
        semantic_live_expressions: dict[str, str] = {}
        for identifier, row in self._registry.items():
            source_tokens = semantic_tokens(" ".join((
                identifier.split(":")[-1], row.get("category", ""),
                row.get("referring_expression", ""))))
            scored = [(len(source_tokens & semantic_tokens(phrase)), phrase)
                      for phrase in live_expressions.values()]
            if scored:
                best = max(score for score, _ in scored)
                matches = {phrase for score, phrase in scored if score == best and score > 0}
                if len(matches) == 1:
                    semantic_live_expressions[identifier] = matches.pop()
        for identifier, row in self._registry.items():
            category = row.get("category", "runtime reference")
            expression = self._runtime_expressions.get(
                identifier, row.get("referring_expression", identifier))
            actor = self.actors.get(identifier)
            placeholder = identifier.removeprefix("native_instruction:")
            if placeholder.startswith("object_"):
                placeholder = placeholder.removeprefix("object_")
            if placeholder == identifier:
                actor_names = set()
                if actor is not None:
                    for value in (getattr(actor, "name", None),
                                  getattr(actor, "get_name", lambda: None)()):
                        if value:
                            actor_names.add(str(value).split("/", 1)[0])
                model_matches = [
                    str(key).strip("{}") for key, value in live_info.items()
                    if (str(value).split("/", 1)[0] in identifier or
                        str(value).split("/", 1)[0] in actor_names)
                ]
                if len(model_matches) == 1:
                    placeholder = model_matches[0]
            if placeholder != identifier and placeholder in live_expressions:
                expression = live_expressions[placeholder]
            elif identifier in semantic_live_expressions:
                expression = semantic_live_expressions[identifier]
            if self.task == "place_container_plate" and identifier == "container_0":
                category = "bowl" if self.wrapper.env.actor_name == "002_bowl" else "cup"
                expression = f"the {category}"
            attributes: dict[str, Any] = {
                "visible": None,
                "visibility_by_camera": {name: "unknown" for name in PLANNER_CAMERAS},
                "visibility_provider": "not_measured",
            }
            if actor is not None:
                side = self._reset_reachable_arms[identifier]
                if identifier not in self._runtime_expressions:
                    expression = _ground_directional_expression(expression, side)
                attributes.update(simulator_world_x_side=side, reachable_arm=side,
                                  arm_grounding_provider="robotwin_world_x_side_heuristic_v1",
                                  arm_grounding_kind="simulator_heuristic_not_visual_or_ik")
            if identifier in self._released_shared_control_objects:
                attributes.update(
                    reachable_arm=("left", "right"),
                    arm_grounding_provider="released_shared_control_lane_roles_v1",
                    arm_grounding_kind="reviewed_same_object_multiarm_role")
            # A task-level binding may come from a different expert episode
            # whose randomized object lies on the opposite side.  Never let
            # that frozen lane override a live actor's reset-local arm.
            elif (actor is None and identifier in self._released_control_sides and
                  not identifier.startswith("native_instruction:")):
                reviewed_sides = self._released_control_sides[identifier]
                if len(reviewed_sides) == 1:
                    attributes.update(
                        reachable_arm=next(iter(reviewed_sides)),
                        arm_grounding_provider="released_expert_program_lane_role_v1",
                        arm_grounding_kind="reviewed_expert_controller_role")
            # Whether an object needs one or both arms is a property of the
            # current released step, not of the object for the whole episode.
            # The same object may be grasped by one arm in one Skill and by
            # both arms in another.  Keep all reviewed reachable roles here;
            # the immutable per-step lanes/dependency enforce coordination.
            if self.task == "handover_block" and category == "block":
                source, receiver = self._handover_direction
                attributes.update(handover_arms=("left", "right"),
                                  handover_source_arm=source, handover_target_arm=receiver)
            if self.task == "beat_block_hammer" and category == "hammer":
                block_id = next(row["instance_id"] for row in self.registry
                                if row["instance_id"] in self.actors and (
                                    row.get("category") == "block" or
                                    "block" in str(row.get(
                                        "referring_expression", "")).lower()))
                block = self.actors[block_id]
                side = "left" if float(block.get_pose().p[0]) < 0 else "right"
                attributes.update(reachable_arm=side,
                                  arm_grounding_provider="beat_block_target_side_v1")
            if (self.task == "beat_block_hammer" and
                    (category == "block" or "block" in expression.lower())):
                expression = "the red block"
            result[identifier] = ObjectAnchor(
                identifier, category, expression, attributes,
                f"robotwin-live-reset:{self.task}:{self.seed}")
        return result

    @staticmethod
    def _released_lane_response(lane: Mapping[str, Any] | None) -> dict[str, Any] | None:
        """Project one released V4 lane onto the Planner's exact JSON envelope."""
        if lane is None:
            return None
        primitive = lane["primitive"]
        released_arguments = lane.get("arguments") or {}
        target = lane.get("target") or lane.get("source") or lane.get("target_part")
        if not isinstance(target, Mapping) or not target.get("instance_id"):
            raise ValueError(f"released {primitive} lane has no grounded target identity")
        reference = (None if primitive == "Hold" else
                     lane.get("support") if primitive == "Lift" else
                     lane.get("receiver_container") if primitive == "Pour" else
                     lane.get("destination") or lane.get("reference"))
        parameters = {key: None for key in _PLANNER_PARAMETER_FIELDS}
        # ``reference_relation`` on a released Hold lane is descriptive
        # provenance (for example, the held skillet stays beneath the other
        # arm's bread), not a Planner reference argument.  Project a relation
        # only together with the explicit reference identity required by the
        # Planner contract; otherwise the shared renderer correctly rejects
        # the lane as an invented relational command.
        parameters["relation"] = (lane.get("reference_relation")
                                  if reference is not None else None)
        goal_field = GOAL_FIELDS.get(primitive)
        goal_value = lane.get(goal_field) if goal_field else None
        if goal_value is None and goal_field:
            goal_value = released_arguments.get(goal_field)
        if goal_value is not None:
            parameters["goal"] = expression(goal_value)
        for key in ("orientation_goal", "motion_modifier", "hold_interval",
                    "contents", "reference_frame"):
            value = lane.get(key, released_arguments.get(key))
            if value is not None:
                parameters[key] = expression(value)
        transfer = lane.get("transfer") or {}
        parameters["giver_arm"] = lane.get("giver_arm") or transfer.get("giver")
        parameters["receiver_arm"] = lane.get("receiver_arm") or transfer.get("receiver")
        parameters["transfer_id"] = lane.get("transfer_id") or transfer.get("transfer_id")
        tool = lane.get("tool")
        if isinstance(tool, Mapping):
            parameters["tool_id"] = tool.get("instance_id")
        # PrimitiveV4 stores the affected-object destination for tool-mediated
        # Push directly as ``receiver``.  Older released bindings used the
        # compatibility name ``tool_receiver``.  Preserve either spelling at
        # the Planner boundary so the shared renderer does not silently drop
        # the "into <receiver>" relation (for example sweep_block).
        receiver = lane.get("tool_receiver") or lane.get("receiver")
        if isinstance(receiver, Mapping):
            parameters["receiver_id"] = receiver.get("instance_id")
        return {"primitive_name": primitive, "target_id": target["instance_id"],
                "reference_id": (reference.get("instance_id")
                                 if isinstance(reference, Mapping) else None),
                "part_id": None, "parameters": parameters}

    @staticmethod
    def _lane_ids(step: PlannerSemanticStep) -> tuple[set[str], set[str]]:
        targets, references = set(), set()
        for lane in (step.left, step.right):
            if lane is None:
                continue
            targets.add(lane.arguments.target.instance_id)
            if lane.arguments.reference is not None:
                references.add(lane.arguments.reference.instance_id)
        return targets, references

    def bind_step(self, step: PlannerSemanticStep) -> dict[str, Any]:
        """Bind a validated Planner step to a physical evaluator, never to an action script."""
        step.validate()
        # A released two-lane step is one atomic bimanual event even when both
        # lanes use the same Primitive.  Matching it through the legacy
        # homogeneous-record path loses lane-local destinations (for example
        # build_bridge Carry/Place), because those references live in
        # ``released_step`` rather than the old top-level arguments.
        if (step.left is not None and step.right is not None and
                step.dependency != "none"):
            bound = self._bind_mixed_step(step)
            self._validate_bound_step_contract(step, bound)
            return bound
        names = {lane.primitive for lane in (step.left, step.right) if lane is not None}
        if len(names) != 1:
            bound = self._bind_mixed_step(step)
            self._validate_bound_step_contract(step, bound)
            return bound
        primitive = next(iter(names))
        targets, references = self._lane_ids(step)
        tools = {lane.arguments.parameters["tool"].instance_id
                 for lane in (step.left, step.right) if lane is not None
                 and lane.arguments.parameters.get("tool") is not None}
        active_sides = {side for side, lane in (("left", step.left), ("right", step.right))
                        if lane is not None}
        matches = []
        for record in self.records:
            if record["type"] == "bimanual_mixed":
                continue
            if primitive not in _record_v4_types(record):
                continue
            grounded = ground_record(record, self.registry, self.actors, self.task)
            args = grounded["arguments"]
            if primitive == "Handover" and self._handover_direction:
                args["source_arm"], args["target_arm"] = self._handover_direction
                grounded["termination"] = termination_contract(
                    "handover", args, grounded["interaction_mode"])
            record_targets = {args[key] for key in ("object", "left_object", "right_object")
                              if args.get(key)}
            reference_keys = ("target", "support") if primitive == "Lift" else ("target",)
            record_references = {args[key] for key in reference_keys if args.get(key)}
            if primitive == "Press" and record_references == record_targets:
                record_references = set()
            if grounded.get("interaction_mode") == "single_arm" and len(active_sides) == 1:
                # The compiled Planner lane has already passed current-reset
                # arm grounding.  The physical binder matches identity and
                # termination semantics; it must not independently reselect
                # an arm from a pose that may have crossed the image midline.
                args["arm"] = next(iter(active_sides))
                # ``ground_record`` built termination before this reset-local
                # arm projection. Rebuild it so the advertised lane and the
                # executor/evaluator contract cannot name different arms.
                grounded["termination"] = termination_contract(
                    grounded["primitive"], args, grounded["interaction_mode"])
            record_sides = ({"left", "right"} if args.get("arm") == "both" else
                            {args["arm"]} if args.get("arm") else
                            {args["source_arm"], args["target_arm"]}
                            if args.get("source_arm") and args.get("target_arm") else set())
            identity_matches = (record_targets == targets and record_references == references)
            if primitive in {"Strike", "ToolManipulate"}:
                identity_matches = (targets == {args.get("target")} and
                                    tools == {args.get("object")} and not references)
            elif primitive == "Push":
                physical_object = args.get("object")
                physical_target = args.get("target")
                identity_matches = (
                    targets == {physical_target} and not references and
                    (tools == {physical_object} if tools
                     else physical_object == physical_target))
            if (identity_matches and
                    (not record_sides or record_sides == active_sides)):
                matches.append(grounded)
        if len(matches) > 1:
            # Repeated long-horizon operations can have distinct released
            # occurrence ids while producing the same grounded physical
            # contract (for example re-grasping the same pot).  Occurrence id
            # is sequencing metadata, not simulator semantics.  Collapse only
            # genuinely equivalent contracts; keep conflicting matches fatal.
            physical_fields = (
                "primitive", "condition_primitive", "interaction_mode",
                "arguments", "argument_anchors", "termination",
                "object_functional_point", "target_functional_point",
                "release_contract",
            )
            signatures = {
                repr({key: match.get(key) for key in physical_fields
                      if key in match})
                for match in matches
            }
            if len(signatures) == 1:
                matches = matches[:1]
        if len(matches) != 1:
            if len(matches) == 0 and len(active_sides) == 1:
                isolated = self._bind_reviewed_independent_lane(step)
                if isolated is not None:
                    self._validate_bound_step_contract(step, isolated)
                    return isolated
            if (self.task == "handover_block" and primitive == "Place" and
                    targets == {"block_0"} and references == {"block_target_0"} and
                    len(active_sides) == 1):
                arm = next(iter(active_sides))
                arguments = {"object": "block_0", "target": "block_target_0",
                             "relation": "at", "arm": arm}
                bound = {"primitive_id": "harness_handover_post_transfer_place",
                        "primitive": "place", "condition_primitive": "place",
                        "object_functional_point": 0, "target_functional_point": 1,
                        "release_contract": "open_without_retained_control",
                        "interaction_mode": "single_arm", "arguments": arguments,
                        "termination": termination_contract("place", arguments, "single_arm")}
                self._validate_bound_step_contract(step, bound)
                return bound
            raise ValueError(f"Planner step has {len(matches)} physical bindings")
        bound = deepcopy(matches[0])
        self._validate_bound_step_contract(step, bound)
        return bound

    def _bind_reviewed_independent_lane(
        self, step: PlannerSemanticStep,
    ) -> dict[str, Any] | None:
        """Project one reviewed parallel/asymmetric lane as a bounded tool.

        Coupled and handover rows remain atomic.  This projection introduces
        no new object, Primitive, parameter or evaluator: it selects exactly
        one lane spec already released inside a bimanual physical record.
        """
        active = [(side, lane) for side, lane in
                  (("left", step.left), ("right", step.right)) if lane is not None]
        if len(active) != 1 or step.dependency != "none":
            return None
        runtime_side, requested = active[0]
        matches = []
        for record in self.records:
            released = record.get("released_step") or {}
            if released.get("dependency") not in {"none", "parallel", "asymmetric"}:
                continue
            projected = {side: self._released_lane_response(released.get(side))
                         for side in ("left", "right")}
            source_by_runtime = {"left": "left", "right": "right"}
            assignment = []
            objects = self.objects()
            for source_side, lane in projected.items():
                if lane is None:
                    continue
                anchor = objects.get(lane["target_id"])
                reachable = (anchor.observable_attributes.get("reachable_arm")
                             if anchor is not None else None)
                assignment.append((reachable if reachable in {"left", "right"}
                                   else source_side, source_side, lane))
            if len({side for side, _, _ in assignment}) == len(assignment):
                projected = {"left": None, "right": None}
                source_by_runtime = {"left": None, "right": None}
                for side, source_side, lane in assignment:
                    projected[side] = lane
                    source_by_runtime[side] = source_side
            expected = projected.get(runtime_side)
            if expected is None:
                continue
            reference_id = (requested.arguments.reference.instance_id
                            if requested.arguments.reference else None)
            if not (requested.primitive == expected["primitive_name"] and
                    requested.arguments.target.instance_id == expected["target_id"] and
                    reference_id == expected["reference_id"]):
                continue
            source_side = source_by_runtime[runtime_side]
            released_lane = released.get(source_side) or {}
            native = _V4_TO_NATIVE[requested.primitive]
            arguments = {
                "object": requested.arguments.target.instance_id,
                "arm": runtime_side,
            }
            if requested.arguments.reference is not None:
                if native == "lift":
                    arguments["support"] = requested.arguments.reference.instance_id
                else:
                    arguments["target"] = requested.arguments.reference.instance_id
            if native == "push":
                tool = requested.arguments.parameters.get("tool")
                if tool is not None:
                    arguments.update(object=tool.instance_id,
                                     target=requested.arguments.target.instance_id)
            if native in {"strike", "tool_manipulate"}:
                tool = requested.arguments.parameters.get("tool")
                if tool is None:
                    continue
                arguments.update(object=tool.instance_id,
                                 target=requested.arguments.target.instance_id)
            if native == "press":
                arguments.setdefault("target", arguments["object"])
            if native == "move" and "target" not in arguments:
                # V8 BiCoord keeps native stage wording such as "lift up" as
                # the WAM condition while its lane taxonomy remains Carry.
                # The bounded tool still needs a concrete termination anchor;
                # current-object identity denotes one model chunk followed by
                # mandatory re-observation, not a fabricated scene goal.
                arguments["target"] = arguments["object"]
            lane_spec = {
                "task": self.task,
                "primitive": native,
                "interaction_mode": "single_arm",
                "arguments": arguments,
                "argument_anchors": {
                    "target": anchor for anchor in (
                        released_lane.get("support") if native == "lift" else
                        released_lane.get("receiver_container") if native == "pour" else
                        released_lane.get("receiver") if native == "push" else
                        released_lane.get("destination") or
                        released_lane.get("reference"),
                    ) if isinstance(anchor, Mapping)
                },
            }
            lane_spec["termination"] = termination_contract(
                lane_spec["primitive"], lane_spec["arguments"], "single_arm")
            lane_spec.update(
                primitive_id=(record["primitive_id"] if
                              released.get("dependency") == "none" else
                              f"{record['primitive_id']}::independent-{runtime_side}"),
                condition_primitive=lane_spec["primitive"],
            )
            for key in ("object_functional_point", "target_functional_point",
                        "release_contract"):
                if record.get(key) is not None:
                    lane_spec[key] = record[key]
            matches.append(lane_spec)
        signatures = {repr({key: row.get(key) for key in (
            "primitive", "interaction_mode", "arguments", "termination")})
            for row in matches}
        if len(signatures) == 1 and matches:
            return matches[0]
        return None

    @staticmethod
    def _validate_bound_step_contract(
        step: PlannerSemanticStep, bound: Mapping[str, Any],
    ) -> None:
        """Fail closed when an advertised tool and its executor contract diverge."""
        def termination_matches(native: str, arguments: Mapping[str, Any],
                                termination: Mapping[str, Any]) -> bool:
            # Termination contracts intentionally retain only arguments needed
            # by their predicate. Executor arguments may additionally carry
            # renderer/grounding fields such as Lift support or a Handover
            # lane's display arm. Compare the authoritative predicate subset,
            # not dict identity.
            termination_arguments = termination.get("arguments") or {}
            return (termination.get("primitive_type") == native and
                    bool(termination_arguments) and
                    all(arguments.get(key) == value
                        for key, value in termination_arguments.items()))

        def object_roles_match(lane: Any, native: str,
                               arguments: Mapping[str, Any]) -> bool:
            target_id = lane.arguments.target.instance_id
            if native == "push":
                tool = lane.arguments.parameters.get("tool")
                if tool is None:
                    return (arguments.get("object") == target_id and
                            arguments.get("target") == target_id)
                return (arguments.get("target") == target_id and
                        arguments.get("object") == tool.instance_id)
            if native in {"strike", "tool_manipulate"}:
                tool = lane.arguments.parameters.get("tool")
                return (arguments.get("target") == target_id and
                        tool is not None and
                        arguments.get("object") == tool.instance_id)
            return arguments.get("object") == target_id

        expected_native = {
            side: _V4_TO_NATIVE[lane.primitive]
            for side, lane in (("left", step.left), ("right", step.right))
            if lane is not None
        }
        if bound.get("interaction_mode") == "bimanual_mixed":
            lane_specs = bound.get("lane_specs") or {}
            if set(lane_specs) != set(expected_native):
                raise ValueError("bound mixed tool lane set contradicts Planner step")
            for side, native in expected_native.items():
                spec = lane_specs[side]
                arguments = spec.get("arguments") or {}
                termination = spec.get("termination") or {}
                if spec.get("primitive") != native:
                    raise ValueError(f"bound {side} Primitive contradicts Planner tool")
                if arguments.get("arm") != side:
                    raise ValueError(f"bound {side} arm contradicts Planner tool")
                if not object_roles_match(getattr(step, side), native, arguments):
                    raise ValueError(f"bound {side} object contradicts Planner tool")
                if not termination_matches(native, arguments, termination):
                    raise ValueError(
                        f"bound {side} termination contradicts executor arguments")
            lane_contracts = (bound.get("termination") or {}).get("lane_contracts") or {}
            if lane_contracts != {side: lane_specs[side]["termination"]
                                  for side in expected_native}:
                raise ValueError("bound mixed termination lanes contradict executor lanes")
            return

        if len(expected_native) != 1:
            raise ValueError("single-arm binding received a multi-lane Planner tool")
        side, native = next(iter(expected_native.items()))
        arguments = bound.get("arguments") or {}
        termination = bound.get("termination") or {}
        if bound.get("primitive") != native:
            raise ValueError("bound Primitive contradicts Planner tool")
        if arguments.get("arm") != side:
            raise ValueError("bound arm contradicts Planner tool")
        if not object_roles_match(getattr(step, side), native, arguments):
            raise ValueError("bound object contradicts Planner tool")
        if not termination_matches(native, arguments, termination):
            raise ValueError("bound termination contradicts executor arguments")

    def _bind_mixed_step(self, step: PlannerSemanticStep) -> dict[str, Any]:
        """Bind an exact released mixed-lane step without serializing its arms."""
        if step.left is None or step.right is None or step.dependency == "none":
            raise ValueError("mixed Primitive execution requires two dependent lanes")
        matches = []
        for record in self.records:
            released = record.get("released_step")
            if not released:
                continue
            projected = {side: self._released_lane_response(released.get(side))
                         for side in ("left", "right")}
            released_by_runtime_side = {
                side: released.get(side) for side in ("left", "right")}
            # A complete lane can move to the other arm when the released
            # object changes reachable side in the current randomized reset.
            # Bind against that runtime projection; comparing the Planner step
            # to the source episode's original controller labels rejects a
            # valid plan with zero matches.
            active = [(side, lane) for side, lane in projected.items()
                      if lane is not None]
            objects = self.objects()
            assignment = []
            for source_side, lane in active:
                anchor = objects.get(lane["target_id"])
                reachable = (anchor.observable_attributes.get("reachable_arm")
                             if anchor is not None else None)
                assignment.append((reachable if reachable in {"left", "right"}
                                   else source_side, source_side, lane))
            if (released.get("dependency") != "handover" and
                    len({side for side, _, _ in assignment}) == len(assignment)):
                projected = {"left": None, "right": None}
                released_by_runtime_side = {"left": None, "right": None}
                for runtime_side, source_side, lane in assignment:
                    projected[runtime_side] = lane
                    released_by_runtime_side[runtime_side] = released.get(source_side)
            same = released.get("dependency") == step.dependency
            for side, lane in (("left", step.left), ("right", step.right)):
                expected = projected[side]
                same = same and lane is not None and expected is not None
                if not same:
                    break
                same = (lane.primitive == expected["primitive_name"] and
                        lane.arguments.target.instance_id == expected["target_id"] and
                        (lane.arguments.reference.instance_id
                         if lane.arguments.reference else None) == expected["reference_id"] and
                        all(lane.arguments.parameters.get(field) ==
                            expected["parameters"].get(field)
                            for field in ("transfer_id", "giver_arm", "receiver_arm")))
            if same:
                matches.append((record, released_by_runtime_side))
        if len(matches) > 1:
            signatures = {
                repr({
                    "dependency": record["released_step"]["dependency"],
                    "lanes": {
                        side: self._released_lane_response(
                            (record.get("released_step") or {}).get(side))
                        for side in ("left", "right")},
                })
                for record, _ in matches
            }
            if len(signatures) == 1:
                matches = matches[:1]
        if len(matches) != 1:
            raise ValueError(f"Planner mixed step has {len(matches)} released physical bindings")
        record, released_by_runtime_side = matches[0]
        lane_specs = {}
        for side, lane in (("left", step.left), ("right", step.right)):
            native = _V4_TO_NATIVE[lane.primitive]
            arguments = {"object": lane.arguments.target.instance_id, "arm": side}
            # Lift's reference is the support used by its completion contract;
            # it is not a Cartesian motion destination.  Publishing it as both
            # ``target`` and ``support`` makes the live executor try to resolve
            # the table as a target pose even though Lift is displacement-
            # driven.  Other primitives keep their destination/reference as
            # the physical target.
            if lane.arguments.reference is not None and native != "lift":
                arguments["target"] = lane.arguments.reference.instance_id
            if native == "lift" and lane.arguments.reference is not None:
                arguments["support"] = lane.arguments.reference.instance_id
            # Tool-mediated Push has three identities: the tool, the affected
            # object (Planner target), and the receiver into which it is
            # pushed.  The receiver is a renderer parameter rather than the
            # generic reference field, but it remains the physical
            # termination target.
            if native == "push" and lane.arguments.reference is None:
                receiver = lane.arguments.parameters.get("receiver")
                if receiver is not None:
                    # The Push termination contract describes contact-driven
                    # displacement of the affected object by the tool.  Keep
                    # those two identities in ``object``/``target``; the
                    # receiver remains the released argument anchor used by
                    # the task-specific evaluator/renderer.
                    arguments["target"] = lane.arguments.target.instance_id
                tool = lane.arguments.parameters.get("tool")
                if tool is not None:
                    arguments.update(object=tool.instance_id,
                                     target=lane.arguments.target.instance_id)
            if lane.primitive in {"Strike", "ToolManipulate"}:
                tool = lane.arguments.parameters.get("tool")
                if tool is None:
                    raise ValueError("mixed Strike requires a grounded tool")
                arguments.update(object=tool.instance_id,
                                 target=lane.arguments.target.instance_id)
            if native == "press":
                arguments.setdefault("target", arguments["object"])
            if native == "move" and "target" not in arguments:
                arguments["target"] = arguments["object"]
            if native == "handover":
                arguments.update(
                    source_arm=lane.arguments.parameters.get("giver_arm"),
                    target_arm=lane.arguments.parameters.get("receiver_arm"))
            lane_specs[side] = {
                "task": self.task,
                "primitive": native, "interaction_mode": "single_arm",
                "arguments": arguments,
                "argument_anchors": {
                    "target": anchor for anchor in (
                        (released_by_runtime_side.get(side) or {}).get("support")
                        if native == "lift" else
                        (released_by_runtime_side.get(side) or {}).get("receiver_container")
                        if native == "pour" else
                        (released_by_runtime_side.get(side) or {}).get("receiver")
                        if native == "push" else
                        (released_by_runtime_side.get(side) or {}).get("destination")
                        or (released_by_runtime_side.get(side) or {}).get("reference")
                    ,) if isinstance(anchor, Mapping)
                },
                "termination": termination_contract(native, arguments, "single_arm"),
            }
        lane_primitives = {lane.primitive for lane in (step.left, step.right) if lane}
        condition_primitive = (next(iter(lane_primitives)).lower()
                               if len(lane_primitives) == 1 else "bimanual_mixed")
        return {"primitive_id": record["primitive_id"],
                "primitive": "bimanual_mixed", "condition_primitive": condition_primitive,
                "interaction_mode": "bimanual_mixed", "arguments": {},
                "lane_specs": lane_specs,
                "released_wam_condition": record["released_wam_condition"],
                "termination": {"contract": "awam/mixed-shadow/v1",
                                "predicate": "all_lane_predicates",
                                "lane_contracts": {side: value["termination"]
                                                   for side, value in lane_specs.items()}}}
