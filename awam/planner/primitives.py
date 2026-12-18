"""Resolve structured Planner tool calls to released PrimitiveWAM conditions."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator, StrictBool

from awam.contracts.robodojo import QUIET, REQUIRED, boolean


class PrimitiveLaneCall(BaseModel):
    """One active arm lane selected by the Planner."""

    model_config = ConfigDict(extra="forbid")
    primitive: str = Field(description="Exact advertised Primitive name and case from the selected supported capability.")
    object: str = Field(description="Exact object value from the chosen operation binding in enabled Family Supported Primitive compositions or explicitly supplied current-episode capabilities; map the visible instance using Family roles, keeping unadvertised color/position details in reason.")
    reference: str | None = Field(
        default=None, description="Exact reference value from that same operation binding when supplied: destination, support, affected target or control action. Omit when absent from the binding.")
    direction: str | bool | None = Field(default=None, description="Twist direction from the supported binding.")
    tool: str | bool | None = Field(default=None, description="Strike tool identity.")
    effect: str | bool | None = Field(default=None, description="Use_tool requested effect.")
    goal: str | bool | None = Field(default=None, description="Use_tool destination or result.")
    device_goal_state: str | bool | None = Field(default=None, description="operate_device target state from the selected binding, when supplied.")
    giver_arm: str | bool | None = Field(default=None, description="Handover giver arm from the selected dual_arm binding.")
    receiver_arm: str | bool | None = Field(default=None, description="Handover receiver arm from the selected dual_arm binding.")

    @field_validator('primitive')
    @classmethod
    def controller_reset_is_not_wam(cls, value):
        if value in {'Reset', 'Recover', 'Observe'}:
            raise ValueError(f'{value} uses an object-free controller lane')
        return value

    @property
    def parameters(self):
        """Internal modifier comparison; not a public tool field."""
        return {key: getattr(self, key) for key in LANE_MODIFIER_FIELDS
                if getattr(self, key) is not None} or None

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        result = handler(self)
        for key in LANE_MODIFIER_FIELDS:
            if result.get(key) is None:
                result.pop(key, None)
        return result


class ControllerLaneCall(BaseModel):
    """Controller-only arm return; no object or WAM instruction."""
    model_config = ConfigDict(extra="forbid")
    primitive: Literal['Reset', 'Recover', 'Observe']
    lift: StrictBool | None = Field(default=None, description="Reset only: true lifts vertically 5 cm before opening and returning home; omitted/false returns directly.")

    @model_validator(mode='after')
    def reset_only_lift(self):
        if self.primitive != 'Reset' and 'lift' in self.model_fields_set:
            raise ValueError('lift is only supported by Reset')
        return self



class BiCoordControllerLaneCall(BaseModel):
    """BiCoord controllers have no backend-supported lift field."""
    model_config = ConfigDict(extra="forbid")
    primitive: Literal['Reset', 'Recover']

    @property
    def lift(self):
        return False


def controller_command(left=None, right=None, dual_arm=None):
    controls = [(side,lane.primitive) for side,lane in (('left',left),('right',right))
                if lane is not None and lane.primitive in {'Recover','Observe'}]
    if not controls:
        return None
    if dual_arm is not None or len(controls)!=2 or controls[0][1]!=controls[1][1]:
        raise ValueError('Recover/Observe requires matching left and right controller lanes; no WAM operation may be mixed')
    return controls[0][1]


def split_reset_lanes(left=None, right=None, dual_arm=None):
    if dual_arm is not None and (left is not None or right is not None):
        raise ValueError('dual_arm cannot be combined with left or right')
    resets = [side for side, lane in (('left', left), ('right', right))
              if lane is not None and lane.primitive == 'Reset']
    return (None if 'left' in resets else left,
            None if 'right' in resets else right, resets)


LANE_MODIFIER_FIELDS = (
    "direction", "tool", "effect", "goal",
    "device_goal_state", "giver_arm", "receiver_arm",
)


def lane_modifier_fields(lane: Mapping[str, Any]) -> dict:
    """Read current flat fields or historical nested source modifiers."""
    result = dict(lane.get("parameters") or {})
    if lane.get("primitive") == "Twist":
        result.pop("goal_condition", None)
    for key in LANE_MODIFIER_FIELDS:
        if lane.get(key) is not None:
            if key in result and result[key] != lane[key]:
                raise ValueError(f"conflicting source modifier: {key}")
            result[key] = lane[key]
    return result


def source_lane_fields(lane: Mapping[str, Any]) -> dict:
    """Convert old stored lanes at ingestion, never repair a live tool call."""
    return {**{k: v for k, v in lane.items() if k != "parameters" and not (lane.get("primitive") == "Twist" and k == "goal_condition")},
            **lane_modifier_fields(lane)}


def expand_shared_primitive(*, left=None, right=None, dual_arm=None):
    """Expand a public shared action for execution evidence and visualization."""
    if dual_arm is None:
        return left, right
    if left is not None or right is not None:
        raise ValueError("dual_arm cannot be combined with left or right")
    return dual_arm.model_copy(deep=True), dual_arm.model_copy(deep=True)


def source_primitive_action(left, right, *, benchmark="robodojo") -> dict:
    """Translate annotation-only collaboration into the public dual_arm channel."""
    raw = {"left": left, "right": right}
    lanes = {side: primitive_lane_call(value, benchmark=benchmark)
             for side, value in raw.items()}
    if benchmark == 'real_robot':
        lanes = {side: lane.model_copy(update={'primitive': 'Place'})
                 if lane is not None and lane.primitive == 'place_precise' else lane
                 for side, lane in lanes.items()}
    shared = False
    if benchmark in {"robodojo", "real_robot"}:
        flags = []
        for side, value in raw.items():
            if lanes[side] is None:
                continue
            arguments = value.get("arguments") or value
            flags.append(boolean(arguments.get("collaborate", False)))
        # Equal public roles on one object are a single dual-arm operation,
        # including older annotations that marked the two lanes independent.
        shared = any(flags) or (lanes['left'] is not None and lanes['left'] == lanes['right'])
        if shared and (lanes["left"] is None or lanes["right"] is None
                       or lanes["left"] != lanes["right"]):
            raise ValueError("source shared action must have two identical public roles")
    if shared:
        return {"dual_arm": lanes["left"].model_dump(exclude_none=True)}
    return {side: lane.model_dump(exclude_none=True)
            for side, lane in lanes.items() if lane is not None}


def canonical_recorded_action(action):
    """Read historical source action shapes without rewriting frozen files.

    This is source/artifact ingestion, never a repair of a Planner prediction.
    """
    if not action:
        return action
    result = {key: source_lane_fields(value) if key in {"left", "right", "both", "dual_arm"} and isinstance(value, Mapping) else value
              for key, value in action.items()}
    if result.get('both'):
        result['dual_arm'] = result.pop('both')
    if result.get('left') is not None and result.get('left') == result.get('right'):
        result['dual_arm'] = result.pop('left')
        result.pop('right')
    return result


def action_lane_models(action: Mapping[str, Any]) -> dict:
    lanes = {side: PrimitiveLaneCall(**source_lane_fields(action[side]))
             if action.get(side) and action[side].get('primitive') != 'Reset' else None
             for side in ("left", "right", "dual_arm")}
    resets = tuple(side for side in ('left', 'right') if (action.get(side) or {}).get('primitive') == 'Reset')
    if resets:
        lanes['reset_arms'] = resets
    return lanes



def display_action_lanes(action: Mapping[str, Any]) -> dict:
    """Project canonical actions into unchanged left/right Timeline columns."""
    action = canonical_recorded_action(action)
    if isinstance(action.get("dual_arm"), Mapping) and action["dual_arm"]:
        return {"left": dict(action["dual_arm"]), "right": dict(action["dual_arm"])}
    lanes = {side: action[side] for side in ("left", "right")
             if isinstance(action.get(side), Mapping) and action[side]}
    if action.get('reset_arm') in {'left', 'right'}:
        lanes[action['reset_arm']] = {'primitive': 'Reset'}
    return lanes


@dataclass(frozen=True)
class ResolvedCondition:
    condition_id: str
    instruction: str
    planned: Any
    left: PrimitiveLaneCall | None
    right: PrimitiveLaneCall | None
    dual_arm: PrimitiveLaneCall | None = None


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        value = (value.get("referring_expression") or value.get("instruction") or
                 value.get("semantic_role") or value.get("role") or
                 value.get("category") or value.get("instance_id"))
        if value is None:
            return None
    else:
        value = getattr(value, "referring_expression", value)
    result = str(value).strip()
    return result or None


def _argument(arguments: Any, *names: str) -> Any:
    for name in names:
        value = (arguments.get(name) if isinstance(arguments, Mapping)
                 else getattr(arguments, name, None))
        if value is not None:
            return value
    return None


def primitive_lane_call(
    value: Any, *, benchmark: str | None = None,
) -> PrimitiveLaneCall | None:
    """Project semantic roles without discarding source instruction parameters."""
    if value is None:
        return None
    primitive = value.get("primitive") if isinstance(value, Mapping) else value.primitive
    arguments = value.get("arguments") if isinstance(value, Mapping) else value.arguments
    # V11 exposes canonical arguments directly on each lane, while V10 and
    # earlier releases nest them under ``arguments``.
    arguments = arguments or value
    if benchmark in {"robodojo", "real_robot"}:
        if primitive in QUIET:
            return None
        if isinstance(value, Mapping) and 'object' in value and 'arguments' not in value:
            if primitive not in REQUIRED and primitive != 'place_precise':
                raise ValueError(f'unsupported RoboDojo Primitive lane: {primitive}')
            return PrimitiveLaneCall(**source_lane_fields(value))
        if primitive not in REQUIRED or not isinstance(arguments, Mapping):
            raise ValueError(f"unsupported RoboDojo Primitive lane: {primitive}")
        keys = {
            "Pour": ("source", "receiver_container"),
            "Insert": ("object", "target"),
            "Use_tool": ("tool", "target"),
            "Press": ("target_part", None),
            "operate_device": ("device", "control_action"),
            "Twist": ("target", "axis_reference"),
            "Carry": ("target", "destination"),
            "Place": ("target", "placement_relation"),
            "Hold": ("target", "hold_relation"),
            "Push": ("target", "push_goal"),
        }
        target_key, reference_key = keys.get(str(primitive), ("target", None))
        object_text = _text(arguments.get(target_key))
        if object_text is None:
            raise ValueError(f"{primitive} lane has no Planner-visible object")
        parameters = {key: value for key, value in arguments.items()
                      if key not in {target_key, reference_key, "arm", "collaborate", "precise", "contents", "press_goal", "goal_condition"}}
        return PrimitiveLaneCall(
            primitive=("place_precise" if benchmark == "robodojo" and primitive == "Place" and arguments.get("precise") is True
                       else str(primitive)), object=object_text,
            reference=_text(arguments.get(reference_key)) if reference_key else None,
            **parameters)
    if primitive == "Pour":
        target = _argument(arguments, "source", "target")
        reference = _argument(arguments, "receiver_container", "destination", "reference")
    elif primitive == "ToolManipulate":
        target = _argument(arguments, "tool", "effector", "target")
        raw_target = _argument(arguments, "target")
        reference = (raw_target if _text(raw_target) != _text(target) else
                     _argument(arguments, "effect", "effect_goal"))
    else:
        target = _argument(arguments, "target", "source", "tool", "effector")
        reference = _argument(
            arguments, "reference", "destination", "receiver_container",
            "placement_relation", "hold_relation")
    object_text = _text(target)
    if object_text is None:
        raise ValueError(f"{primitive} lane has no Planner-visible object")
    return PrimitiveLaneCall(
        primitive=str(primitive), object=object_text, reference=_text(reference))


def refine_lane_references(
    instruction: str,
    left: PrimitiveLaneCall | None,
    right: PrimitiveLaneCall | None,
) -> tuple[PrimitiveLaneCall | None, PrimitiveLaneCall | None]:
    """Recover per-arm Carry targets lost as the legacy literal ``the target``."""
    clauses = re.split(r"\s*,?\s+and\s+", instruction.strip().rstrip("."), maxsplit=1)
    result = {"left": left, "right": right}
    for side, lane in (("left", left), ("right", right)):
        if lane is None or lane.primitive != "Carry" or lane.reference != "the target":
            continue
        clause = next((item for item in clauses if f"with the {side} arm" in item), None)
        if clause is None:
            continue
        match = re.search(r"\btoward\s+(.+?)\s+with the (?:left|right) arm$", clause,
                          flags=re.IGNORECASE)
        if match:
            result[side] = lane.model_copy(update={"reference": match.group(1).strip()})
    return result["left"], result["right"]


class PrimitiveConditionRegistry:
    """Fail-closed task-local mapping from structured lanes to canonical text."""

    def __init__(self, steps: Sequence[Any]) -> None:
        self._by_id: dict[str, ResolvedCondition] = {}
        self._by_signature: dict[tuple[Any, ...], list[ResolvedCondition]] = {}
        for planned in steps:
            step = planned.step
            benchmark = getattr(step, "benchmark", None)
            condition_id = str(
                getattr(planned, "released_step_id", None) or
                getattr(step, "step_id", "")).strip()
            instruction = str(planned.condition).strip()
            if benchmark in {"robodojo", "real_robot"}:
                step.validate()
                if instruction != step.local_execution_goal:
                    raise ValueError("RoboDojo planned condition differs from its source lanes")
            public = source_primitive_action(getattr(step, "left", None),
                getattr(step, "right", None), benchmark=benchmark)
            if (benchmark == 'robodojo' and public.get('left') and public.get('right')
                    and public['left']['object'] == public['right']['object']):
                # Different instructions for a shared object cannot be silently
                # collapsed into one operation or published as independent work.
                continue
            dual_arm = PrimitiveLaneCall(**public["dual_arm"]) if public.get("dual_arm") else None
            left, right = refine_lane_references(
                instruction,
                primitive_lane_call(getattr(step, "left", None), benchmark=benchmark),
                primitive_lane_call(getattr(step, "right", None), benchmark=benchmark),
            )
            if not condition_id or not instruction or (left is None and right is None):
                raise ValueError("released Primitive condition lacks structured identity")
            resolved = ResolvedCondition(
                condition_id=condition_id, instruction=instruction,
                planned=planned, left=left, right=right, dual_arm=dual_arm)
            existing = self._by_id.get(condition_id)
            if existing is not None and existing.instruction != instruction:
                raise ValueError(f"condition ID collision: {condition_id}")
            self._by_id[condition_id] = resolved
            self._by_signature.setdefault(self.signature(left, right) + (dual_arm is not None,), []).append(resolved)

    @staticmethod
    def signature(left: PrimitiveLaneCall | None,
                  right: PrimitiveLaneCall | None) -> tuple[Any, ...]:
        def item(value: PrimitiveLaneCall | None) -> Any:
            return None if value is None else (
                value.primitive, value.object, value.reference)
        return item(left), item(right)

    def resolve(self, *, left: PrimitiveLaneCall | None = None,
                right: PrimitiveLaneCall | None = None,
                dual_arm: PrimitiveLaneCall | None = None, reset_arms: Sequence[str] = ()) -> ResolvedCondition:
        shared = dual_arm is not None
        if (not shared and left is not None and right is not None
                and left.object == right.object
                and any(getattr(row.planned.step, 'benchmark', None) == 'robodojo'
                        for row in self._by_id.values())):
            raise ValueError('same-object independent operation is absent; use a supported dual_arm call')
        left, right = expand_shared_primitive(left=left, right=right, dual_arm=dual_arm)
        if left is None and right is None:
            raise ValueError("at least one Primitive lane is required")
        candidates = self._by_signature.get(self.signature(left, right) + (shared,), [])
        candidates = [row for row in candidates
                      if self._matches(left, row.left) and self._matches(right, row.right)]
        specific = [row for row in candidates if getattr(row.planned.step, 'benchmark', None) == 'real_robot'
                    and getattr(row.planned.step, 'required_reset_arms', ())
                    and set(row.planned.step.required_reset_arms) == set(reset_arms)]
        if specific:
            candidates = specific
        else:
            candidates = [row for row in candidates if not getattr(row.planned.step, 'required_reset_arms', ())]
        instructions = {row.instruction for row in candidates}
        if not candidates:
            raise ValueError(
                "structured Primitive is absent from the released lane "
                "capabilities; no robot action was executed, and this does not "
                "indicate task success or environment termination")
        if len(instructions) != 1:
            raise ValueError(
                "structured Primitive lanes are ambiguous in the released "
                "catalog; no robot action was executed, and this does not "
                "indicate task success or environment termination")
        return candidates[0]

    @staticmethod
    def _matches(requested: PrimitiveLaneCall | None,
                 released: PrimitiveLaneCall | None) -> bool:
        if requested is None or released is None:
            return requested is released
        if (requested.primitive, requested.object, requested.reference) != (
                released.primitive, released.object, released.reference):
            return False
        # Omitted source parameters are safe only when the resulting complete
        # instruction is unique. Explicit parameters must match the release.
        return all(key in (released.parameters or {}) and
                   type(value) is type(released.parameters[key]) and
                   value == released.parameters[key]
                   for key, value in (requested.parameters or {}).items())

    @property
    def condition_ids(self) -> tuple[str, ...]:
        return tuple(self._by_id)

    @property
    def public_calls(self) -> tuple[dict[str, dict[str, Any]], ...]:
        """Return complete, explicitly released calls only."""
        calls: list[dict[str, dict[str, Any]]] = []
        for resolved in self._by_id.values():
            call = {"dual_arm": resolved.dual_arm.model_dump(exclude_none=True)} if resolved.dual_arm else {
                side: lane.model_dump(exclude_none=True)
                for side, lane in (("left", resolved.left), ("right", resolved.right))
                if lane is not None
            }
            for side in getattr(resolved.planned.step, 'required_reset_arms', ()):
                call[side] = {'primitive':'Reset'}
            if call not in calls:
                calls.append(call)
        return tuple(calls)



__all__ = ["PrimitiveConditionRegistry", "PrimitiveLaneCall", "ResolvedCondition",
           "primitive_lane_call", "refine_lane_references", "source_primitive_action",
           "action_lane_models", "display_action_lanes", "expand_shared_primitive"]
