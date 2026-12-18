"""Exact model-visible request boundary for the frozen PrimitiveWAM."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from functools import lru_cache
from typing import Any, TYPE_CHECKING

from awam.contracts.common import ContractError, canonical_hash, file_sha256, require
from awam.contracts.robodojo import composition
from awam.contracts.conditions import (
    GOAL_FIELDS, RENDERER_CONTRACT, LEGACY_RENDERER_CONTRACT, compose,
    compose_v7, instruction_issues,
    local_goal_issues,
)

V8_RENDERER_CONTRACT = "primitivewam-v8-stage-literal-and-uid-identity/v4"

if TYPE_CHECKING:
    from awam.contracts.primitive import BimanualPrimitiveStep, PlannerPrimitiveLane, PlannerSemanticStep
else:
    PlannerPrimitiveLane = Any
    PlannerSemanticStep = Any


def _object(anchor):
    return {"instance_id": anchor.instance_id,
            "instance_uid": anchor.instance_id,
            "referring_expression": anchor.referring_expression}


def _live_relation_goal(relation: str, reference_expression: str) -> str:
    """Rebuild dataset-canonical relation text around the live reference.

    PrimitiveV4 keeps machine predicates such as ``right_of`` separately
    from their model-visible wording.  The v6 dataset renderer preserves the
    predicate in the base clause and uses a human-readable goal phrase.  A
    literal predicate here both drifts from training text and previously
    caused the goal phrase to be incorrectly deduplicated.
    """
    fixed = {
        "leftmost_center_row": "at the left of the center row",
        "outward_from": "farther outward from the table on the same side",
    }
    return fixed.get(relation, f"{relation.replace('_', ' ')} {reference_expression}")


def _lane_arguments(lane: PlannerPrimitiveLane, side: str) -> dict[str, Any]:
    target = _object(lane.arguments.target)
    reference = lane.arguments.reference
    parameters = dict(lane.arguments.parameters)
    result: dict[str, Any] = {"primitive": lane.primitive, "target": target,
                              "reference": _object(reference) if reference is not None else None}
    if lane.primitive == "Lift":
        result["support"] = result["reference"]
    for key, value in parameters.items():
        result[key] = (_object(value) if key in {"tool", "receiver"} and
                       hasattr(value, "instance_id") else value)
    goal_field = GOAL_FIELDS.get(lane.primitive)
    if goal_field:
        goal = parameters.get("goal") or parameters.get("goal_relation")
        if goal is not None:
            result[goal_field] = goal
    if lane.primitive == "Press":
        result["target_part"] = target
    if lane.primitive == "Pour":
        result["receiver"] = result["reference"]
    relation = parameters.get("relation")
    if relation is not None:
        result["reference_relation"] = relation
        require(result["reference"] is not None, "relation requires an explicit reference")
        # The live reference anchor is authoritative.  A retrieved recipe may
        # contain a demonstration-specific free-text goal (for example a
        # bread reference from another reset); carrying that text into the
        # current condition silently mixes two scenes.  Re-render the goal
        # from the current relation and current-reset reference every time.
        if lane.primitive in {"Carry", "Place"}:
            reference_expression = result["reference"]["referring_expression"]
            reference_id = result["reference"]["instance_id"]
            supplied_goal = parameters.get("goal") or parameters.get("goal_relation")
            released_reference = reference_id.startswith(
                ("semantic-reference:", "visual-cycle:")) or "@" in reference_id
            # Preserve reviewed wording for hash-bound static references,
            # including intentionally generic phrases such as "on the
            # plate".  Reset-local native-instruction placeholders must name
            # the current object; otherwise rebuild them from the live phrase.
            live_goal = (supplied_goal if isinstance(supplied_goal, str) and
                         (released_reference or reference_expression in supplied_goal)
                         else _live_relation_goal(str(relation), reference_expression))
            result["goal_relation"] = live_goal
            if goal_field:
                result[goal_field] = live_goal
    if lane.primitive == "Handover":
        result["transfer"] = {
            "giver": parameters.get("giver_arm"),
            "receiver": parameters.get("receiver_arm"),
            "transfer_id": parameters.get("transfer_id"),
        }
    return result


class PrimitiveWAMInstructionRenderer:
    """Render Planner semantics with the exact renderer used to build SFT data."""

    CONTRACT = RENDERER_CONTRACT

    def render(self, step: PlannerSemanticStep | BimanualPrimitiveStep, *,
               contract: str = RENDERER_CONTRACT) -> str:
        try:
            step.validate()
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
        rendered_step = {"dependency": step.dependency,
                         "local_execution_goal": step.local_execution_goal,
                         **{side: _lane_arguments(lane, side) if lane else None
                            for side, lane in (("left", step.left), ("right", step.right))}}
        if step.left and step.right and step.left.primitive == step.right.primitive == "Handover":
            roles = {getattr(lane, "role", None): side
                     for side, lane in (("left", step.left), ("right", step.right))}
            if set(roles) == {"giver", "receiver"}:
                for side in ("left", "right"):
                    transfer = rendered_step[side]["transfer"]
                    for field, role in (("giver", "giver"), ("receiver", "receiver")):
                        require(transfer[field] in (None, roles[role]),
                                "Planner transfer contradicts measured runtime ownership")
                        transfer[field] = roles[role]
        issues = instruction_issues(rendered_step)
        require(not issues, f"shared renderer grounding is incomplete: {issues}")
        require(contract in {RENDERER_CONTRACT, LEGACY_RENDERER_CONTRACT},
                "unknown PrimitiveWAM renderer contract")
        if contract == RENDERER_CONTRACT:
            goal_issues = local_goal_issues(rendered_step)
            require(not goal_issues, f"local execution goal is incomplete: {goal_issues}")
            condition = compose_v7(rendered_step)
        else:
            condition = compose(rendered_step)
            # v6's frozen shared renderer used plain "grasp".  The current
            # composer added "securely" while retaining the legacy contract
            # name, so restore the hash-bound v6 wording before allow-listing.
            if condition:
                condition = condition.replace("Securely grasp", "Grasp").replace(
                    "securely grasp", "grasp")
        require(isinstance(condition, str) and bool(condition), "shared renderer returned no instruction")
        forbidden_values = {step.skill_id, step.step_id}
        for lane in (step.left, step.right):
            if lane is not None:
                forbidden_values.add(lane.arguments.target.instance_id)
                if lane.arguments.reference is not None:
                    forbidden_values.add(lane.arguments.reference.instance_id)
        leak_candidates = {value for value in forbidden_values
                           if value and (len(value) >= 8 or any(
                               marker in value for marker in ('@', '/', ':', '_', '-')))}
        if any(value in condition for value in leak_candidates):
            raise ContractError("internal identity leaked into PrimitiveWAM instruction")
        return condition


class ReleasedPrimitiveWAMConditions:
    """Fail-closed allow-list built from the frozen PrimitiveWAM release.

    This class deliberately validates the fully rendered grounded instruction,
    rather than translating a runtime macro into superficially similar text.
    A condition is deployable only when the exact task-local canonical string
    occurred in the hash-bound training release.
    """

    SCHEMA = "primitivewam-released-condition-catalog-v1"
    V10_JOINT_RENDERER_CONTRACT = "primitivewam-v10-joint-reviewed-exact-current-step/v1"

    def __init__(self, path: str | Path | None = None):
        path = Path(path or os.environ.get(
            "PRIMITIVEWAM_RELEASED_CONDITIONS",
            str(Path(__file__).resolve().parents[2] /
                "data/datasets/primitivewam_11/condition_catalog_v1/catalog.json")))
        if not path.is_file():
            raise ContractError(f"released PrimitiveWAM condition catalog is missing: {path}")
        payload = json.loads(path.read_text())
        require(payload.get("schema") == self.SCHEMA and payload.get("status") == "PASS",
                "released PrimitiveWAM condition catalog is not PASS")
        source_manifest = Path(payload["source_manifest"])
        if not source_manifest.is_file():
            # A released dataset can be mounted at a different root.  Only
            # accept the colocated copy after the recorded digest matches.
            relocated = path.parent.parent / "dataset_manifest.json"
            if relocated.is_file() and file_sha256(relocated) == payload[
                    "source_manifest_sha256"]:
                source_manifest = relocated
        require(source_manifest.is_file(), "released PrimitiveWAM source manifest is missing")
        require(file_sha256(source_manifest) == payload["source_manifest_sha256"],
                "released PrimitiveWAM source manifest drift")
        source = json.loads(source_manifest.read_text())
        require(source.get("status") == "PASS", "PrimitiveWAM dataset release is not PASS")
        require(source.get("dataset_hash") == payload["dataset_hash"],
                "PrimitiveWAM dataset hash drift")
        self.renderer_contract = source.get("instruction_renderer", {}).get("contract")
        if (self.renderer_contract is None and
                source.get("schema") == "primitivewam-v10-joint-release/v1"):
            self.renderer_contract = self.V10_JOINT_RENDERER_CONTRACT
        require(self.renderer_contract in {RENDERER_CONTRACT, LEGACY_RENDERER_CONTRACT,
                                           V8_RENDERER_CONTRACT,
                                           self.V10_JOINT_RENDERER_CONTRACT},
                "PrimitiveWAM release renderer contract drift")
        require(payload.get("renderer_contract") == self.renderer_contract,
                "condition catalog and dataset renderer disagree")
        self.path = path
        self.dataset_hash = payload["dataset_hash"]
        self._conditions = {
            task: frozenset(row["condition"] for row in rows)
            for task, rows in payload["tasks"].items()
        }
        self._skills = payload.get("skill_references", {})

    def skill_references(self, task: str, *, lineage: str) -> tuple[dict[str, Any], ...]:
        rows = [dict(row) for row in self._skills.get(task, ())
                if row.get("lineage") == lineage]
        rows.sort(key=lambda row: min(interval[0] for interval in row["intervals"]))
        require(bool(rows), f"released Skill references are missing: {lineage}")
        return tuple(rows)

    def validate(self, task: str, step: PlannerSemanticStep | BimanualPrimitiveStep) -> str:
        condition = PrimitiveWAMInstructionRenderer().render(
            step, contract=self.renderer_contract)
        require(task in self._conditions, f"task absent from PrimitiveWAM release: {task}")
        require(condition in self._conditions[task],
                "runtime grounding is outside the released PrimitiveWAM canonical conditions: "
                f"task={task!r}, condition={condition!r}")
        return condition



@dataclass(frozen=True)
class PrimitiveWAMModelRequest:
    """No Task, SkillPlan, Memory, reasoning, or evaluator evidence can be stored here."""

    observation: Any
    proprioception: Any
    condition: str
    renderer_contract: str
    step_hash: str

    def validate(self) -> "PrimitiveWAMModelRequest":
        from awam.contracts.robodojo import TEMPLATE_CONTRACT
        require(self.observation is not None and self.proprioception is not None,
                "PrimitiveWAM observation and proprioception are required")
        require(bool(self.condition.strip()), "PrimitiveWAM condition is required")
        require(self.renderer_contract in {RENDERER_CONTRACT, LEGACY_RENDERER_CONTRACT,
                                           V8_RENDERER_CONTRACT, TEMPLATE_CONTRACT},
                "PrimitiveWAM renderer contract mismatch")
        require(bool(self.step_hash), "PrimitiveWAM step hash is required")
        return self


def build_primitivewam_request(*, observation: Any, proprioception: Any,
                               step: PlannerSemanticStep) -> PrimitiveWAMModelRequest:
    renderer = PrimitiveWAMInstructionRenderer()
    catalog_path = os.environ.get("PRIMITIVEWAM_RELEASED_CONDITIONS")
    contract = (_active_renderer_contract(catalog_path) if catalog_path
                else RENDERER_CONTRACT)
    return PrimitiveWAMModelRequest(
        observation=observation,
        proprioception=proprioception,
        condition=renderer.render(step, contract=contract),
        renderer_contract=contract,
        step_hash=canonical_hash(step),
    ).validate()


@lru_cache(maxsize=4)
def _active_renderer_contract(path: str) -> str:
    return ReleasedPrimitiveWAMConditions(path).renderer_contract


class PrimitiveInstructionRenderer:
    def render_step(self, step, *, benchmark="bicoord"):
        """Render complete source lanes under the explicitly selected benchmark."""
        if benchmark == "robodojo":
            instruction, _, _ = composition(step.get("left"), step.get("right"))
            return instruction
        if benchmark not in {"bicoord", "robotwin"}:
            raise ValueError(f"unsupported Primitive benchmark: {benchmark}")
        issues = instruction_issues(step)
        if issues:
            raise ValueError(f"invalid {benchmark} instruction: {issues}")
        return compose(step)

    def render(self, primitive, arguments, registry=(), interaction_mode="single_arm"):
        names = {"grasp": "Grasp", "lift": "Lift", "move": "Carry", "place": "Place",
                 "handover": "Handover", "press": "Press", "align": "Align",
                 "strike": "Strike", "rotate": "Reorient", "push": "Push",
                 "pull": "Pull", "pour": "Pour", "hold": "Hold", "shake": "Shake"}
        if primitive not in names:
            raise ValueError(f"unsupported native-to-V4 primitive: {primitive}")
        lookup = {row["instance_id"]: row for row in registry}

        def anchor(value):
            if isinstance(value, dict):
                return value
            if value is None:
                return None
            if value not in lookup:
                raise ValueError(f"missing explicit language anchor: {value}")
            return lookup[value]

        def lane(side):
            dual = interaction_mode == "dual_independent"
            target = arguments.get(f"{side}_object") if dual else arguments.get("object")
            reference = arguments.get(f"{side}_target") if dual else arguments.get("target")
            result = {"primitive": names[primitive], "target": anchor(target),
                      "reference": anchor(reference)}
            if primitive == "strike":
                result.update(target=anchor(arguments["target"]), reference=None,
                              tool=anchor(arguments["object"]))
            if primitive == "press":
                result["target_part"] = anchor(target)
            if arguments.get("relation") is not None:
                result["reference_relation"] = arguments["relation"]
            for key in ("goal_relation", "orientation_goal", "reference_frame", "support",
                        "motion_modifier", "hold_interval", "hold_state", "contents",
                        "tool", "receiver"):
                if key in arguments:
                    result[key] = (anchor(arguments[key]) if key in {"support", "tool", "receiver"}
                                   else arguments[key])
            if primitive == "handover":
                result["transfer"] = {"giver": arguments["source_arm"],
                                      "receiver": arguments["target_arm"]}
            return result

        both = interaction_mode in {"dual_independent", "bimanual_same_object", "handover"}
        active = ("left", "right") if both else (arguments["arm"],)
        dependency = ({"dual_independent": "parallel", "bimanual_same_object": "coupled",
                       "handover": "handover"}.get(interaction_mode, "none"))
        step = {side: lane(side) if side in active else None for side in ("left", "right")}
        step["dependency"] = dependency
        issues = instruction_issues(step)
        if issues:
            raise ValueError(f"native grounding cannot render shared V4 instruction: {issues}")
        return compose(step)
