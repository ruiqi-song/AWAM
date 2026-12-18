"""Private grounded Primitive records used only by simulator adapters.

Planner actions use structural lane calls; these records preserve private
termination and actor-binding evidence outside the model-visible protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Dataset-native verbs and private semantic records share one exact mapping.
# Public benchmark tool vocabularies remain independently validated.
NATIVE_TO_SEMANTIC = {
    "grasp": "Grasp",
    "lift": "Lift",
    "move": "Carry",
    "place": "Place",
    "handover": "Handover",
    "press": "Press",
    "pull": "Pull",
    "shake": "Shake",
    "align": "Align",
    "hold": "Hold",
    "pour": "Pour",
    "rotate": "Reorient",
    "push": "Push",
    "strike": "Strike",
    "insert": "Insert",
    "tool_manipulate": "ToolManipulate",
}
SEMANTIC_TO_NATIVE = {value: key for key, value in NATIVE_TO_SEMANTIC.items()}


SEMANTIC_PRIMITIVES = frozenset(
    {
        "Grasp",
        "Lift",
        "Carry",
        "Place",
        "Align",
        "Insert",
        "Rotate",
        "Push",
        "Pull",
        "Pour",
        "Handover",
        "Hold",
        "Reorient",
        "Press",
        "ToolManipulate",
        "Shake",
        "Strike",
    }
)
ARM_ROLES = frozenset(
    {
        "manipulator",
        "carrier",
        "receiver",
        "giver",
        "stabilizer",
        "reference",
    }
)
DEPENDENCIES = frozenset(
    {
        "none",
        "parallel",
        "synchronous",
        "asymmetric",
        "coupled",
        "handover",
    }
)


def _nonempty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty")


@dataclass(frozen=True)
class ObjectAnchor:
    instance_id: str
    category: str
    referring_expression: str
    observable_attributes: dict[str, Any]
    provider: str

    def validate(self) -> None:
        for name in ("instance_id", "category", "referring_expression", "provider"):
            _nonempty(getattr(self, name), f"anchor.{name}")
        if not self.observable_attributes:
            raise ValueError("anchor requires observable attributes")


@dataclass(frozen=True)
class PrimitiveArguments:
    target: ObjectAnchor
    reference: ObjectAnchor | None = None
    part_anchor: ObjectAnchor | None = None
    parameters: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        self.target.validate()
        if self.reference is not None:
            self.reference.validate()
        if self.part_anchor is not None:
            self.part_anchor.validate()


@dataclass(frozen=True)
class PlannerPrimitiveLane:
    """The complete semantic decision made by the frozen Planner for one lane."""

    primitive: str
    arguments: PrimitiveArguments

    def validate(self) -> None:
        if self.primitive not in SEMANTIC_PRIMITIVES:
            raise ValueError(f"non-V4 primitive: {self.primitive}")
        self.arguments.validate()


@dataclass(frozen=True)
class ArmPrimitive:
    primitive: str
    role: str
    arguments: PrimitiveArguments
    primitive_interval: tuple[int, int]
    termination_contract_id: str

    def validate(self) -> None:
        if self.primitive not in SEMANTIC_PRIMITIVES:
            raise ValueError(f"non-V4 primitive: {self.primitive}")
        if self.role not in ARM_ROLES:
            raise ValueError(f"invalid arm role: {self.role}")
        start, end = self.primitive_interval
        if start < 0 or end < start:
            raise ValueError("invalid inclusive primitive interval")
        self.arguments.validate()
        _nonempty(self.termination_contract_id, "termination contract id")


@dataclass(frozen=True)
class PlannerSemanticStep:
    """Frozen Planner output; deliberately contains no runtime/evaluator fields."""

    step_id: str
    left: PlannerPrimitiveLane | None
    right: PlannerPrimitiveLane | None
    dependency: str
    skill_id: str
    local_execution_goal: str | None = None

    def validate(self) -> None:
        _nonempty(self.step_id, "step_id")
        if self.left is None and self.right is None:
            raise ValueError("a planner step must have an active lane")
        if self.left is not None:
            self.left.validate()
        if self.right is not None:
            self.right.validate()
        if self.dependency not in DEPENDENCIES:
            raise ValueError(f"invalid v41 dependency: {self.dependency}")
        _nonempty(self.skill_id, "skill_id")
        if self.local_execution_goal is not None:
            _nonempty(self.local_execution_goal, "local_execution_goal")
        active = [lane for lane in (self.left, self.right) if lane is not None]
        if self.dependency == "none" and len(active) != 1:
            raise ValueError("v41 dependency none requires exactly one active lane")
        if self.dependency != "none" and len(active) != 2:
            raise ValueError("bimanual v41 dependency requires two active lanes")
        if self.dependency == "handover":
            primitives = {lane.primitive for lane in active}
            if (not primitives.issubset({"Carry", "Handover", "Grasp"})) or active[
                0
            ].arguments.target.instance_id != active[1].arguments.target.instance_id:
                raise ValueError(
                    "handover phase requires Carry/Handover/Grasp lanes on one object"
                )


@dataclass(frozen=True)
class ExecutionBudget:
    max_wam_calls: int
    max_action_steps: int
    termination_stable_steps: int

    def validate(self) -> None:
        if (
            min(
                self.max_wam_calls, self.max_action_steps, self.termination_stable_steps
            )
            < 1
        ):
            raise ValueError("execution budgets must be positive")


@dataclass(frozen=True)
class BimanualPrimitiveStep:
    step_id: str
    left: ArmPrimitive | None
    right: ArmPrimitive | None
    dependency: str
    skill_id: str
    execution_budget: ExecutionBudget
    local_execution_goal: str | None = None
    dependency_evidence: dict[str, Any] = field(default_factory=dict)
    execute_then_replan: bool = True

    def validate(self) -> None:
        _nonempty(self.step_id, "step_id")
        if self.left is None and self.right is None:
            raise ValueError("a bimanual step must have an active lane")
        if self.left is not None:
            self.left.validate()
        if self.right is not None:
            self.right.validate()
        if self.dependency not in DEPENDENCIES:
            raise ValueError(f"invalid v41 dependency: {self.dependency}")
        _nonempty(self.skill_id, "skill_id")
        self.execution_budget.validate()
        if self.local_execution_goal is not None:
            _nonempty(self.local_execution_goal, "local_execution_goal")
        if self.execute_then_replan is not True:
            raise ValueError("V4 dataset steps must execute then replan")

    def planner_step(self) -> PlannerSemanticStep:
        """Project an executable/annotation step onto the frozen Planner contract."""

        def lane(value: ArmPrimitive | None) -> PlannerPrimitiveLane | None:
            if value is None:
                return None
            return PlannerPrimitiveLane(
                primitive=value.primitive,
                arguments=value.arguments,
            )

        result = PlannerSemanticStep(
            step_id=self.step_id,
            left=lane(self.left),
            right=lane(self.right),
            dependency=self.dependency,
            skill_id=self.skill_id,
            local_execution_goal=self.local_execution_goal,
        )
        result.validate()
        return result
