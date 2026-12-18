"""Chunk-boundary simulator verification for resolved Primitive calls."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping

from awam.contracts.primitive import (
    PlannerPrimitiveLane, PlannerSemanticStep, PrimitiveArguments,
)
from awam.evaluation.primitive_completion import PrimitiveCompletionEvaluator
from awam.simulation.physics import capture_primitive_facts


@dataclass
class SimulatorPrimitiveVerifier:
    """Bind one reset-local tool call and retain predicate stability by lane."""

    adapter: Any
    facts_audit_path: Path | None = None

    def __post_init__(self) -> None:
        self._bindings: dict[str, dict[str, Any]] = {}
        self._evaluators: dict[tuple[str, str], PrimitiveCompletionEvaluator] = {}
        self._initial_facts: dict[tuple[str, str], dict[str, Any]] = {}
        self._active_keys: dict[str, tuple[str, str]] = {}

    def reset_stability(self) -> None:
        """Drop temporal predicate state after an explicit posture discontinuity."""
        self._evaluators.clear()
        self._initial_facts.clear()
        self._active_keys.clear()

    def _planner_step(self, resolved: Any) -> PlannerSemanticStep:
        anchors = self.adapter.objects()
        semantic_step = resolved.planned.step

        def resolve_anchor(value: Any, *, side: str, primitive: str,
                           role: str) -> Any:
            anchor = anchors.get(value.instance_id)
            if anchor is not None:
                return anchor
            resolver = getattr(self.adapter, "resolve_semantic_anchor", None)
            if callable(resolver) and str(value.instance_id).startswith("semantic-role:"):
                return resolver(
                    expression=value.referring_expression, side=side,
                    primitive=primitive, role=role)
            raise ValueError(f"simulator verifier lacks {role} anchor: {value.instance_id}")

        def lane(value: Any, side: str) -> PlannerPrimitiveLane | None:
            if value is None:
                return None
            reference = value.arguments.reference
            target = resolve_anchor(
                value.arguments.target, side=side, primitive=value.primitive,
                role="target")
            resolved_reference = (resolve_anchor(
                reference, side=side, primitive=value.primitive, role="reference")
                if reference is not None else None)
            return PlannerPrimitiveLane(
                primitive=value.primitive,
                arguments=PrimitiveArguments(
                    target=target, reference=resolved_reference,
                ),
            )

        # Public PrimitiveLaneCall intentionally contains referring expressions
        # only. Physical identity remains private on the released semantic step.
        left = lane(semantic_step.left, "left")
        right = lane(semantic_step.right, "right")
        dependency = "parallel" if left is not None and right is not None else "none"
        dependency_resolver = getattr(self.adapter, "resolve_semantic_dependency", None)
        if callable(dependency_resolver):
            dependency = dependency_resolver(left, right)
        return PlannerSemanticStep(
            step_id=resolved.condition_id, left=left, right=right,
            dependency=dependency,
            skill_id="simulator-termination-verification",
            local_execution_goal=resolved.instruction,
        )

    @staticmethod
    def _lane_specs(bound: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        if bound.get("interaction_mode") == "bimanual_mixed":
            return dict(bound.get("lane_specs") or {})
        args = bound.get("arguments") or {}
        arm = args.get("arm")
        if arm in {"left", "right"}:
            return {str(arm): bound}
        if arm == "both":
            return {"both": bound}
        if args.get("target_arm") in {"left", "right"}:
            return {str(args["target_arm"]): bound}
        return {"combined": bound}

    def _target(self, object_id: str, target_id: str | None) -> tuple[Any, Any]:
        if target_id is None:
            return None, None
        actor = self.adapter.actors.get(target_id)
        if actor is not None:
            return actor, None
        resolver = getattr(self.adapter, "resolve_reference", None)
        if callable(resolver):
            return resolver(object_id, target_id)
        return None, None

    def _facts(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        if "live_objects" in spec:
            target_xyz = spec.get("live_target_xyz")
            if callable(target_xyz):
                target_xyz = target_xyz()
            facts = capture_primitive_facts(
                self.adapter.wrapper.env, objects=spec["live_objects"],
                target=spec.get("live_target"), target_xyz=target_xyz)
            facts["support_policy"] = spec.get("support_policy", "target_or_table_contact")
            return facts
        termination = spec.get("termination") or {}
        args = termination.get("arguments") or {}
        names = [args[key] for key in ("object", "left_object", "right_object")
                 if args.get(key)]
        objects = {name: self.adapter.actors[name] for name in dict.fromkeys(names)
                   if name in self.adapter.actors}
        if len(objects) != len(set(names)):
            missing = sorted(set(names) - set(objects))
            raise ValueError(f"simulator verifier lacks physical actors: {missing}")
        target_ids = [args[key] for key in ("target", "support") if args.get(key)]
        target_id = target_ids[0] if len(set(target_ids)) == 1 else None
        object_id = names[0] if names else ""
        target, target_xyz = self._target(object_id, target_id)
        if target_id is not None and target is None and target_xyz is None:
            raise ValueError(f"simulator verifier cannot resolve target: {target_id}")
        return capture_primitive_facts(
            self.adapter.wrapper.env, objects=objects,
            target=target, target_xyz=target_xyz)

    def capture(self, resolved: Any) -> dict[str, Any]:
        start = perf_counter()
        try:
            bound = self._bindings.get(resolved.condition_id)
            if bound is None:
                live_bind = getattr(self.adapter, "bind_live_primitive", None)
                bound = (live_bind(resolved) if callable(live_bind)
                         else self.adapter.bind_step(self._planner_step(resolved)))
                self._bindings[resolved.condition_id] = bound
            return {"status": "BOUND", "bound": bound,
                    "facts": {side: self._facts(spec)
                              for side, spec in self._lane_specs(bound).items()},
                    "capture_ms": (perf_counter() - start) * 1000}
        except Exception as exc:
            return {"status": "UNVERIFIED", "error": f"{type(exc).__name__}: {exc}"}

    def evaluate(self, resolved: Any, before: Any, after: Any) -> dict[str, Any]:
        if before.get("status") != "BOUND" or after.get("status") != "BOUND":
            self.reset_stability()
            return {"primitive_completion": "unverified",
                    "provider": "robotwin_primitive_termination/v1",
                    "binding_error": before.get("error") or after.get("error")}
        bound = before["bound"]
        lane_results = {}
        specs = self._lane_specs(bound)
        for side in set(self._active_keys) - set(specs):
            key = self._active_keys.pop(side)
            self._evaluators.pop(key, None)
            self._initial_facts.pop(key, None)
        for side, spec in specs.items():
            # Stability belongs to a continuous physical lane goal, not the
            # complete bimanual WAM condition. A peer-lane change preserves it;
            # changing this lane or omitting it breaks continuity.
            key = (json.dumps(spec["termination"], sort_keys=True), side)
            previous = self._active_keys.get(side)
            if previous != key:
                if previous is not None:
                    self._evaluators.pop(previous, None)
                    self._initial_facts.pop(previous, None)
                self._active_keys[side] = key
            evaluator = self._evaluators.setdefault(
                key, PrimitiveCompletionEvaluator())
            try:
                initial = before["facts"][side]
                if spec["termination"].get("predicate") == "stable_hold_clear_of_support":
                    # Lift measures clearance gained since this lane goal
                    # began. A later holding chunk must not move its baseline.
                    # Other predicates retain their existing chunk sampling.
                    if key not in self._initial_facts:
                        self._initial_facts[key] = deepcopy(initial)
                    initial = self._initial_facts[key]
                lane_results[side] = evaluator.evaluate(
                    spec["termination"], initial, after["facts"][side])
            except Exception as exc:
                self._evaluators.pop(key, None)
                self._initial_facts.pop(key, None)
                self._active_keys.pop(side, None)
                lane_results[side] = {
                    "verified": False, "error": f"{type(exc).__name__}: {exc}"}
        verified = bool(lane_results) and all(
            row.get("verified") is True for row in lane_results.values())
        completed = verified and all(
            row.get("predicate_satisfied") is True for row in lane_results.values())
        result = {
            "primitive_completion": (
                "completed" if completed else "incomplete" if verified else "unverified"),
            "provider": "robotwin_primitive_termination/v1",
            "verifier_revision": "lane_goal_lift_baseline/v3",
            "stability_sampling": "consecutive executed chunk endpoints; not intra-chunk time",
            "lanes": lane_results,
            "capture_ms": {"before": before.get("capture_ms"),
                           "after": after.get("capture_ms")},
            **({"grounding": bound["grounding"]} if "grounding" in bound else {}),
        }
        if self.facts_audit_path is not None:
            self.facts_audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.facts_audit_path.open("a") as stream:
                stream.write(json.dumps({
                    "schema": "awam-private-primitive-physical-facts-v1",
                    "condition_id": resolved.condition_id,
                    "before": before["facts"], "after": after["facts"],
                    "termination": {side: spec["termination"] for side, spec in specs.items()},
                    "verdict": result,
                }, ensure_ascii=False) + "\n")
        return result


__all__ = ["SimulatorPrimitiveVerifier"]
