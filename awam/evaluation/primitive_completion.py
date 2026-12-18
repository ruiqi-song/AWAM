"""Evaluate Primitive completion contracts over captured physical facts.

Predicates consume observation dictionaries and never read the simulator or
native task success directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


def _distance(left, right, dimensions=3) -> float:
    return math.sqrt(
        sum(
            (float(a) - float(b)) ** 2
            for a, b in zip(left[:dimensions], right[:dimensions])
        )
    )


def placement_accuracy(distance_m: float, tolerance_m: float) -> float:
    """Continuous, bounded Place accuracy from measured object/goal distance."""
    if not (
        math.isfinite(distance_m)
        and math.isfinite(tolerance_m)
        and distance_m >= 0.0
        and tolerance_m > 0.0
    ):
        raise ValueError("placement distance/tolerance is invalid")
    return float(math.exp(-distance_m / tolerance_m))


@dataclass
class PrimitiveCompletionEvaluator:
    """Evaluate one bound termination contract over consecutive live facts."""

    stable_actions: int = 3
    lift_height_m: float = 0.04
    approach_tolerance_m: float = 0.07
    placement_tolerance_m: float = 0.055
    orientation_tolerance_rad: float = 0.20
    articulation_delta: float = 0.20
    strike_displacement_m: float = 0.02
    strike_target_xy_tolerance_m: float = 0.02
    shake_displacement_m: float = 0.06
    shake_reversals: int = 2
    _stable_count: int = field(default=0, init=False)
    _progress: float = field(default=0.0, init=False)
    _motion_history: list[list[float]] = field(default_factory=list, init=False)

    def __post_init__(self):
        if self.stable_actions < 1:
            raise ValueError("stable_actions must be positive")

    @staticmethod
    def _target_xyz(facts, object_name):
        target = facts.get("target_xyz")
        if isinstance(target, dict):
            if object_name not in target:
                raise ValueError(f"target_xyz lacks object binding: {object_name}")
            return target[object_name]
        return target

    @staticmethod
    def _bindings(termination, facts):
        arguments = termination["arguments"]
        if termination["interaction_mode"] == "dual_independent":
            names = [arguments["left_object"], arguments["right_object"]]
            sides = ["left", "right"]
        elif termination["interaction_mode"] == "bimanual_same_object":
            names = [arguments["object"], arguments["object"]]
            sides = ["left", "right"]
        else:
            names = [arguments["object"]]
            sides = [arguments.get("arm") or arguments.get("target_arm")]
        if any(name not in facts["objects"] for name in names):
            raise ValueError("termination object binding is absent from physical facts")
        if any(side not in {"left", "right"} for side in sides):
            raise ValueError("termination requires a concrete left/right arm binding")
        return names, sides

    def evaluate(
        self, termination: dict[str, Any], before: Any, after: Any
    ) -> dict[str, Any]:
        if termination.get("contract") != "xprimitive/manipulation/termination/v1":
            raise ValueError("unsupported termination contract")
        predicate = termination.get("predicate")
        names, sides = self._bindings(termination, after)
        rows = [after["objects"][name] for name in names]
        held = [
            row["contacts"][f"{side}_gripper"] and after["grippers"][side]["closed"]
            for row, side in zip(rows, sides)
        ]
        retained = all(held)
        raw = False
        evidence: dict[str, Any] = {"retained_grasp": retained}
        place_phase: dict[str, Any] | None = None

        if predicate == "grasp_stable":
            raw = retained
            progress = (
                1.0
                if raw
                else (
                    0.7
                    if any(held)
                    else (
                        0.3
                        if any(after["grippers"][side]["closed"] for side in sides)
                        else 0.0
                    )
                )
            )
        elif predicate == "grasp_stable_clear_of_support":
            # Grasp is deliberately coarse: stable control plus observable
            # clearance is enough.  A fixed lift distance belongs to Lift,
            # not to the acquisition Primitive.
            clear = [not row["contacts"]["table_support"] for row in rows]
            raw = retained and all(clear)
            evidence["clear_of_support"] = clear
            progress = (0.7 if retained else 0.0) + (0.3 if all(clear) else 0.0)
        elif predicate == "stable_hold_clear_of_support":
            gains = [
                row["xyz"][2] - before["objects"][name]["xyz"][2]
                for row, name in zip(rows, names)
            ]
            clear = [not row["contacts"]["table_support"] for row in rows]
            raw = retained and all(clear) and min(gains) >= self.lift_height_m
            evidence.update({"height_gain_m": gains, "clear_of_support": clear})
            progress = min(
                1.0,
                (0.4 if retained else 0.0)
                + (0.2 if all(clear) else 0.0)
                + 0.4 * min(1.0, max(0.0, min(gains) / self.lift_height_m)),
            )
        elif predicate == "target_approached":
            if after.get("target_xyz") is None:
                raise ValueError("move termination requires target_xyz")
            distances = [
                _distance(row["xyz"], self._target_xyz(after, name))
                for row, name in zip(rows, names)
            ]
            initial = [
                _distance(
                    before["objects"][name]["xyz"], self._target_xyz(before, name)
                )
                for name in names
            ]
            raw = retained and max(distances) <= self.approach_tolerance_m
            evidence["target_distance_m"] = distances
            ratio = max(0.0, min(1.0, 1.0 - max(distances) / max(max(initial), 1e-6)))
            progress = min(1.0, (0.35 if retained else 0.0) + 0.65 * ratio)
        elif predicate == "placement_stable":
            if after.get("target_xyz") is None:
                raise ValueError("place termination requires target_xyz")
            distances = [
                _distance(row["xyz"], self._target_xyz(after, name))
                for row, name in zip(rows, names)
            ]
            # Placement is an object-state predicate; actuator opening alone
            # cannot establish physical clearance from the gripper.
            # Not holding is not equivalent to being clear of both grippers:
            # a closing command can stop while a finger still contacts the body.
            released = all(
                not row["contacts"]["left_gripper"]
                and not row["contacts"]["right_gripper"]
                for row in rows
            )
            support_policy = after.get("support_policy", "target_or_table_contact")
            if support_policy == "all_target_contacts":
                supported = all(
                    bool(row["contacts"].get("target_contacts"))
                    and all(row["contacts"]["target_contacts"].values())
                    for row in rows
                )
            elif support_policy == "target_contact":
                supported = all(row["contacts"]["target_contact"] for row in rows)
            elif support_policy == "target_or_table_contact":
                supported = all(
                    row["contacts"]["target_contact"]
                    or row["contacts"]["table_support"]
                    for row in rows
                )
            else:
                raise ValueError(f"unknown physical support policy: {support_policy}")
            max_distance = max(distances)
            accuracy = placement_accuracy(max_distance, self.placement_tolerance_m)
            raw = released and supported and max_distance <= self.placement_tolerance_m
            evidence.update(
                {
                    "target_distance_m": distances,
                    "released": released,
                    "placement_tolerance_m": self.placement_tolerance_m,
                    "placement_accuracy": accuracy,
                    "supported": supported,
                    "support_policy": support_policy,
                }
            )
            place_phase = {
                "schema": "robotwin-place-phase-evidence/v1",
                "target_relation_satisfied": bool(
                    supported and max_distance <= self.placement_tolerance_m
                ),
                "release_observed": bool(released),
            }
            # Accuracy stays continuous outside the success tolerance. Release
            # and support cannot by themselves manufacture completion, while a
            # closer safe placement always ranks above a farther equivalent one.
            progress = min(
                1.0,
                0.50 * accuracy
                + (0.25 if supported else 0.0)
                + (0.25 if released else 0.0),
            )
        elif predicate == "placement_goal_reached":
            if after.get("target_xyz") is None:
                raise ValueError("placement goal requires target_xyz")
            parameters = termination.get("predicate_parameters", {})
            tolerances = parameters["position_abs_tolerance_xyz_m"]
            position_errors = [
                [
                    abs(value - target)
                    for value, target in zip(row["xyz"], self._target_xyz(after, name))
                ]
                for row, name in zip(rows, names)
            ]
            quaternion_spreads = [
                max(abs(value) for value in row["quaternion"])
                - min(abs(value) for value in row["quaternion"])
                for row in rows
            ]
            released = not retained
            both_open = all(
                after["grippers"][side]["open"] for side in ("left", "right")
            )
            positioned = all(
                all(error < tolerance for error, tolerance in zip(errors, tolerances))
                for errors in position_errors
            )
            oriented = all(
                value < parameters["quaternion_component_spread_max"]
                for value in quaternion_spreads
            )
            grippers_ok = (
                both_open if parameters["require_both_grippers_open"] else released
            )
            raw = positioned and oriented and grippers_ok
            evidence.update(
                {
                    "position_abs_error_xyz_m": position_errors,
                    "position_abs_tolerance_xyz_m": tolerances,
                    "quaternion_component_spread": quaternion_spreads,
                    "quaternion_component_spread_max": parameters[
                        "quaternion_component_spread_max"
                    ],
                    "both_grippers_open": both_open,
                    "released": released,
                }
            )
            place_phase = {
                "schema": "robotwin-place-phase-evidence/v1",
                "target_relation_satisfied": bool(positioned and oriented),
                "release_observed": bool(released),
            }
            position_score = min(
                1.0,
                min(
                    tolerance / max(error, tolerance)
                    for errors in position_errors
                    for error, tolerance in zip(errors, tolerances)
                ),
            )
            progress = (
                0.6 * position_score + 0.2 * float(oriented) + 0.2 * float(grippers_ok)
            )
        elif predicate == "transfer_stable":
            target_side = termination["arguments"]["target_arm"]
            source_side = "right" if target_side == "left" else "left"
            row = rows[0]
            target_holds = (
                row["contacts"][f"{target_side}_gripper"]
                and after["grippers"][target_side]["closed"]
            )
            source_released = (
                not row["contacts"][f"{source_side}_gripper"]
                and after["grippers"][source_side]["open"]
            )
            raw = target_holds and source_released
            evidence.update(
                {"target_holds": target_holds, "source_released": source_released}
            )
            progress = (0.5 if target_holds else 0.0) + (
                0.5 if source_released else 0.0
            )
        elif predicate == "impact_goal":
            # Strike binds ``object`` to the retained tool and ``target`` to
            # the affected actor.  Contact alone is a Press; require measured
            # tool motion between the two physical observations as evidence
            # that an impact was actually delivered.
            displacements = [
                _distance(row["xyz"], before["objects"][name]["xyz"])
                for row, name in zip(rows, names)
            ]
            if after.get("target_xyz") is None:
                raise ValueError("strike termination requires target_xyz")
            target_xy_errors = [
                [
                    abs(value - target)
                    for value, target in zip(
                        row["xyz"][:2], self._target_xyz(after, name)[:2]
                    )
                ]
                for row, name in zip(rows, names)
            ]
            target_contact = all(row["contacts"]["target_contact"] for row in rows)
            moved = min(displacements) >= self.strike_displacement_m
            aligned = all(
                max(errors) < self.strike_target_xy_tolerance_m
                for errors in target_xy_errors
            )
            raw = retained and target_contact and moved and aligned
            evidence.update(
                {
                    "target_contact": target_contact,
                    "tool_displacement_m": displacements,
                    "minimum_tool_displacement_m": self.strike_displacement_m,
                    "target_xy_abs_error_m": target_xy_errors,
                    "target_xy_tolerance_m": self.strike_target_xy_tolerance_m,
                    "target_xy_aligned": aligned,
                }
            )
            progress = (
                (0.35 if retained else 0.0)
                + (0.25 if target_contact else 0.0)
                + (0.20 if aligned else 0.0)
                + 0.20 * min(1.0, min(displacements) / self.strike_displacement_m)
            )
        elif predicate == "contact_maintained":
            # A direct press (alarm button, bell, stapler) binds object and
            # target to the same actor.  In that case the observable event is
            # gripper-to-actor contact; requiring actor-to-itself contact is
            # impossible.  Tool-mediated presses retain the original held-tool
            # plus tool-to-distinct-target requirement.
            direct_effector_target = termination["arguments"].get(
                "object"
            ) == termination["arguments"].get("target")
            direct_contact = all(
                row["contacts"][f"{side}_gripper"] for row, side in zip(rows, sides)
            )
            target_contact = (
                direct_contact
                if direct_effector_target
                else all(row["contacts"]["target_contact"] for row in rows)
            )
            raw = (
                direct_contact
                if direct_effector_target
                else retained and target_contact
            )
            evidence.update(
                {
                    "target_contact": target_contact,
                    "direct_effector_contact": direct_contact,
                    "direct_effector_target": direct_effector_target,
                }
            )
            progress = (
                1.0
                if direct_effector_target and direct_contact
                else (0.5 if retained else 0.0) + (0.5 if target_contact else 0.0)
            )
        elif predicate == "contact_displacement_reached":
            if after.get("target_xyz") is None:
                raise ValueError("push termination requires target_xyz")
            distances = [
                _distance(row["xyz"], self._target_xyz(after, name))
                for row, name in zip(rows, names)
            ]
            target_contact = all(row["contacts"]["target_contact"] for row in rows)
            raw = target_contact and max(distances) <= self.approach_tolerance_m
            evidence.update(
                {"target_contact": target_contact, "target_distance_m": distances}
            )
            progress = (0.5 if target_contact else 0.0) + 0.5 * max(
                0.0, 1.0 - max(distances) / self.approach_tolerance_m
            )
        elif predicate == "insertion_stable":
            if after.get("target_xyz") is None:
                raise ValueError("insert termination requires target_xyz")
            distances = [
                _distance(row["xyz"], self._target_xyz(after, name))
                for row, name in zip(rows, names)
            ]
            target_contact = all(row["contacts"]["target_contact"] for row in rows)
            released = not retained
            raw = (
                target_contact
                and released
                and max(distances) <= self.placement_tolerance_m
            )
            evidence.update(
                {
                    "target_contact": target_contact,
                    "released": released,
                    "target_distance_m": distances,
                }
            )
            progress = (
                (0.35 if target_contact else 0.0)
                + (0.30 if released else 0.0)
                + 0.35 * max(0.0, 1.0 - max(distances) / self.placement_tolerance_m)
            )
        elif predicate in {"pose_aligned", "scan_pose_maintained"}:
            if after.get("target_xyz") is None:
                raise ValueError(f"{predicate} requires target_xyz")
            distances = [
                _distance(row["xyz"], self._target_xyz(after, name))
                for row, name in zip(rows, names)
            ]
            target_q = after.get("target_quaternion")
            orientation_errors = []
            if target_q is not None:
                for row in rows:
                    dot = min(
                        1.0,
                        abs(sum(a * b for a, b in zip(row["quaternion"], target_q))),
                    )
                    orientation_errors.append(2.0 * math.acos(dot))
            oriented = (
                not orientation_errors
                or max(orientation_errors) <= self.orientation_tolerance_rad
            )
            raw = retained and max(distances) <= self.approach_tolerance_m and oriented
            evidence.update(
                {
                    "target_distance_m": distances,
                    "orientation_error_rad": orientation_errors,
                }
            )
            progress = min(
                1.0,
                (0.35 if retained else 0.0)
                + 0.45 * max(0.0, 1.0 - max(distances) / self.approach_tolerance_m)
                + (0.20 if oriented else 0.0),
            )
        elif predicate == "articulation_displaced":
            deltas = []
            for name in names:
                initial, final = before["objects"][name].get("qpos", []), after[
                    "objects"
                ][name].get("qpos", [])
                deltas.append(
                    max((abs(a - b) for a, b in zip(initial, final)), default=0.0)
                )
            raw = min(deltas) >= self.articulation_delta
            evidence["articulation_delta"] = deltas
            progress = min(1.0, min(deltas) / self.articulation_delta)
        elif predicate == "articulation_target_reached":
            parameters = termination.get("predicate_parameters", {})
            index = parameters.get("joint_index")
            side = parameters.get("target_limit")
            tolerance = parameters.get("tolerance")
            if (
                type(index) is not int
                or side not in {"lower", "upper"}
                or not isinstance(tolerance, (int, float))
                or tolerance <= 0
            ):
                raise ValueError("invalid articulation target termination parameters")
            reached, values, targets = [], [], []
            for row in rows:
                qpos, limits = row.get("qpos", []), row.get("qlimits", [])
                if (
                    index >= len(qpos)
                    or index >= len(limits)
                    or len(limits[index]) != 2
                ):
                    raise ValueError("articulation target evidence is unavailable")
                value = qpos[index]
                target = limits[index][1 if side == "upper" else 0]
                if not isinstance(target, (int, float)) or not math.isfinite(target):
                    raise ValueError(
                        "articulation target limit evidence is unavailable"
                    )
                values.append(value)
                targets.append(target)
                reached.append(
                    value >= target - tolerance
                    if side == "upper"
                    else value <= target + tolerance
                )
            raw = all(reached)
            evidence.update(
                {
                    "joint_index": index,
                    "joint_value": values,
                    "target_limit": side,
                    "target_value": targets,
                    "tolerance": tolerance,
                }
            )
            errors = [abs(value - target) for value, target in zip(values, targets)]
            spans = [
                max(abs(limit[1] - limit[0]), 1e-6)
                for row in rows
                for limit in [row["qlimits"][index]]
            ]
            progress = min(
                1.0,
                min(max(0.0, 1.0 - error / span) for error, span in zip(errors, spans)),
            )
        elif predicate == "articulation_fraction_reached":
            parameters = termination.get("predicate_parameters", {})
            index = parameters["joint_index"]
            upper = parameters["target_limit"] == "upper"
            values, targets, reached, spans = [], [], [], []
            for row in rows:
                qpos, limits = row.get("qpos", []), row.get("qlimits", [])
                if (
                    index >= len(qpos)
                    or index >= len(limits)
                    or len(limits[index]) != 2
                ):
                    raise ValueError("articulation fraction evidence is unavailable")
                lower_limit, upper_limit = limits[index]
                if not all(
                    isinstance(value, (int, float)) and math.isfinite(value)
                    for value in (lower_limit, upper_limit)
                ):
                    raise ValueError("articulation fraction limits are unavailable")
                span = upper_limit - lower_limit
                target = (
                    lower_limit + parameters["fraction"] * span
                    if upper
                    else upper_limit - parameters["fraction"] * span
                )
                value = qpos[index]
                values.append(value)
                targets.append(target)
                spans.append(max(abs(span), 1e-6))
                reached.append(
                    value >= target - parameters["tolerance"]
                    if upper
                    else value <= target + parameters["tolerance"]
                )
            raw = all(reached)
            evidence.update(
                {
                    "joint_index": index,
                    "joint_value": values,
                    "target_limit": parameters["target_limit"],
                    "target_fraction": parameters["fraction"],
                    "target_value": targets,
                    "tolerance": parameters["tolerance"],
                }
            )
            progress = min(
                1.0,
                min(
                    (
                        (value - (target - parameters["fraction"] * span))
                        / max(parameters["fraction"] * span, 1e-6)
                        if upper
                        else ((target + parameters["fraction"] * span) - value)
                        / max(parameters["fraction"] * span, 1e-6)
                    )
                    for value, target, span in zip(values, targets, spans)
                ),
            )
        elif predicate in {"orientation_changed", "tilt_reached"}:
            qpos_deltas = []
            for name in names:
                initial_qpos = before["objects"][name].get("qpos", [])
                final_qpos = after["objects"][name].get("qpos", [])
                qpos_deltas.append(
                    max(
                        (abs(a - b) for a, b in zip(initial_qpos, final_qpos)),
                        default=0.0,
                    )
                )
            angles = []
            for name, row in zip(names, rows):
                initial = before["objects"][name]["quaternion"]
                dot = min(
                    1.0, abs(sum(a * b for a, b in zip(initial, row["quaternion"])))
                )
                angles.append(2.0 * math.acos(dot))
            threshold = 0.35 if predicate == "orientation_changed" else 0.50
            articulated = (
                bool(qpos_deltas) and min(qpos_deltas) >= self.articulation_delta
            )
            raw = articulated or (retained and min(angles) >= threshold)
            evidence.update(
                {
                    "orientation_delta_rad": angles,
                    "articulation_delta": qpos_deltas,
                    "articulated_object_mode": bool(any(qpos_deltas)),
                }
            )
            progress = (
                min(1.0, min(qpos_deltas) / self.articulation_delta)
                if any(qpos_deltas)
                else min(
                    1.0, (0.3 if retained else 0.0) + 0.7 * min(angles) / threshold
                )
            )
        elif predicate == "pour_contact_reached":
            target_contact = all(row["contacts"]["target_contact"] for row in rows)
            initial_q = [before["objects"][name]["quaternion"] for name in names]
            angles = []
            for q0, row in zip(initial_q, rows):
                dot = min(1.0, abs(sum(a * b for a, b in zip(q0, row["quaternion"]))))
                angles.append(2.0 * math.acos(dot))
            raw = retained and target_contact and min(angles) >= 0.50
            evidence.update({"target_contact": target_contact, "tilt_rad": angles})
            progress = (
                (0.35 if retained else 0.0)
                + (0.30 if target_contact else 0.0)
                + 0.35 * min(1.0, min(angles) / 0.50)
            )
        elif predicate == "hanging_stable":
            target_contact = all(row["contacts"]["target_contact"] for row in rows)
            released = not retained
            gains = [
                row["xyz"][2] - before["objects"][name]["xyz"][2]
                for row, name in zip(rows, names)
            ]
            raw = target_contact and released and min(gains) > 0.0
            evidence.update(
                {
                    "target_contact": target_contact,
                    "released": released,
                    "height_gain_m": gains,
                }
            )
            progress = (
                (0.4 if target_contact else 0.0)
                + (0.3 if released else 0.0)
                + 0.3 * min(1.0, max(0.0, min(gains)) / self.lift_height_m)
            )
        elif predicate == "oscillation_completed":
            center = [
                sum(row["xyz"][axis] for row in rows) / len(rows) for axis in range(3)
            ]
            self._motion_history.append(center)
            axis = max(
                range(3),
                key=lambda value: max(
                    (p[value] for p in self._motion_history), default=0
                )
                - min((p[value] for p in self._motion_history), default=0),
            )
            values = [point[axis] for point in self._motion_history]
            span = max(values) - min(values) if values else 0.0
            signs = [
                1 if b > a else -1 if b < a else 0 for a, b in zip(values, values[1:])
            ]
            signs = [value for value in signs if value]
            reversals = sum(a != b for a, b in zip(signs, signs[1:]))
            raw = (
                retained
                and span >= self.shake_displacement_m
                and reversals >= self.shake_reversals
            )
            evidence.update(
                {
                    "motion_axis": axis,
                    "displacement_span_m": span,
                    "direction_reversals": reversals,
                }
            )
            progress = min(
                1.0,
                (0.3 if retained else 0.0)
                + 0.35 * span / self.shake_displacement_m
                + 0.35 * reversals / self.shake_reversals,
            )
        else:
            raise ValueError(f"unsupported Primitive predicate: {predicate!r}")

        self._stable_count = self._stable_count + 1 if raw else 0
        satisfied = self._stable_count >= self.stable_actions
        if place_phase is not None:
            place_phase.update(
                {
                    "post_release_stable_action_count": int(self._stable_count),
                    "required_stable_actions": int(self.stable_actions),
                    "post_release_stable": bool(satisfied),
                }
            )
            evidence["place_phase"] = place_phase
        self._progress = max(
            self._progress, 1.0 if satisfied else min(float(progress), 0.99)
        )
        return {
            "verified": True,
            "source": "robotwin_evaluator",
            "predicate": predicate,
            "predicate_satisfied": satisfied,
            "stable_action_count": self._stable_count,
            "progress": self._progress,
            "evidence": evidence,
        }
