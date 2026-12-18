"""Deployable command-versus-measured gripper observables."""

from __future__ import annotations

from typing import Any

import numpy as np


def measured_gripper_observables(env: Any, side: str) -> dict[str, Any]:
    """Read command and physical finger joint state without scene/contact truth."""
    command = float(getattr(env.robot, f"get_{side}_gripper_val")())
    result: dict[str, Any] = {
        "gripper_command": command,
        "gripper_open": bool(getattr(env, f"is_{side}_gripper_open")()),
        "gripper_closed": bool(getattr(env, f"is_{side}_gripper_close")()),
        "measurement_status": "UNAVAILABLE",
        "measured_physical_opening": None,
        "close_obstructed": None,
        "close_obstructed_semantics": (
            "commanded-close residual only; supports possible material obstruction, "
            "not target identity or possession truth"
        ),
    }
    try:
        entity = getattr(env.robot, f"{side}_entity")
        active_joints = getattr(env.robot, f"{side}_active_joints")
        gripper_joint = getattr(env.robot, f"{side}_gripper")[0][0]
        gripper_index = active_joints.index(gripper_joint)
        physical_qpos = float(np.asarray(entity.get_qpos())[gripper_index])
        scale = np.asarray(getattr(env.robot, f"{side}_gripper_scale"), dtype=np.float64)
        if scale.shape != (2,) or abs(float(scale[1] - scale[0])) < 1e-12:
            raise ValueError("invalid gripper normalization scale")
        opening = float(np.clip((physical_qpos - scale[0]) / (scale[1] - scale[0]), 0., 1.))
    except (AttributeError, IndexError, ValueError):
        return result
    result.update({
        "measurement_status": "MEASURED",
        "measured_physical_qpos": physical_qpos,
        "measured_physical_opening": opening,
        # This is a within-event command/measurement residual, not a universal
        # object-size opening threshold and never identifies the obstructing body.
        "close_obstructed": bool(command < 0.2 and opening > 0.2),
    })
    return result


def gripper_transition_observables(before: dict[str, Any],
                                   current: dict[str, Any]) -> dict[str, Any]:
    """Compare one arm before/after a Grasp chunk without object-size thresholds."""
    keys = ("gripper_command", "measured_physical_opening")
    if (before.get("measurement_status") != "MEASURED"
            or current.get("measurement_status") != "MEASURED"
            or any(before.get(key) is None or current.get(key) is None for key in keys)):
        return {
            "transition_status": "UNAVAILABLE", "close_command_delta": None,
            "measured_closure_delta": None, "close_attempted": None,
            "physical_closure_observed": None,
            "close_obstructed_after_attempt": None,
        }
    command_delta = float(before["gripper_command"]) - float(current["gripper_command"])
    closure_delta = (float(before["measured_physical_opening"])
                     - float(current["measured_physical_opening"]))
    close_attempted = command_delta > 1e-3
    return {
        "transition_status": "MEASURED",
        "close_command_delta": command_delta,
        "measured_closure_delta": closure_delta,
        "close_attempted": close_attempted,
        "physical_closure_observed": bool(close_attempted and closure_delta > 1e-3),
        "close_obstructed_after_attempt": (
            bool(current.get("close_obstructed")) if close_attempted else False),
        "semantics": (
            "within-arm before/after actuator response only; current Wrist must "
            "independently verify the intended target in the gripping region"),
    }
