# Runtime contract migrated from xprimitive/domains/manipulation/termination.py at 1e44c58.
"""Symbolic completion contracts for grounded manipulation Primitives."""
from __future__ import annotations

from copy import deepcopy


TERMINATION_CONTRACTS = {
    "grasp": {"predicate": "grasp_stable", "required_arguments": ["object", "arm"]},
    "lift": {"predicate": "stable_hold_clear_of_support", "required_arguments": ["object", "arm"]},
    "move": {"predicate": "target_approached", "required_arguments": ["object", "arm", "target"]},
    "place": {"predicate": "placement_stable", "required_arguments": ["object", "target", "arm"]},
    "handover": {"predicate": "transfer_stable", "required_arguments": ["object", "source_arm", "target_arm"]},
    "press": {"predicate": "contact_maintained", "required_arguments": ["object", "target", "arm"]},
    "strike": {"predicate": "impact_goal", "required_arguments": ["object", "target", "arm"]},
    "tool_manipulate": {"predicate": "tool_effect_reached",
                        "required_arguments": ["object", "target", "arm"]},
    "align": {"predicate": "pose_aligned", "required_arguments": ["object", "target", "arm"]},
    "articulate": {"predicate": "articulation_displaced", "required_arguments": ["object", "arm"]},
    "rotate": {"predicate": "orientation_changed", "required_arguments": ["object", "arm"]},
    "tilt": {"predicate": "tilt_reached", "required_arguments": ["object", "arm"]},
    "pour": {"predicate": "pour_contact_reached", "required_arguments": ["object", "target", "arm"]},
    "scan": {"predicate": "scan_pose_maintained", "required_arguments": ["object", "target", "arm"]},
    "hang": {"predicate": "hanging_stable", "required_arguments": ["object", "target", "arm"]},
    "shake": {"predicate": "oscillation_completed", "required_arguments": ["object", "arm"]},
    "hold": {"predicate": "grasp_stable", "required_arguments": ["object", "arm"]},
    "arrange": {"predicate": "pose_aligned", "required_arguments": ["object", "target", "arm"]},
    "push": {"predicate": "contact_displacement_reached", "required_arguments": ["object", "target", "arm"]},
    "pull": {"predicate": "articulation_displaced", "required_arguments": ["object", "arm"]},
    "insert": {"predicate": "insertion_stable", "required_arguments": ["object", "target", "arm"]},
    "twist": {"predicate": "orientation_changed", "required_arguments": ["object", "arm"]},
    "synchronize": {"predicate": "coordination_completed",
                    "required_arguments": ["left_instruction", "right_instruction"]},
}


def termination_contract(primitive_type: str, arguments: dict, interaction_mode: str, *,
                         predicate_override: str | None = None,
                         predicate_parameters: dict | None = None) -> dict:
    """Bind a symbolic predicate without claiming that a runtime can evaluate it."""
    spec = TERMINATION_CONTRACTS.get(primitive_type)
    if spec is None:
        raise ValueError(f"no termination contract for Primitive {primitive_type!r}")
    if interaction_mode == "dual_independent" and primitive_type in {"grasp", "lift", "move", "place"}:
        required = {
            "grasp": ["left_object", "right_object"],
            "lift": ["left_object", "right_object"],
            "move": ["left_object", "right_object"],
            "place": ["left_object", "right_object", "left_target", "right_target"],
        }[primitive_type]
    elif interaction_mode == "bimanual_same_object" and primitive_type in {
            "grasp", "lift", "move", "place", "align", "articulate", "rotate",
            "tilt", "pour", "scan", "hang", "shake", "arrange"}:
        # Both arms share one object; there is intentionally no singular arm argument.
        required = [name for name in spec["required_arguments"] if name != "arm"]
    else:
        required = spec["required_arguments"]
    missing = [name for name in required if arguments.get(name) in (None, "", [])]
    if missing:
        raise ValueError(f"termination contract missing grounded arguments: {missing}")
    predicate = predicate_override or spec["predicate"]
    allowed_overrides = {
        "grasp": {"grasp_stable_clear_of_support", "stable_hold_clear_of_support"},
        "press": {"articulation_target_reached"},
        "pull": {"articulation_fraction_reached"},
        "place": {"placement_goal_reached"},
    }
    if (predicate_override is not None and
            predicate_override not in allowed_overrides.get(primitive_type, set())):
        raise ValueError("unsupported termination predicate override")
    parameters = deepcopy(predicate_parameters or {})
    if predicate == "articulation_target_reached":
        required_parameters = {"joint_index", "target_limit", "tolerance"}
        if set(parameters) != required_parameters:
            raise ValueError("articulation target requires joint_index, target_limit and tolerance")
        if (type(parameters["joint_index"]) is not int or parameters["joint_index"] < 0 or
                parameters["target_limit"] not in {"lower", "upper"} or
                not isinstance(parameters["tolerance"], (int, float)) or
                parameters["tolerance"] <= 0):
            raise ValueError("invalid articulation target parameters")
    elif predicate == "articulation_fraction_reached":
        required_parameters = {"joint_index", "target_limit", "fraction", "tolerance"}
        if (set(parameters) != required_parameters or
                type(parameters["joint_index"]) is not int or parameters["joint_index"] < 0 or
                parameters["target_limit"] not in {"lower", "upper"} or
                not isinstance(parameters["fraction"], (int, float)) or
                not 0.0 < parameters["fraction"] <= 1.0 or
                not isinstance(parameters["tolerance"], (int, float)) or
                parameters["tolerance"] < 0):
            raise ValueError("invalid articulation fraction parameters")
    elif predicate == "placement_goal_reached":
        required_parameters = {
            "position_abs_tolerance_xyz_m", "quaternion_component_spread_max",
            "require_both_grippers_open"}
        tolerances = parameters.get("position_abs_tolerance_xyz_m")
        if (set(parameters) != required_parameters or
                not isinstance(tolerances, list) or len(tolerances) != 3 or
                any(not isinstance(value, (int, float)) or value <= 0
                    for value in tolerances) or
                not isinstance(parameters["quaternion_component_spread_max"], (int, float)) or
                parameters["quaternion_component_spread_max"] <= 0 or
                type(parameters["require_both_grippers_open"]) is not bool):
            raise ValueError("invalid placement goal parameters")
    return {
        "contract": "xprimitive/manipulation/termination/v1",
        "primitive_type": primitive_type,
        "interaction_mode": interaction_mode,
        "predicate": predicate,
        "arguments": {name: deepcopy(arguments[name]) for name in required},
        "predicate_parameters": parameters,
    }
