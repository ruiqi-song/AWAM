"""RoboTwin actor roles and native evaluator initialization."""
from __future__ import annotations

import numpy as np

from awam.adapters.actor_bindings import bind_actor_attributes
from awam.memory.bindings import load_task_binding_row


# Released actor attributes take precedence over this native bootstrap catalog.
ROBOTWIN_ACTOR_ATTRIBUTES = {
    "beat_block_hammer": {"hammer_0": "hammer", "block_0": "block"},
    "handover_block": {"block_0": "box", "block_target_0": "target_box"},
    "lift_pot": {"pot_0": "pot"},
    "pick_dual_bottles": {"left_bottle_0": "bottle1", "right_bottle_0": "bottle2"},
    "stack_blocks_three": {"red_block_0": "block1", "green_block_0": "block2", "blue_block_0": "block3"},
    "stack_blocks_two": {"bottom_block_0": "block1", "top_block_0": "block2"},
    "stack_bowls_two": {"bottom_bowl_0": "bowl1", "top_bowl_0": "bowl2"},
    "stamp_seal": {"seal_0": "seal", "seal_target_0": "target"},
    "open_laptop": {"laptop_lid_0": "laptop"},
    "open_microwave": {"microwave_door_0": "microwave"},
    "turn_switch": {"switch_0": "switch"},
    "press_stapler": {"stapler_0": "stapler"},
    "shake_bottle": {"bottle_0": "bottle"},
    "place_dual_shoes": {
        "left_shoe_0": "left_shoe", "right_shoe_0": "right_shoe",
        "shoe_box_0": "shoe_box",
    },
    "place_cans_plasticbox": {
        "can_0": "object1", "can_1": "object2", "plastic_box_0": "plasticbox",
    },
    "scan_object": {"scanner_0": "scanner", "scan_object_0": "object"},
    "dump_bin_bigbin": {"tabletop_bin_0": "deskbin", "large_bin_0": "dustbin"},
    "place_container_plate": {"container_0": "container", "plate_0": "plate"},
}


def prepare_native_task_evaluator(task: str, env) -> None:
    """Initialize non-action fields normally assigned by expert play_once()."""
    if task in {"place_object_scale", "put_object_cabinet"} and not hasattr(env, "arm_tag"):
        from envs.utils import ArmTag
        env.arm_tag = ArmTag("right" if float(env.object.get_pose().p[0]) > 0 else "left")
        if task == "put_object_cabinet":
            env.origin_z = float(env.object.get_pose().p[2])


def bind_task_actors(task: str, env):
    actor_attributes = load_task_binding_row(task).get("actor_attributes", {})
    if not actor_attributes:
        actor_attributes = ROBOTWIN_ACTOR_ATTRIBUTES.get(task, {})
    if not actor_attributes:
        raise ValueError(f"runtime binding has no actor attributes: {task}")
    return bind_actor_attributes(env, actor_attributes)


def _arm_for(actor, task: str | None = None) -> str:
    if task in {"open_laptop", "turn_switch"}:
        rotation = actor.get_pose().to_transformation_matrix()[:3, :3]
    if task == "open_laptop":
        return "left" if float(rotation[0, 0]) > 0 else "right"
    if task == "open_microwave":
        return "left"
    if task == "turn_switch":
        return "right" if float(rotation[0, 0]) < 0 else "left"
    return "left" if float(actor.get_pose().p[0]) < 0 else "right"


def project_point(position, intrinsic, extrinsic):
    camera = np.asarray(extrinsic) @ np.r_[position, 1.0]
    if not np.isfinite(camera).all() or camera[2] <= 0:
        raise ValueError("GROUNDING_POINT_BEHIND_CAMERA")
    pixel = np.asarray(intrinsic) @ camera
    return (pixel[:2] / pixel[2]).tolist()

def spatial_names(positions, noun, *, minimum_pixels=12, image_center_x=None):
    if len(positions) == 1:
        return {key: f"the {noun}" for key in positions}
    if len(positions) == 3:
        ordered = sorted(positions, key=lambda key: positions[key][1])
        a, b, c = ordered
        upper_gap = positions[b][1] - positions[a][1]
        lower_gap = positions[c][1] - positions[b][1]
        if upper_gap >= 2 * minimum_pixels and lower_gap < minimum_pixels:
            left, right = sorted((b, c), key=lambda key: positions[key][0])
            if (positions[right][0] - positions[left][0] >= minimum_pixels and
                    positions[left][0] <= positions[a][0] <= positions[right][0]):
                return {a: f"the upper {noun}", left: f"the lower-left {noun}",
                        right: f"the lower-right {noun}"}
        if lower_gap >= 2 * minimum_pixels and upper_gap < minimum_pixels:
            left, right = sorted((a, b), key=lambda key: positions[key][0])
            if (positions[right][0] - positions[left][0] >= minimum_pixels and
                    positions[left][0] <= positions[c][0] <= positions[right][0]):
                return {c: f"the lower {noun}", left: f"the upper-left {noun}",
                        right: f"the upper-right {noun}"}
    if len(positions) >= 2 and image_center_x is not None:
        sides = {side: [key for key, point in positions.items()
                        if (point[0] < image_center_x) == (side == "left")]
                 for side in ("left", "right")}
        vertically_separated = all(
            len(keys) != 2 or
            abs(positions[keys[0]][1] - positions[keys[1]][1]) >= minimum_pixels
            for keys in sides.values())
        horizontally_separated = (
            not sides["left"] or not sides["right"] or
            min(positions[key][0] for key in sides["right"]) -
            max(positions[key][0] for key in sides["left"]) >= minimum_pixels)
        if (all(len(keys) <= 2 for keys in sides.values())
                and vertically_separated and horizontally_separated):
            result = {}
            for side, keys in sides.items():
                keys.sort(key=lambda key: positions[key][1])
                if len(keys) == 1:
                    result[keys[0]] = f"the {side} {noun}"
                elif len(keys) == 2:
                    if positions[keys[1]][1] - positions[keys[0]][1] < minimum_pixels:
                        raise ValueError("IMAGE_SPATIAL_GROUNDING_NOT_UNIQUE")
                    result.update({keys[0]: f"the upper-{side} {noun}",
                                   keys[1]: f"the lower-{side} {noun}"})
            return result
    best = None
    for axis in (0, 1):
        ordered = sorted(positions, key=lambda key: positions[key][axis])
        gaps = [positions[b][axis] - positions[a][axis]
                for a, b in zip(ordered, ordered[1:])]
        score = min(gaps, default=0)
        if best is None or score > best[0]:
            best = score, axis, ordered
    score, axis, ordered = best
    if score < minimum_pixels or len(ordered) > 4:
        center = np.mean(list(positions.values()), axis=0)
        labels = {key: ("upper" if point[1] < center[1] else "lower") + "-" +
                  ("left" if point[0] < center[0] else "right")
                  for key, point in positions.items()}
        margin = min(abs(float(point[a] - center[a]))
                     for point in positions.values() for a in (0, 1))
        if len(set(labels.values())) == len(labels) and margin >= minimum_pixels / 2:
            return {key: f"the {label} {noun}" for key, label in labels.items()}
        raise ValueError("IMAGE_SPATIAL_GROUNDING_NOT_UNIQUE")
    labels = {0: {2: ["left", "right"], 3: ["leftmost", "middle", "rightmost"],
                  4: ["leftmost", "left-center", "right-center", "rightmost"]},
              1: {2: ["upper", "lower"], 3: ["uppermost", "middle", "lowermost"],
                  4: ["uppermost", "upper-middle", "lower-middle", "lowermost"]}}
    return {key: f"the {label} {noun}"
            for key, label in zip(ordered, labels[axis][len(ordered)])}
