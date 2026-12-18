"""Bind released BiCoord record identities and destinations to a native reset."""
from __future__ import annotations

from typing import Any

from awam.adapters.actor_bindings import bind_actor_attributes
from awam.memory.bindings import load_task_binding_row


REGISTERED_BICOORD_TASKS = (
    "balance_roller", "build_bridge", "build_tower_with_blocks", "clean_table",
    "collect_pens", "cook", "divide_block_tower", "exchange_mics", "exchange_pots",
    "extract_bottom_block_to_top", "fetch_block_with_roller",
    "handover_block_with_bowls", "jigsaw", "match_blocks_with_signs",
    "place_plate_and_cup", "put_objects_cabinet", "stack_bowls", "sweep_block",
)


def bind_bicoord_task_actors(task: str, env) -> dict[str, Any]:
    """Resolve released actor IDs against one official BiCoord reset."""
    attributes = load_task_binding_row(task).get("actor_attributes", {})
    result = bind_actor_attributes(env, attributes)

    def vertical_pair(actors):
        ordered = sorted(actors, key=lambda actor: float(actor.get_pose().p[1]),
                         reverse=True)
        return ordered[0], ordered[-1]

    def bind_cycles(left, right):
        result.update({f"visual-cycle:left:{index}": actor
                       for index, actor in enumerate(left)})
        result.update({f"visual-cycle:right:{index}": actor
                       for index, actor in enumerate(right)})

    if task == "balance_roller":
        bind_cycles([env.roller], [env.roller])
        result["semantic-reference:block"] = env.block
    elif task == "build_bridge":
        bind_cycles([env.block1, env.block0], [env.block2, env.block0])
    elif task == "build_tower_with_blocks":
        bind_cycles([env.blocks[2], env.blocks[1]], [env.blocks[0]])
    elif task == "clean_table":
        left = vertical_pair(env.objects[:2])
        right = vertical_pair(env.objects[2:])
        bind_cycles(left, right)
        result["semantic-reference:dustbin"] = env.bin
    elif task == "collect_pens":
        bind_cycles([env.pen1, env.pen2], [env.pen3, env.pen4])
    elif task == "cook":
        upper, lower = vertical_pair((env.bread, env.bread_2))
        bind_cycles([upper, lower], [env.skillet])
        result.update({
                       "075_bread@actor0": env.bread,
                       "075_bread@actor1": env.bread_2,
                       "106_skillet@actor2": env.skillet,
                       "semantic-reference:skillet": env.skillet,
                       "semantic-reference:plate": env.plate})
    elif task == "divide_block_tower":
        bind_cycles([env.blocks_1[1], env.blocks_1[0]],
                    [env.blocks_2[1], env.blocks_2[0]])
    elif task == "exchange_mics":
        bind_cycles([env.microphone, env.microphone_2],
                    [env.microphone_2, env.microphone])
    elif task == "exchange_pots":
        bind_cycles([env.pot, env.pot_2, env.pot],
                    [env.pot_2, env.pot, env.pot_2])
    elif task == "extract_bottom_block_to_top":
        bind_cycles([env.block1], [env.block2])
        # This released program uses semantic identities both as destination
        # references and as currently manipulated lane objects.  Bind the
        # identities to the native reset actors before Primitive fact capture;
        # the target resolver alone is too late for object/ownership evidence.
        result.update({
            "semantic-reference:bottom_block": env.block1,
            "semantic-reference:right_block": env.block2,
            "semantic-reference:black_platform": env.block0,
            "semantic-reference:upper_block": env.block3,
        })
    elif task == "fetch_block_with_roller":
        bind_cycles([env.block], [env.roller])
    elif task == "handover_block_with_bowls":
        bind_cycles([env.cup], [env.cup_2])
    elif task == "jigsaw":
        bind_cycles([env.select_blocks[1], env.select_blocks[0]],
                    [env.select_blocks[3], env.select_blocks[2]])
    elif task == "match_blocks_with_signs":
        bind_cycles(list(env.blocks), list(env.blocks))
        # Compact v8 handover rows may describe the receiver-side view with a
        # category-only anchor.  It denotes the same currently transferred
        # block; the binding builder canonicalizes it to the visual-cycle ID.
    elif task == "place_plate_and_cup":
        upper_plate, lower_plate = vertical_pair((env.plate, env.plate_2))
        upper_cup, lower_cup = vertical_pair((env.cup, env.cup_2))
        bind_cycles([lower_plate, upper_plate], [lower_cup, upper_cup])
    elif task == "put_objects_cabinet":
        bind_cycles([env.object, env.object_2], [env.cabinet])
    elif task == "stack_bowls":
        left = vertical_pair((env.bowl1, env.bowl4))
        right = vertical_pair((env.bowl2, env.bowl3))
        bind_cycles(left, (right[1], right[0]))
    elif task == "sweep_block":
        bind_cycles([env.shovel], [env.brush])
        result.update({
                       "semantic-reference:brush": env.brush,
                       "semantic-reference:shovel": env.shovel,
                       "semantic-reference:red_block": env.dust,
                       "semantic-reference:garbage_bin": env.dustbin})
    if not hasattr(env, "_awam_initial_reference_positions"):
        initial = {}
        if task == "exchange_pots":
            initial = {
                "semantic-reference:initial_position_left_pot":
                    [float(value) for value in env.pot.get_pose().p[:3]],
                "semantic-reference:initial_position_right_pot":
                    [float(value) for value in env.pot_2.get_pose().p[:3]],
            }
        elif task == "exchange_mics":
            # These are native controller goals from exchange_mics.play_once:
            # the left microphone approaches handover_middle_pose while the
            # right microphone is displaced 0.2 m toward the table centre.
            right_start = env.microphone_2.get_pose().p
            initial = {
                "semantic-reference:area_above_center": [
                    float(value) for value in env.handover_middle_pose[:3]],
                "semantic-reference:area_between_two_signs": [
                    float(right_start[0]) - 0.2,
                    float(right_start[1]),
                    float(right_start[2]),
                ],
            }
        env._awam_initial_reference_positions = initial
    return result


def resolve_bicoord_reference(task: str, env, object_id: str | None,
                              anchor: dict[str, Any], actors: dict[str, Any]):
    """Resolve a released semantic destination from current native geometry."""
    identifier = anchor.get("instance_id", "")
    if identifier in actors:
        actor = actors[identifier]
        return actor, [float(value) for value in actor.get_pose().p[:3]]
    initial = getattr(env, "_awam_initial_reference_positions", {})
    if identifier in initial:
        return None, list(initial[identifier])
    actor = None
    position = None
    # BiCoord's table is a scene body rather than a task actor.  Released Lift
    # supports therefore bind to the reset-observable table plane, including
    # the benchmark's table-height randomization, instead of an invented actor.
    if anchor.get("category") == "table":
        return None, [0.0, 0.0, 0.74 + float(getattr(env, "table_z_bias", 0.0))]
    if task == "build_bridge":
        if identifier.endswith("left_support_position"):
            position = env.target_pose_1[:3]
        elif identifier.endswith("right_support_position"):
            position = env.target_pose_2[:3]
        elif identifier.endswith("two_blue_support_blocks"):
            left = env.block1.get_pose().p
            right = env.block2.get_pose().p
            position = (left + right) / 2
            position = [position[0], position[1], max(left[2], right[2]) + env.size]
    elif task == "build_tower_with_blocks":
        if identifier.endswith("large_block"):
            actor = env.blocks[2]
        elif identifier.endswith("middle_block"):
            actor = env.blocks[1]
        elif (identifier.endswith("target_region") or
              identifier.endswith("middle_table_area")):
            index = next((i for i, block in enumerate(env.blocks)
                          if actors.get(object_id) is block), 0)
            pose = env.target_poses[index]
            position = pose.p if hasattr(pose, "p") else pose
    elif task == "clean_table" and identifier.endswith("dustbin"):
        actor = env.bin
    elif task == "collect_pens" and identifier.endswith("pen_holder"):
        actor = env.cup
    elif task == "cook":
        if identifier.endswith("skillet"):
            actor = env.skillet
        elif identifier.endswith("red_square_table"):
            actor = env.fire
        elif identifier.endswith("plate"):
            actor = env.plate
    elif task == "divide_block_tower":
        mapping = {
            "semantic-reference:left_outlined_square": env.target_1,
            "semantic-reference:right_outlined_square": env.target_2,
            "semantic-reference:first_block": env.blocks_1[1],
            "semantic-reference:second_block": env.blocks_2[1],
        }
        actor = mapping.get(identifier)
    elif task == "exchange_mics":
        actor = {"semantic-reference:left_gray_square": env.target,
                 "semantic-reference:right_gray_square": env.target_2}.get(identifier)
    elif task == "exchange_pots" and identifier.endswith("lower_right_table_area"):
        base = env.pot.get_pose().p
        position = [base[0] + 0.4, base[1], base[2]]
    elif task == "extract_bottom_block_to_top":
        actor = {"semantic-reference:bottom_block": env.block1,
                 "semantic-reference:right_block": env.block2,
                 "semantic-reference:black_platform": env.block0,
                 "semantic-reference:upper_block": env.block3}.get(identifier)
    elif task == "fetch_block_with_roller" and identifier.endswith("top_black_support"):
        actor = env.up
    elif task == "handover_block_with_bowls" and identifier.endswith("upper_right_gray_square"):
        actor = env.target_2
    elif task == "jigsaw" and identifier.startswith("semantic-reference:"):
        remaining = list(env.select)
        left_order = (0, 1, 2, 3, 4, 5, 8, 7, 6)
        right_order = (6, 7, 8, 5, 4, 3, 2, 1, 0)
        destinations = {}
        for left_object, right_object in (("visual-cycle:left:0", "visual-cycle:right:0"),
                                          ("visual-cycle:left:1", "visual-cycle:right:1")):
            left_target = next(value for value in left_order if value in remaining)
            remaining.remove(left_target)
            right_target = next(value for value in right_order if value in remaining)
            remaining.remove(right_target)
            destinations[left_object] = env.whites[left_target]
            destinations[right_object] = env.whites[right_target]
        actor = destinations.get(object_id)
    elif task == "match_blocks_with_signs" and identifier.startswith("semantic-reference:"):
        index = next((i for i, block in enumerate(env.blocks)
                      if actors.get(object_id) is block), None)
        actor = env.targets[index] if index is not None else None
    elif task == "place_plate_and_cup" and (
            identifier.endswith("gray_area") or
            identifier.endswith("lower_left_plate") or
            identifier.endswith("upper_left_plate")):
        actor = (env.target if object_id in {"visual-cycle:left:0", "visual-cycle:right:0"}
                 else env.target_2)
    elif task == "put_objects_cabinet" and identifier.endswith("lower_drawer"):
        actor = env.cabinet
    elif task == "stack_bowls":
        if identifier.endswith("middle_table_area"):
            position = env.bowl_target_pose
        else:
            destination_by_object = {
                "002_bowl@actor1": env.bowl3,
                "002_bowl@actor3": env.bowl2,
                "002_bowl@actor0": env.bowl4,
            }
            actor = destination_by_object.get(object_id)
            if object_id == "visual-cycle:right:0":
                position = env.bowl_target_pose
            elif object_id == "visual-cycle:left:0":
                actor = actors.get("visual-cycle:right:0")
            elif object_id == "visual-cycle:right:1":
                actor = actors.get("visual-cycle:left:0")
            elif object_id == "visual-cycle:left:1":
                actor = actors.get("visual-cycle:right:1")
    elif task == "sweep_block" and identifier.endswith("garbage_bin"):
        actor = env.dustbin
    if actor is not None:
        return actor, [float(value) for value in actor.get_pose().p[:3]]
    if position is not None:
        values = position.p if hasattr(position, "p") else position
        return None, [float(value) for value in values[:3]]
    return None, None
