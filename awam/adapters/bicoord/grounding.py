"""Private Primitive grounding from one official BiCoord scene, not old demos.

Role names below are task interfaces backed by native load_actors/check_success.
They never select actions or become Planner observations.
"""
from __future__ import annotations

from time import perf_counter
from typing import Any

from awam.contracts.termination import termination_contract


class BiCoordLiveGrounding:
    provider = "bicoord_current_scene_roles/v1"

    def __init__(self, task: str, env: Any):
        start = perf_counter()
        self.task, self.env = task, env
        self.actors: dict[str, Any] = {}
        self.roles: dict[str, str] = {}
        self.regions: dict[str, Any] = {}

        def actor(attribute, *expressions):
            value = getattr(env, attribute, None)
            if value is None:
                raise ValueError(f"current scene lacks actor {task}/{attribute}")
            identifier = f"scene:{task}:{attribute}"
            self.actors[identifier] = value
            for expression in expressions:
                if expression in self.roles:
                    raise ValueError(f"ambiguous current-scene role {expression}")
                self.roles[expression] = identifier

        if task == "balance_roller":
            actor("roller", "the roller")
            actor("block", "the block")
        elif task == "build_bridge":
            actor("block0", "the red bridge block", "the red block")
            actor("block1", "the left blue block")
            actor("block2", "the right blue block")
            self.regions = {
                "the left support position": lambda: env.target_pose_1[:3],
                "the right support position": lambda: env.target_pose_2[:3],
                "the two blue support blocks": self._bridge_support,
            }
        elif task == "extract_bottom_block_to_top":
            actor("block0", "the black platform")
            actor("block1", "the bottom block")
            actor("block2", "the middle block")
            actor("block3", "the upper block", "the top block")
        elif task == "place_plate_and_cup":
            # These are native task roles, not an ordering recomputed after motion.
            actor("plate", "the plate", "the lower-left plate")
            actor("plate_2", "the other plate", "the upper-left plate")
            actor("cup", "the cup", "the lower-right cup")
            actor("cup_2", "the other cup", "the upper-right cup")
            actor("target", "the first gray area")
            actor("target_2", "the second gray area")
        else:
            raise ValueError(f"current-scene Primitive roles not implemented: {task}")
        self.initialization_ms = (perf_counter() - start) * 1000

    def _bridge_support(self):
        left, right = self.env.block1.get_pose().p, self.env.block2.get_pose().p
        return [(float(left[0]) + float(right[0])) / 2,
                (float(left[1]) + float(right[1])) / 2,
                max(float(left[2]), float(right[2])) + float(self.env.size)]

    def _reference(self, expression, object_id):
        if self.task == "build_bridge" and expression == "the two blue support blocks":
            return (f"scene:{self.task}:region:{expression}",
                    {"left_support": self.env.block1, "right_support": self.env.block2},
                    self._bridge_support)
        if self.task == "place_plate_and_cup" and expression == "the gray area":
            # Native success checks pair plate/cup with target, and *_2 with target_2.
            attribute = object_id.rsplit(":", 1)[-1]
            if attribute not in {"plate", "cup", "plate_2", "cup_2"}:
                raise ValueError("gray area requires a concrete current plate/cup identity")
            expression = "the second gray area" if attribute.endswith("_2") else "the first gray area"
        if expression in self.roles:
            key = self.roles[expression]
            return key, self.actors[key], None
        if expression in self.regions:
            return f"scene:{self.task}:region:{expression}", None, self.regions[expression]
        raise ValueError(f"unknown current-scene reference: {expression!r}")

    def bind(self, resolved):
        start = perf_counter()
        specs, attribution = {}, {}
        for side in ("left", "right"):
            lane = getattr(resolved, side)
            if lane is None:
                continue
            if lane.primitive not in {"Grasp", "Hold", "Place", "Carry"}:
                raise ValueError(f"unsupported live Primitive contract: {lane.primitive}")
            object_id = self.roles.get(lane.object)
            if object_id is None or object_id not in self.actors:
                raise ValueError(f"unknown current-scene object: {lane.object!r}")
            args = {"object": object_id, "arm": side}
            target, target_xyz = None, None
            if lane.reference is not None:
                args["target"], target, target_xyz = self._reference(lane.reference, object_id)
            primitive = {"Grasp": "grasp", "Hold": "hold", "Place": "place", "Carry": "move"}[lane.primitive]
            contract = termination_contract(primitive, args, "single_arm")
            specs[side] = {
                "termination": contract, "arguments": args,
                "live_objects": {object_id: self.actors[object_id]},
                "live_target": target, "live_target_xyz": target_xyz,
                "support_policy": ("all_target_contacts" if isinstance(target, dict) else
                    "target_or_table_contact" if target is None or
                    (self.task == "place_plate_and_cup" and lane.reference in
                     {"the gray area", "the first gray area", "the second gray area"})
                    else "target_contact"),
            }
            attribution[side] = {"object_id": object_id, "expression": lane.object,
                                 "reference_id": args.get("target"), "primitive": lane.primitive}
        if not specs:
            raise ValueError("live grounding requires an active lane")
        return {"interaction_mode": "bimanual_mixed", "lane_specs": specs,
                "grounding": {"provider": self.provider, "task": self.task,
                              "lanes": attribution, "historical_binding_used": False,
                              "initialization_ms": self.initialization_ms,
                              "binding_ms": (perf_counter() - start) * 1000}}
