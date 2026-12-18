"""Restore a fixed-layout native episode anchor after stochastic re-settling.

Snapshots contain measured physical state, never rewards, labels or old RGB.
Only used within the same simulator process and unchanged object/robot topology.
"""

from contextlib import contextmanager
import numpy as np
import torch


def clone(value):
    return (
        value.detach().clone() if hasattr(value, "detach") else np.asarray(value).copy()
    )


class NativeResetAnchor:
    def __init__(self, objects, robots, *, stationary=False):
        self.objects = {}
        self.stationary = stationary
        for label, obj in objects.items():
            position, orientation = obj.get_local_pose()
            state = dict(position=clone(position), orientation=clone(orientation))
            if callable(getattr(obj, "get_linear_velocity", None)) and callable(
                getattr(obj, "get_angular_velocity", None)
            ):
                state.update(
                    linear_velocity=clone(obj.get_linear_velocity()),
                    angular_velocity=clone(obj.get_angular_velocity()),
                )
            elif hasattr(obj, "_rigid_prim_view"):
                raise ValueError("Dynamic reset body lacks velocity API: " + label)
            if callable(getattr(obj, "get_joint_positions", None)):
                state["joint_positions"] = clone(obj.get_joint_positions())
                state["joint_velocities"] = clone(obj.get_joint_velocities())
            view = getattr(
                getattr(obj, "_rigid_prim_view", None), "_physics_view", None
            )
            if view is not None:
                state["physics_transforms"] = clone(view.get_transforms()).float()
                state["physics_velocities"] = clone(view.get_velocities()).float()
            if stationary:
                for key in (
                    "linear_velocity",
                    "angular_velocity",
                    "joint_velocities",
                    "physics_velocities",
                ):
                    if key in state:
                        state[key] *= 0
            self.objects[label] = state
        self.robots = []
        for robot in robots:
            data = robot.data
            self.robots.append(
                dict(
                    position=clone(data.joint_pos),
                    velocity=clone(data.joint_vel),
                    position_target=clone(data.joint_pos_target),
                    velocity_target=clone(data.joint_vel_target),
                )
            )
            if stationary:
                self.robots[-1]["velocity"] *= 0
                self.robots[-1]["velocity_target"] *= 0

    def restore(self, objects, robots):
        if set(objects) != set(self.objects) or len(robots) != len(self.robots):
            raise ValueError("Native reset anchor topology changed")
        for robot, state in zip(robots, self.robots):
            robot.reset()
            robot.write_joint_state_to_sim(
                state["position"].clone(), state["velocity"].clone()
            )
            robot.set_joint_position_target(state["position_target"].clone())
            robot.set_joint_velocity_target(state["velocity_target"].clone())
            # IsaacLab target setters update buffers; commit drives and cleared
            # external wrenches before forward()/the first restored command.
            if callable(getattr(robot, "write_data_to_sim", None)):
                robot.write_data_to_sim()
        for label, obj in objects.items():
            state = self.objects[label]
            if "physics_transforms" in state:
                view = obj._rigid_prim_view._physics_view
                values = state["physics_transforms"].clone()
                indices = torch.arange(
                    len(values), device=values.device, dtype=torch.int32
                )
                view.set_transforms(values, indices)
                view.set_velocities(state["physics_velocities"].clone(), indices)
                continue
            obj.set_local_pose(
                translation=clone(state["position"]),
                orientation=clone(state["orientation"]),
            )
            if "linear_velocity" in state:
                obj.set_linear_velocity(clone(state["linear_velocity"]))
                obj.set_angular_velocity(clone(state["angular_velocity"]))
            if "joint_positions" in state:
                obj.set_joint_positions(clone(state["joint_positions"]))
                obj.set_joint_velocities(clone(state["joint_velocities"]))


@contextmanager
def resident_reset_configuration(env, anchor, objects, robots):
    """Run native task reset hooks without rebuilding/re-settling the same scene."""
    patched = []

    def replace(owner, name, value):
        present = name in vars(owner)
        patched.append((owner, name, present, vars(owner).get(name)))
        setattr(owner, name, value)

    def restore_scene():
        anchor.restore(objects, robots)
        env.sim.sim.forward()
        env.sim.scene.update(0.0)

    try:
        replace(env.sim, "reset", lambda *a, **k: None)
        replace(env.scene_manager, "reload_scene", lambda *a, **k: None)
        replace(env, "sim_step", lambda *a, **k: None)
        replace(env, "setup_scene", restore_scene)
        yield
    finally:
        for owner, name, present, value in reversed(patched):
            if present:
                setattr(owner, name, value)
            else:
                delattr(owner, name)
