"""Observable primitive-boundary state, not a claim of complete PhysX recovery."""
from __future__ import annotations

import random
from typing import Any

import numpy as np

from awam.simulation.physics import build_entity_registry, capture_contacts


ENV_FIELDS = ("take_action_cnt", "step_lim", "eval_success", "stage_eval_score",
              "left_gripper_val", "right_gripper_val")


class CountingScene:
    """Transparent scene proxy: no stepping, settling or altered render calls."""
    def __init__(self, native):
        self.native = native
        self.steps = 0
        self.seconds = 0.0

    def __getattr__(self, name):
        return getattr(self.native, name)

    def step(self):
        result = self.native.step()
        self.steps += 1
        self.seconds += float(self.native.get_timestep())
        return result


def observable_state(env: Any) -> dict:
    scene = env.scene
    registry = build_entity_registry(scene)
    actors = {}
    for index, actor in enumerate(scene.get_all_actors()):
        if actor is None:
            continue
        pose = actor.get_pose()
        dynamic = next((c for c in actor.get_components()
                        if callable(getattr(c, "get_linear_velocity", None))), None)
        actors[f"{actor.name}@{index}"] = {
            "pose": np.r_[pose.p, pose.q].tolist(),
            "velocity": (np.r_[dynamic.get_linear_velocity(), dynamic.get_angular_velocity()].tolist()
                         if dynamic is not None else [0.0] * 6)}
    articulations = []
    for articulation in scene.get_all_articulations():
        pose = articulation.get_root_pose()
        articulations.append({
            "name": articulation.name,
            "qpos": articulation.get_qpos().tolist(), "qvel": articulation.get_qvel().tolist(),
            "qf": articulation.get_qf().tolist(),
            "root_pose": np.r_[pose.p, pose.q].tolist(),
            "root_velocity": np.r_[articulation.get_root_linear_velocity(),
                                   articulation.get_root_angular_velocity()].tolist(),
            "joints": [{"name": j.name, "target": np.asarray(j.get_drive_target()).tolist(),
                        "velocity_target": np.asarray(j.get_drive_velocity_target()).tolist()}
                       for j in articulation.get_joints() if j.get_dof()]})
    return {"actors": actors, "articulations": articulations,
            "contacts": capture_contacts(scene, registry),
            "env": {k: getattr(env, k) for k in ENV_FIELDS if hasattr(env, k)},
            "robot": {k: getattr(env.robot, k) for k in ENV_FIELDS if hasattr(env.robot, k)},
            "clock": {"physics_steps": getattr(scene, "steps", None),
                      "simulated_seconds": getattr(scene, "seconds", None)},
            "timestep": float(scene.get_timestep())}


def capture_candidate(env: Any) -> tuple[dict, dict[str, np.ndarray]]:
    """Read exported state only; unknown controller/contact caches stay unknown."""
    import torch
    snapshot = observable_state(env)
    rng = np.random.get_state()
    snapshot["rng"] = {"numpy": [rng[0], rng[1].tolist(), *rng[2:]],
                       "python": random.getstate()}
    arrays = {"physx": np.frombuffer(env.scene.physx_system.pack(), dtype=np.uint8).copy(),
              "torch_cpu_rng": torch.get_rng_state().numpy().copy()}
    if torch.cuda.is_initialized():
        for i, state in enumerate(torch.cuda.get_rng_state_all()):
            arrays[f"torch_cuda_rng_{i}"] = state.cpu().numpy().copy()
    return snapshot, arrays


def restore_rng(snapshot: dict, arrays: dict[str, np.ndarray]) -> None:
    """Restore only exported RNGs, without teleporting bodies or advancing time."""
    import torch
    rng = snapshot["rng"]
    value = rng["numpy"]
    np.random.set_state((value[0], np.array(value[1], dtype=np.uint32), *value[2:]))
    def tuples(value):
        return tuple(tuples(v) for v in value) if isinstance(value, list) else value
    random.setstate(tuples(rng["python"]))
    torch.set_rng_state(torch.from_numpy(arrays["torch_cpu_rng"].copy()))
    for key, value in arrays.items():
        if key.startswith("torch_cuda_rng_"):
            torch.cuda.set_rng_state(torch.from_numpy(value.copy()), int(key.rsplit("_", 1)[1]))
