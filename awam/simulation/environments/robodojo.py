"""Adapt the native RPent RoboDojo RPC client to AWAM observations/actions.

The client owns its one initial scene reset. This adapter never resets the
scene and exposes no native reward, safety alarms or object state to RPent.
The native ``dev`` RPC surface supplies evaluator-only success; ``eval-fair``
does not, so this is an integration route, not an official fair-evaluation claim.
"""
from __future__ import annotations

from collections.abc import Mapping
import io
from typing import Any

import numpy as np
from PIL import Image

from awam.execution.codec import DatasetContractError
from awam.execution.robodojo_codec import native_to_wam, wam_to_rpent_action


CAMERA_MAPPING = (
    ("cam_head", "head_camera", "_image_bytes"),
    ("cam_left_wrist", "left_camera", "_image_cam_bytes"),
    ("cam_right_wrist", "right_camera", "_image_wrist_bytes"),
)


def _positive_integer(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"RoboDojo {name} must be an integer")
    result = int(value)
    if result < (0 if allow_zero else 1):
        raise ValueError(f"RoboDojo {name} is out of range: {result}")
    return result


def native_observation_to_wam(native: Mapping[str, Any]) -> dict[str, Any]:
    """Allowlist synchronized RGB and command-valued 14-D proprioception.

    Return copies so an inference consumer cannot mutate the native frame
    subsequently used for the Planner. Task language has a separate owner.
    """
    if not isinstance(native, Mapping) or not isinstance(native.get("vision"), Mapping):
        raise DatasetContractError("RoboDojo observation requires native vision")
    cameras = {}
    for native_name, wam_name, _ in CAMERA_MAPPING:
        camera = native["vision"].get(native_name)
        if not isinstance(camera, Mapping) or "color" not in camera:
            raise DatasetContractError(f"missing synchronized RoboDojo {native_name}.color")
        rgb = np.asarray(camera["color"])
        if (rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8
                or min(rgb.shape[:2]) < 1):
            raise DatasetContractError(f"RoboDojo {native_name}.color must be uint8 HxWx3")
        cameras[wam_name] = {"rgb": rgb.copy()}
    return {"observation": cameras, "joint_action": {"vector": native_to_wam(native)}}


def planner_snapshot(native: Mapping[str, Any], *, action_step: int) -> dict[str, Any]:
    """Expose three independent images, TCP positions and labeled commands only."""
    observation = native_observation_to_wam(native)
    state = native["state"]
    arms = {}
    vector = observation["joint_action"]["vector"]
    for side, gripper_index in (("left", 6), ("right", 13)):
        pose = state.get(f"{side}_ee_pose")
        xyz = None
        if pose is not None:
            value = np.asarray(pose)
            if (value.shape != (7,) or not np.issubdtype(value.dtype, np.number)
                    or not np.isfinite(value).all()):
                raise DatasetContractError(f"RoboDojo {side}_ee_pose must be finite [7]")
            xyz = value[:3].tolist()
        arms[side] = {
            "tcp_xyz_m": xyz,
            "gripper_command": float(vector[gripper_index]),
            # Native ee_joint_state is a previous normalized command. Never
            # promote it (or an incidental native field) to a finger reading.
            "measurement_status": "UNAVAILABLE",
        }
        measured = (native.get('robot_measurements') or {}).get(side)
        if measured is not None:
            qpos = np.asarray(measured.get('finger_joint_qpos'), dtype=np.float64)
            scale = np.asarray(measured.get('gripper_scale'), dtype=np.float64)
            sign = measured.get('gripper_sign')
            if (measured.get('source') != 'isaac_articulation_joint_pos' or
                    qpos.ndim != 1 or qpos.size == 0 or not np.isfinite(qpos).all()
                    or scale.shape != (2,) or not np.isfinite(scale).all()
                    or scale[1] <= scale[0] or sign not in {-1., 1.}):
                raise DatasetContractError(f'{side}: invalid measured finger joint feedback')
            opening = (float(qpos[0]) - scale[0]) / (scale[1] - scale[0])
            if sign == -1.:
                opening = 1. - opening
            arms[side].update(measurement_status='MEASURED',
                             measured_physical_opening=float(np.clip(opening, 0., 1.)))
    result: dict[str, Any] = {
        "action_step": int(action_step), "robot_observables": {"arms": arms},
    }
    for _, wam_name, snapshot_name in CAMERA_MAPPING:
        stream = io.BytesIO()
        Image.fromarray(observation["observation"][wam_name]["rgb"]).save(stream, format="PNG")
        result[snapshot_name] = stream.getvalue()
    return result


class RoboDojoEnvironment:
    """One already initialized native episode, with a strict action-row budget."""

    def __init__(self, client: Any, max_steps: int) -> None:
        if bool(getattr(client, "eval_fair", False)):
            raise ValueError(
                "AWAM RoboDojo integration requires dev RPC mode for private native success; "
                "eval-fair does not expose this evaluator endpoint")
        self.client = client
        self.infrastructure_error = None
        self.max_steps = _positive_integer(max_steps, "max_steps")
        self._native_obs = client.get_obs()
        self._home_tcp_xyz = {
            side: np.asarray(self._native_obs.get('state', {}).get(f'{side}_ee_pose', []),
                             dtype=float)[:3].copy()
            for side in ('left', 'right')
        }
        # Fail before motion if any required observation channel is missing.
        native_observation_to_wam(self._native_obs)
        status = client.get_status()
        if not isinstance(status, Mapping):
            raise ValueError("RoboDojo native status must be a mapping")
        self.action_steps = _positive_integer(status.get("step"), "step", allow_zero=True)
        if self.action_steps != 0:
            raise ValueError("RoboDojo requires a fresh episode at native step 0; resume is unsupported")
        self.native_step_limit = _positive_integer(status.get("step_limit"), "step_limit")
        self.max_steps = min(self.max_steps, self.native_step_limit)
        self.terminated = bool(status.get("terminated", False) or status.get("success", False))
        self.truncated = bool(status.get("truncated", False))
        instruction = self._native_obs.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            instruction = client.get_task_language()
        if (not isinstance(instruction, str) or not instruction.strip()
                or "<" in instruction or ">" in instruction):
            raise ValueError("RoboDojo requires complete native task language")
        self.task_instruction = instruction.strip()

    def get_obs(self) -> dict[str, Any]:
        return native_observation_to_wam(self._native_obs)

    def snapshot(self) -> dict[str, Any]:
        return planner_snapshot(self._native_obs, action_step=self.action_steps)

    def gripper_diagnostics(self) -> dict[str, Any]:
        """Evaluator-only sensor coordinates and normalization provenance."""
        from copy import deepcopy
        return deepcopy(self._native_obs.get('robot_measurements') or {})

    def tcp_observation(self) -> dict[str, Any]:
        """Capture observed Cartesian motion without encoding camera images."""
        from awam.execution.tcp_trace import tcp_sample
        return tcp_sample(self.action_steps, self._native_obs['state'])

    def reset_trajectory(self, current, home, *, arm, steps, lift_arms=None):
        """Plan a high-clearance return using only robot kinematics/observables."""
        from awam.execution.posture import clearance_reset_trajectory
        if self.client.get_capabilities().get('reset_clearance_ik') != 'vertical_fixed_orientation/v1':
            raise ValueError('native fixed-orientation clearance IK is unavailable')
        xyz = {side: np.asarray(self._native_obs.get('state', {}).get(f'{side}_ee_pose', []),
                                dtype=float)[:3] for side in ('left', 'right')}
        def solve(side, target):
            result = self.client.solve_ik_position(side, target)
            if result.get('status') != 'Success':
                raise ValueError(f'{side}: clearance IK unavailable at {np.round(target, 4).tolist()}')
            return result['joint_value']
        return clearance_reset_trajectory(current, home, xyz, self._home_tcp_xyz,
                                          solve, arm=arm, steps=steps, lift_arms=lift_arms, lift_m=0.05)

    def proprio(self) -> np.ndarray:
        return native_to_wam(self._native_obs)

    def observe(self, steps: int = 28, *, policy_targets: np.ndarray | None = None) -> dict:
        steps = _positive_integer(steps, 'observe steps')
        start = self.action_steps
        remaining = self.max_steps - self.action_steps
        if remaining <= 0 or self.stopped():
            return {'observed_steps': 0, 'observation_frames': [], 'samples': []}
        count = min(steps, remaining)
        kwargs = ({'policy_targets': wam_to_rpent_action(policy_targets).tolist()}
                  if policy_targets is not None else {})
        try:
            payload = self.client.observe(count, min(7, count), **kwargs)
        except Exception as exc:
            self.infrastructure_error = f'{type(exc).__name__}: {exc}'
            raise
        advanced = _positive_integer(payload['observed_steps'], 'observed_steps', allow_zero=True)
        native_step = int(payload['status']['step'])
        if native_step != self.action_steps + advanced or advanced > count:
            raise RuntimeError('Passive observation simulator count drift')
        self.action_steps = native_step
        self._native_obs = payload['observation']
        self.terminated = self.terminated or bool(payload.get("terminated", False))
        self.truncated = self.truncated or native_step >= self.max_steps or bool(payload.get("truncated", False))
        samples = []
        frames = []
        for sample in payload['samples']:
            frame = int(sample['step'])
            if frame < start or frame > native_step:
                raise RuntimeError('Observation frame outside advanced interval')
            if frames and frame <= frames[-1]:
                raise RuntimeError('Observation frames must strictly increase')
            stream = io.BytesIO()
            Image.fromarray(np.asarray(sample['head'], dtype=np.uint8)).save(stream, format='PNG')
            samples.append({'step':frame, 'png':stream.getvalue()})
            frames.append(frame)
        if advanced > 0 and (not frames or frames[0] != start or frames[-1] != native_step):
            raise RuntimeError('Passive observation lacks start/end Head samples')
        self.last_observe_diagnostics = payload.get('_private_diagnostics', {})
        return {'observed_steps': advanced, 'executed_rows': 0,
                'observation_frames': frames, 'samples': samples,
                'policy_action': ('episode-start targets with open grippers; no Primitive/WAM execution'
                                  if policy_targets is not None else
                                  'fixed current targets; no Primitive/WAM execution')}

    def take_action(self, row: Any, action_type: str = "qpos") -> None:
        """Dispatch exactly one absolute joint command through the native codec."""
        if action_type != "qpos":
            raise ValueError("RoboDojo PrimitiveWAM requires absolute qpos actions")
        if self.stopped():
            raise RuntimeError("RoboDojo episode already reached its native or action-budget boundary")
        command = wam_to_rpent_action(row)
        if command.shape != (14,):
            raise DatasetContractError("RoboDojo take_action requires exactly one 14-D row")
        try:
            result = self.client.step(command)
        except Exception as exc:
            self.infrastructure_error = f'{type(exc).__name__}: {exc}'
            raise
        # Count motion before validating returned telemetry: an observation/RPC
        # contract failure must not erase an action already acknowledged.
        self.action_steps += 1
        self._accept_step_result(result)

    def accept_external_execution(self, executed_rows: int) -> None:
        """Synchronize a private native executor without resetting world/history."""
        count = _positive_integer(executed_rows, 'executed_rows', allow_zero=True)
        status = self.client.get_status()
        expected = self.action_steps + count
        native = int(status['step'])
        self.action_steps = max(expected, native)
        if native != expected:
            raise RuntimeError(f'External execution count drift: expected {expected}, native {native}')
        observation = self.client.get_obs()
        self._accept_step_result((observation, 0., bool(status.get('terminated', False)),
                                  bool(status.get('truncated', False)), {'status': status}))

    def replay_actions(self, rows):
        """Transport historical commands together, keeping native steps unchanged."""
        commands=wam_to_rpent_action(rows)
        if commands.ndim!=2 or not len(commands) or self.stopped() or len(commands)>self.max_steps-self.action_steps:
            raise ValueError('Invalid or over-budget replay command batch')
        receipt=self.client.replay_controls(commands.tolist(),self.action_steps)
        executed=receipt['executed_rows']
        if type(executed) is not int or not 0<executed<=len(commands):
            raise RuntimeError('Invalid native replay acknowledgment')
        self.action_steps+=executed
        self._accept_step_result(receipt['final_result'])
        if executed!=len(commands):
            raise RuntimeError('Native termination truncated recorded command prefix')

    def _accept_step_result(self, result):
        if not isinstance(result, (list, tuple)) or len(result) not in (4, 5):
            raise RuntimeError("RoboDojo step must return native 4-tuple or Gym 5-tuple")
        if len(result) == 4:
            observation, _reward, done, info = result
            terminated, truncated = bool(done), False
        else:
            observation, _reward, terminated, truncated, info = result
        self.terminated = self.terminated or bool(terminated)
        self.truncated = self.truncated or bool(truncated)
        status = info.get("status") if isinstance(info, Mapping) else None
        if not isinstance(status, Mapping):
            status = self.client.get_status()
        if not isinstance(status, Mapping):
            raise RuntimeError("RoboDojo step lacks native status")
        native_step = _positive_integer(status.get("step"), "step", allow_zero=True)
        if native_step != self.action_steps:
            dispatched_step = self.action_steps
            # Keep the larger known count for failure audits. A mismatch still
            # aborts execution; it must not hide extra native motion.
            self.action_steps = max(self.action_steps, native_step)
            raise RuntimeError(
                f"RoboDojo action count drift: dispatched {dispatched_step}, native {native_step}")
        if "step_limit" in status:
            limit = _positive_integer(status["step_limit"], "step_limit")
            if limit != self.native_step_limit:
                raise RuntimeError("RoboDojo native episode step limit changed during execution")
        self.terminated = self.terminated or bool(status.get("terminated", False))
        self.truncated = self.truncated or bool(status.get("truncated", False))
        native_observation_to_wam(observation)
        self._native_obs = observation

    def take_joint_action(self, row: Any) -> None:
        self.take_action(row, action_type="qpos")

    def solved(self) -> bool:
        """Evaluator-only native success; no score or predicate enters snapshots."""
        success = bool(self.client.is_success())
        self.terminated = self.terminated or success
        return success

    def stopped(self) -> bool:
        return bool(self.infrastructure_error) or self.terminated or self.truncated or self.action_steps >= self.max_steps

    def close(self) -> None:
        self.client.close()
