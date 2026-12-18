"""Real Piper sessions reuse the native RPent loop and PrimitiveWAM policy.

The robot driver is injected, never synthesized from demonstration state.
No robot connection or motion occurs when importing this module.
"""

from pathlib import Path
from typing import Protocol
import io
import types

import av
import cv2
import numpy as np
from PIL import Image

from awam.execution.observation import (
    validate_native_observation,
    primitive_image_tensor,
)
from awam.memory.layered import LayeredPlannerMemory
from awam.adapters.real import load_real_conditions


class PiperDriver(Protocol):
    """Canonical vectors are [L6,Lg,R6,Rg], in native recorded units.

    A real driver owns limits, timing, calibration, emergency stop and measured
    observations. It must not treat action commands as measured feedback.
    """

    def get_obs(self) -> dict: ...
    def execute_joint_targets(
        self, targets: np.ndarray, *, frequency_hz: int
    ) -> dict: ...
    def task_success(self) -> bool: ...
    def stopped(self) -> bool: ...


def real_image_tensor(observation, *, device, dtype):
    """Match the release's FFmpeg bicubic size + JPEG95 RGB camera codec."""
    processed = dict(observation, observation={})
    for camera, size in zip(
        ("head_camera", "left_camera", "right_camera"),
        ((320, 256), (160, 128), (160, 128)),
    ):
        rgb = np.asarray(observation["observation"][camera]["rgb"])
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        bgr = frame.reformat(
            width=size[0], height=size[1], format="bgr24", interpolation="BICUBIC"
        ).to_ndarray()
        ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError("real camera encoding failed")
        decoded = cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        processed["observation"][camera] = {"rgb": decoded}
    return primitive_image_tensor(processed, device=device, dtype=dtype)


def load_real_policy(
    config, *, memory_root=Path("deploy/AWAM/AWAM/memory"), recorded_images=False
):
    """Use strict training weights and the independently specified real norm."""
    import torch
    from awam.contracts.common import file_sha256
    from awam.execution.executor import load_native_policy

    memory = LayeredPlannerMemory(memory_root, benchmark="real_robot")
    memory.verify_integrity()
    if file_sha256(config.dataset_stats) != memory.manifest.get("normalization_sha256"):
        raise ValueError(
            "real policy normalization differs from released real train statistics"
        )
    policy = load_native_policy(config)
    saved = torch.load(
        config.checkpoint, map_location="cpu", weights_only=True, mmap=True
    )
    for name in ("mot", "proprio_encoder"):
        getattr(policy.model, name).load_state_dict(saved[name], strict=True)
    image_builder = primitive_image_tensor if recorded_images else real_image_tensor
    policy._build_robotwin_image_tensor = types.MethodType(
        lambda obj, obs: image_builder(
            obs, device=obj.model.device, dtype=obj.model.torch_dtype
        ),
        policy,
    )
    policy.deployment_identity.update(
        benchmark="real_robot",
        frequency_hz=30,
        camera_codec="ffmpeg-bicubic-head320x256-wrists160x128-jpeg95-rgb/v1",
    )
    policy.deployment_identity["recorded_images_decoded_once"] = recorded_images
    return policy


class RealPrimitiveSession:
    def __init__(self, driver: PiperDriver, policy, *, max_action_steps: int):
        if max_action_steps < 28:
            raise ValueError("real budget must permit a complete prefix")
        self.driver, self.policy = driver, policy
        self.max_action_steps, self.action_steps = max_action_steps, 0
        self.execution_fault = False
        from awam.execution.posture import PrimitiveRecoveryAnchor

        self.anchor = PrimitiveRecoveryAnchor()
        self.episode_start = np.asarray(
            driver.get_obs()["joint_action"]["vector"], dtype=np.float32
        ).copy()

    def stopped(self):
        return (
            self.execution_fault
            or self.driver.stopped()
            or self.max_action_steps - self.action_steps < 28
        )

    def execute(self, planned, *, reset_arm=None):
        planned.step.validate()
        if self.stopped():
            return dict(
                executed_rows=0,
                failure_reason="real environment stopped or prefix budget exhausted",
            )
        observation = self.driver.get_obs()
        validate_native_observation(observation)
        self.anchor.begin(
            (planned.condition, reset_arm), observation["joint_action"]["vector"]
        )
        actions = np.asarray(
            self.policy._infer_action_chunk(observation, planned.condition), np.float32
        )
        if actions.shape != (32, 14) or not np.isfinite(actions).all():
            raise ValueError("real policy must produce finite 32x14 native targets")
        chunk = actions[:28].copy()
        if reset_arm is not None:
            from awam.execution.posture import reset_target

            current = observation["joint_action"]["vector"]
            target = reset_target(current, self.episode_start, arm=reset_arm)
            home = np.linspace(current, target, 29, dtype=np.float32)[1:]
            cols = slice(0, 7) if reset_arm == "left" else slice(7, 14)
            chunk[:, cols] = home[:, cols]
        result = dict(self.driver.execute_joint_targets(chunk, frequency_hz=30))
        rows = result.get("executed_rows")
        if type(rows) is not int or not 0 <= rows <= 28:
            raise ValueError("real driver must report actual executed_rows in [0,28]")
        self.action_steps += rows
        failure = result.get("failure_reason") or result.get("error")
        self.execution_fault = rows != 28 or bool(failure)
        return dict(
            executed_rows=rows,
            dispatch_completed=rows == 28 and not failure,
            failure_reason=failure,
            primitive_completion="unverified",
        )

    def _posture(self, target, *, reset=False, hold=False):
        if self.stopped():
            return {
                "executed_rows": 0,
                "error": "real episode stopped; no action executed",
            }
        current = np.asarray(
            self.driver.get_obs()["joint_action"]["vector"], dtype=np.float32
        )
        from awam.execution.posture import posture_reached

        tolerances = getattr(self.driver, "reset_config", {})

        def close(q):
            return posture_reached(
                q,
                target,
                joint_tolerance=tolerances.get("joint_tolerance", 0.03),
                gripper_tolerance=tolerances.get("gripper_tolerance", 0.02),
            )

        if not hold and close(current):
            if reset:
                self.anchor.clear()
            return {"success": True, "executed_rows": 0, "already_at_target": True}
        rows = np.linspace(current, target, 29, dtype=np.float32)[1:]
        result = dict(self.driver.execute_joint_targets(rows, frequency_hz=30))
        if result.get("failure_reason"):
            result.setdefault("error", result["failure_reason"])
        count = result.get("executed_rows")
        if type(count) is not int or not 0 <= count <= 28:
            raise ValueError("invalid real posture execution receipt")
        self.action_steps += count
        if not result.get("error") and not close(
            self.driver.get_obs()["joint_action"]["vector"]
        ):
            result["error"] = "posture_target_not_reached"
        result["success"] = count == 28 and not result.get("error")
        self.execution_fault = count != 28 or bool(result.get("error"))
        if reset and count:
            self.anchor.clear()
        return result

    def reset(self, arm="both"):
        from awam.execution.posture import reset_target

        return self._posture(
            reset_target(
                self.driver.get_obs()["joint_action"]["vector"],
                self.episode_start,
                arm=arm,
            ),
            reset=True,
        )

    def recover(self):
        try:
            target = self.anchor.target()
        except ValueError as exc:
            return {"executed_rows": 0, "error": str(exc)}
        return self._posture(target)

    def observe(self):
        if self.stopped():
            return {"observed_steps": 0, "samples": [], "error": "real episode stopped"}
        callback = getattr(self.driver, "observe", None)
        if callback is not None:
            result = dict(callback())
            if result.get("failure_reason"):
                result.setdefault("error", result["failure_reason"])
            count = result.get("observed_steps")
            if type(count) is not int or not 0 <= count <= 28:
                raise ValueError("invalid real observation execution receipt")
            self.action_steps += count
            self.execution_fault = count != 28 or bool(result.get("error"))
            return result
        current = np.asarray(
            self.driver.get_obs()["joint_action"]["vector"], dtype=np.float32
        )
        receipt = self._posture(current, hold=True)
        return {
            "observed_steps": receipt.get("executed_rows", 0),
            "samples": [
                {"step": self.action_steps, "png": self.capture()["_image_bytes"]}
            ],
            **({"error": receipt["error"]} if receipt.get("error") else {}),
        }

    def capture(self):
        observation = self.driver.get_obs()
        validate_native_observation(observation)
        result = {}
        for camera, key in zip(
            ("head_camera", "left_camera", "right_camera"),
            ("_image_bytes", "_image_cam_bytes", "_image_wrist_bytes"),
        ):
            stream = io.BytesIO()
            Image.fromarray(observation["observation"][camera]["rgb"]).save(
                stream, format="PNG"
            )
            result[key] = stream.getvalue()
        # The driver may supply calibrated public feedback. Native raw channels
        # are deliberately not relabeled as normalized measured aperture.
        result["robot_observables"] = observation.get("robot_observables", {"arms": {}})
        return result


def run_real_episode(
    *,
    model,
    session: RealPrimitiveSession,
    task: str,
    instruction: str,
    output_dir: Path,
    memory_root=Path("deploy/AWAM/AWAM/memory")
):
    from awam.evaluation.episode import evaluate_episode
    from awam.planner.toolkit import HarnessVLAToolkit

    memory = LayeredPlannerMemory(memory_root, benchmark="real_robot")
    memory.verify_integrity()

    def toolkit_factory(**kwargs):
        toolkit = HarnessVLAToolkit(**kwargs)
        # Share deployment declarations; a missing posture adapter returns an explicit error.
        from awam.planner.toolkit import align_rpent_tools

        align_rpent_tools(toolkit)
        return toolkit

    return evaluate_episode(
        model=model,
        steps=load_real_conditions(memory_root, task),
        execute_primitive=session.execute,
        task_success=session.driver.task_success,
        evaluation_stopped=session.stopped,
        output_dir=output_dir,
        task_instruction=instruction,
        capture_state=session.capture,
        task=task,
        benchmark="real_robot",
        layered_memory=memory,
        memory_enabled=True,
        toolkit_factory=toolkit_factory,
        recover_arms=session.recover,
        reset_arms=session.reset,
        observe_scene=session.observe,
    )
