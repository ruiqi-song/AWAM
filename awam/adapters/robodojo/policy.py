"""AWAM policy boundary for the unmodified RoboDojo evaluation loop.

No simulator, reward, seed selection or evaluator lives here. A condition
variable bridges the persistent RPent worker to official update_obs/get_action.
"""

from __future__ import annotations

import io
from dataclasses import asdict
from typing import Any
import json
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from awam.execution.robodojo_codec import wam_to_native_action
from awam.execution.executor import PrimitiveWAMExecutor
from awam.contracts.common import file_sha256
from awam.simulation.environments.robodojo import (
    native_observation_to_wam,
    planner_snapshot,
)


class RoboDojoPrimitiveSession:
    """One prefix per decision and persistent recovery anchors, without replay."""

    def __init__(
        self,
        environment: Any,
        policy: Any,
        output: Path,
        *,
        execution_steps: int | None = None,
        private_observer=None,
        execution_delegate=None,
        record_transitions=False,
    ):
        self.environment = environment
        self.policy = policy
        self.output = output
        output.mkdir(parents=True, exist_ok=True)
        self.episode_start = environment.get_obs()["joint_action"]["vector"].copy()
        self.primitive_start: np.ndarray | None = None
        self.active_condition: str | None = None
        self.active_reset_arm: str | None = None
        self.calls = 0
        self.private_observer = private_observer
        self.execution_delegate = execution_delegate
        self.record_transitions = record_transitions
        self.condition_segment = -1
        self.last_recorded_action_step = None
        self.execution_steps = execution_steps or 28
        if self.execution_steps not in {25, 28}:
            raise ValueError("execution_steps must be 25 or 28")

    def stopped(self) -> bool:
        return (
            self.environment.stopped()
            or self.environment.solved()
            or self.environment.max_steps - self.environment.action_steps
            < self.execution_steps
        )

    def _dispatch(
        self, rows: np.ndarray, *, capture_motion: bool = False
    ) -> dict[str, Any]:
        executed = 0
        capture_tcp = (
            getattr(self.environment, "tcp_observation", None)
            if capture_motion
            else None
        )
        trajectory = [capture_tcp()] if capture_tcp else []
        for row in rows:
            if self.environment.stopped() or self.environment.solved():
                break
            before_action = getattr(self.private_observer, "before_action", None)
            if before_action:
                before_action(row)
            self.environment.take_action(row, action_type="qpos")
            if self.private_observer:
                self.private_observer.after_action()
            executed += 1
            if capture_tcp:
                trajectory.append(capture_tcp())
        return {
            "executed_rows": executed,
            "dispatch_completed": executed == self.execution_steps,
            **({"tcp_trajectory": trajectory} if trajectory else {}),
            "primitive_completion": "unverified",
            "failure_reason": (
                None if executed == self.execution_steps else "native_episode_ended"
            ),
        }

    def observe(self) -> dict[str, Any]:
        if hasattr(self.environment, "set_audit_context"):
            self.environment.set_audit_context({"kind": "observe"})
        if self.private_observer:
            self.private_observer.interrupt("observe")
        from awam.execution.posture import reset_target

        current = self.environment.get_obs()["joint_action"]["vector"]
        home = reset_target(current, self.episode_start)
        result = self.environment.observe(
            steps=self.execution_steps, policy_targets=home
        )
        directory = self.output / "observations"
        directory.mkdir(exist_ok=True)
        with (directory / "private_diagnostics.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "action_step": self.environment.action_steps,
                        "gripper_diagnostics": self.environment.gripper_diagnostics(),
                        **getattr(self.environment, "last_observe_diagnostics", {}),
                    }
                )
                + "\n"
            )
        return result

    def execute(
        self,
        planned: Any,
        *,
        reset_arm: str | None = None,
        reset_lift: bool = False,
        _reviewed_observation=None,
    ) -> dict[str, Any]:
        if reset_arm is not None and reset_arm not in {"left", "right"}:
            raise ValueError("mixed reset requires one peer arm")
        if self.stopped():
            return {"executed_rows": 0, "failure_reason": "episode_budget_exhausted"}
        observation = (
            self.environment.get_obs()
            if _reviewed_observation is None
            else _reviewed_observation
        )
        action_step_before = self.environment.action_steps
        previous_anchor = (
            self.active_condition,
            self.active_reset_arm,
            self.primitive_start,
        )
        if self.private_observer:
            self.private_observer.begin(planned)
        composition_changed = (
            planned.condition != self.active_condition
            or reset_arm != self.active_reset_arm
        )
        if composition_changed:
            self.active_condition = planned.condition
            self.active_reset_arm = reset_arm
            self.primitive_start = observation["joint_action"]["vector"].copy()
        executor = PrimitiveWAMExecutor(
            self.policy, condition_resolver=lambda _: planned.condition
        )
        try:
            request, chunk = executor.infer(observation, planned.step)
        except Exception:
            self.active_condition, self.active_reset_arm, self.primitive_start = (
                previous_anchor
            )
            raise
        wam_chunk = chunk.copy()
        if reset_arm is not None:
            chunk = chunk.copy()
            selected = slice(0, 7) if reset_arm == "left" else slice(7, 14)
            current = observation["joint_action"]["vector"]
            home = self.episode_start.copy()
            home[6 if reset_arm == "left" else 13] = 1.0
            planner = (
                getattr(self.environment, "reset_trajectory", None)
                if reset_lift
                else None
            )
            if reset_lift and planner is None:
                self.active_condition, self.active_reset_arm, self.primitive_start = (
                    previous_anchor
                )
                return {
                    "executed_rows": 0,
                    "error": "Reset lift is unavailable",
                    "dispatch_completed": False,
                }
            if planner is not None:
                try:
                    reset_rows = planner(
                        current,
                        home,
                        arm=reset_arm,
                        steps=self.execution_steps,
                        lift_arms=(reset_arm,),
                    )
                except (ValueError, RuntimeError) as exc:
                    (
                        self.active_condition,
                        self.active_reset_arm,
                        self.primitive_start,
                    ) = previous_anchor
                    return {
                        "executed_rows": 0,
                        "error": f"Reset clearance unavailable: {exc}",
                        "dispatch_completed": False,
                    }
                chunk[: self.execution_steps, selected] = reset_rows[:, selected]
            else:
                chunk[: self.execution_steps, selected] = np.linspace(
                    current[selected], home[selected], self.execution_steps + 1
                )[1:]
        path = self.output / f"chunk_{self.calls:05d}.npz"
        np.savez_compressed(
            path,
            action=chunk,
            wam_action=wam_chunk,
            state=request.proprioception,
            instruction=request.condition,
        )
        audit_context = getattr(self.environment, "set_audit_context", None)
        if audit_context:
            from awam.planner.primitives import source_primitive_action
            from awam.contracts.common import project_path

            audit_context(
                {
                    "kind": "wam",
                    "directory": project_path(self.output.parent),
                    "chunk": path.name,
                    "instruction": request.condition,
                    "composition": source_primitive_action(
                        planned.step.left, planned.step.right
                    ),
                    "condition_id": planned.released_step_id,
                    "expected_rows": self.execution_steps,
                    "reset_arm": reset_arm,
                    "diagnostic": getattr(self.policy, "last_diagnostic", None),
                }
            )
        result = (
            self.execution_delegate(self, planned, observation, chunk, path)
            if self.execution_delegate is not None
            else self._dispatch(chunk[: self.execution_steps], capture_motion=True)
        )
        if result.get("executed_rows", 0) > 0:
            if composition_changed:
                self.condition_segment += 1
        else:
            self.active_condition, self.active_reset_arm, self.primitive_start = (
                previous_anchor
            )
        if reset_arm is not None:
            result["reset_arm"] = reset_arm
            result["reset_execution"] = "controller_home_trajectory; not WAM"
        if self.private_observer:
            self.private_observer.finish_call()
        if self.record_transitions:
            # Captured after real execution in the same scene; never reset/replay.
            # Dispatch receipts do not establish Primitive success.
            next_observation = self.environment.get_obs()
            arrays = dict(
                action=chunk,
                executed_action=chunk[: result["executed_rows"]],
                proprio=np.asarray(observation["joint_action"]["vector"]),
                next_proprio=np.asarray(next_observation["joint_action"]["vector"]),
            )
            for camera in ("head_camera", "left_camera", "right_camera"):
                arrays[camera] = np.asarray(observation["observation"][camera]["rgb"])
                arrays["next_" + camera] = np.asarray(
                    next_observation["observation"][camera]["rgb"]
                )
            transition = self.output / f"transition_{self.calls:05d}.npz"
            np.savez_compressed(transition, **arrays)
            composition = asdict(planned.step)
            primitive_types = sorted(
                {
                    lane["primitive"]
                    for lane in (
                        composition.get("left"),
                        composition.get("right"),
                        composition.get("dual_arm"),
                    )
                    if lane is not None
                }
            )
            metadata = dict(
                schema="robodojo-online-transition/v1",
                decision=self.calls,
                condition_segment=self.condition_segment,
                instruction=request.condition,
                composition=composition,
                primitive_types=primitive_types,
                grasp_priority="Grasp" in primitive_types,
                transition=transition.name,
                transition_sha256=file_sha256(transition),
                previous_decision=self.calls - 1 if self.calls else None,
                action_step_before=action_step_before,
                intervening_environment_steps=(
                    action_step_before - self.last_recorded_action_step
                    if self.last_recorded_action_step is not None
                    else None
                ),
                action_step=self.environment.action_steps,
                executed_rows=result["executed_rows"],
                primitive_completion="unverified",
                reward=None,
                boundary_semantics="Condition-change segment; repeated chunks are not separate Primitives",
                native_task_success=self.environment.solved(),
                native_episode_stopped=self.environment.stopped(),
            )
            with (self.output / "transitions.jsonl").open("a") as stream:
                stream.write(json.dumps(metadata) + "\n")
            self.last_recorded_action_step = self.environment.action_steps
        self.calls += 1
        with (self.output / "execution.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        **result,
                        "instruction": request.condition,
                        "reset_arm": reset_arm,
                        "gripper_diagnostics": self.environment.gripper_diagnostics(),
                        "action_step": self.environment.action_steps,
                        "chunk": path.name,
                        "physical_head_diagnostic": getattr(
                            self.policy, "last_diagnostic", None
                        ),
                        "renderer_contract": request.renderer_contract,
                    }
                )
                + "\n"
            )
        return result

    def execute_reviewed(self, candidate, planned, **controller_lanes):
        """Consume the exact reviewed candidate through the ordinary dispatcher."""
        from awam.execution.physical_review import (
            ReviewedCandidatePolicy,
            observation_identity,
        )

        observation = candidate.get("observation")
        if (
            observation is None
            or candidate.get("observation_action_step") != self.environment.action_steps
            or observation_identity(observation) != candidate["observation_identity"]
        ):
            raise ValueError("Reviewed observation is stale, missing or mutated")

        previous = self.policy
        self.policy = ReviewedCandidatePolicy(candidate)
        try:
            return self.execute(
                planned, _reviewed_observation=observation, **controller_lanes
            )
        finally:
            self.policy = previous

    def _return_posture(
        self,
        target: np.ndarray | None,
        *,
        reset: bool,
        arm: str = "both",
        lift_arms: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        if self.private_observer:
            self.private_observer.interrupt("reset" if reset else "recover")
        if target is None:
            return {
                "executed_rows": 0,
                "failure_reason": "primitive_anchor_unavailable",
            }
        if self.stopped():
            return {"executed_rows": 0, "failure_reason": "episode_budget_exhausted"}
        current = self.environment.get_obs()["joint_action"]["vector"].copy()
        target = target.copy()
        if reset:
            if arm not in {"left", "right", "both"}:
                raise ValueError("reset arm must be left, right or both")
            selected = (
                slice(0, 7)
                if arm == "left"
                else slice(7, 14) if arm == "right" else slice(0, 14)
            )
            destination = current.copy()
            destination[selected] = target[selected]
            for index, side in ((6, "left"), (13, "right")):
                if arm in (side, "both"):
                    destination[index] = 1.0
            target = destination
        from awam.execution.posture import posture_reached

        # Native X5 steady tracking residuals are about 0.01 rad. This is
        # posture agreement only, never object control or measured finger contact.
        def reached(value):
            return posture_reached(value, target, joint_tolerance=0.02)

        if reached(current):
            return {
                "success": True,
                "executed_rows": 0,
                "dispatch_completed": True,
                "already_at_target": True,
                "scene_reset": False,
            }
        planner = (
            getattr(self.environment, "reset_trajectory", None)
            if reset and lift_arms
            else None
        )
        if lift_arms and planner is None:
            return {
                "executed_rows": 0,
                "error": "Reset lift is unavailable",
                "success": False,
            }
        try:
            rows = (
                planner(
                    current,
                    target,
                    arm=arm,
                    steps=self.execution_steps,
                    lift_arms=lift_arms,
                )
                if planner
                else np.linspace(
                    current, target, self.execution_steps + 1, dtype=np.float32
                )[1:]
            )
        except (ValueError, RuntimeError) as exc:
            return {
                "executed_rows": 0,
                "error": f"Reset clearance unavailable: {exc}",
                "dispatch_completed": False,
                "success": False,
            }
        if hasattr(self.environment, "set_audit_context"):
            self.environment.set_audit_context(
                {"kind": "reset" if reset else "recover"}
            )
        result = self._dispatch(rows, capture_motion=bool(planner))
        if planner:
            result["posture_path"] = "lift_5cm_open_home"
        actual = self.environment.get_obs()["joint_action"]["vector"]
        confirmed = reached(actual)
        result["posture_joint_max_error_rad"] = float(
            np.max(
                np.abs(
                    np.asarray(actual)[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]]
                    - np.asarray(target)[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]]
                )
            )
        )
        result["posture_joint_tolerance_rad"] = 0.02
        result["success"] = bool(result["dispatch_completed"] and confirmed)
        if result["dispatch_completed"] and not confirmed:
            result["failure_reason"] = "posture_target_not_reached"
        with (self.output / "execution.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        **result,
                        "operation": "reset" if reset else "recover",
                        "gripper_diagnostics": self.environment.gripper_diagnostics(),
                        "action_step": self.environment.action_steps,
                    }
                )
                + "\n"
            )
        return result

    def recover(self) -> dict[str, Any]:
        return self._return_posture(self.primitive_start, reset=False)

    def reset(
        self, arm: str = "both", lift_arms: tuple[str, ...] = ()
    ) -> dict[str, Any]:
        result = self._return_posture(
            self.episode_start, reset=True, arm=arm, lift_arms=lift_arms
        )
        if result.get("success") or result.get("executed_rows", 0) > 0:
            self.active_condition = None
            self.active_reset_arm = None
            self.primitive_start = None
        return result


class OfficialPolicyEnvironment:
    """Observation/action handshake; only the official caller can end an episode."""

    def __init__(self, instruction, timeout=900):
        self.task_instruction = instruction
        self.timeout = timeout
        self.max_steps = float("inf")
        self.action_steps = 0
        self.infrastructure_error = None
        self._condition = threading.Condition()
        self._native_obs = None
        self._pending = None
        self._delivered = False
        self._closed = False
        self.error = None
        self._audit_serial = 0
        self._audit_context = {"kind": "initial", "serial": 0}

    def set_audit_context(self, context):
        provider = getattr(self, "audit_binding_provider", None)
        if context.get("kind") == "wam" and provider:
            try:
                context = {**context, **provider(context)}
            except Exception as error:
                context = {
                    **context,
                    "native_binding_error": type(error).__name__ + ": " + str(error),
                }
        with self._condition:
            self._audit_serial += 1
            self._audit_context = {**context, "serial": self._audit_serial}

    def audit_context(self):
        """Outbound model provenance only; simulator truth never crosses this RPC."""
        with self._condition:
            return dict(self._audit_context)

    def update_obs(self, obs):
        native_observation_to_wam(obs)
        with self._condition:
            if self._closed:
                raise RuntimeError("observation after official episode termination")
            self._native_obs = obs
            if self._delivered:
                self.action_steps += 1
                self._pending = None
                self._delivered = False
            self._condition.notify_all()

    def get_obs(self):
        return native_observation_to_wam(self._native_obs)

    def snapshot(self):
        return planner_snapshot(self._native_obs, action_step=self.action_steps)

    def gripper_diagnostics(self):
        return (
            {}
        )  # Public native observations do not contain measured finger telemetry.

    def solved(self):
        return False  # Reward/success is exclusively owned by the official evaluator.

    def stopped(self):
        return self._closed

    def take_action(self, row, action_type="qpos"):
        if action_type != "qpos":
            raise ValueError("AWAM requires absolute joint targets")
        command = wam_to_native_action(row)
        with self._condition:
            if self.error is not None:
                raise RuntimeError("AWAM policy worker failed") from self.error
            if self._closed or self._pending is not None:
                raise RuntimeError("invalid official policy action handshake")
            self._pending = command
            self._condition.notify_all()
            if not self._condition.wait_for(
                lambda: self._pending is None or self._closed or self.error is not None,
                timeout=self.timeout,
            ):
                error = TimeoutError("official evaluator did not acknowledge action")
                self.fail(error)
                raise error
            if self.error is not None:
                raise RuntimeError("AWAM policy worker failed") from self.error
            if self._pending is not None:
                raise RuntimeError(
                    "official evaluation aborted before action acknowledgment"
                )

    def get_action(self):
        with self._condition:
            if not self._condition.wait_for(
                lambda: self._pending is not None
                or self.error is not None
                or self._closed,
                timeout=self.timeout,
            ):
                error = TimeoutError("AWAM policy did not return an action")
                self.fail(error)
                raise error
            if self.error is not None:
                raise RuntimeError("AWAM policy worker failed") from self.error
            if self._closed or self._delivered:
                raise RuntimeError(
                    "official episode ended or previous action is unacknowledged"
                )
            self._delivered = True
            return [self._pending]

    def finish(self, obs=None):
        # Final observation acknowledges the last actually executed command.
        with self._condition:
            if obs is not None:
                self.update_obs(obs)
            self._closed = True
            self._condition.notify_all()

    def fail(self, error):
        with self._condition:
            if self.error is None:
                self.error = error
            self._condition.notify_all()

    def observe(self, steps=28, *, policy_targets=None):
        if policy_targets is None:
            raise ValueError("Observe requires explicit home/hold targets")
        samples = []
        start = self.action_steps

        def capture():
            stream = io.BytesIO()
            Image.fromarray(
                np.asarray(self._native_obs["vision"]["cam_head"]["color"])
            ).save(stream, format="PNG")
            samples.append({"step": self.action_steps, "png": stream.getvalue()})

        capture()
        for index in range(steps):
            if self.stopped():
                break
            self.take_action(policy_targets)
            if (index + 1) % 7 == 0:
                capture()
        if samples[-1]["step"] != self.action_steps:
            capture()
        return {
            "observed_steps": self.action_steps - start,
            "executed_rows": 0,
            "observation_frames": [s["step"] for s in samples],
            "samples": samples,
        }


class RoboDojoAWAMPolicy:
    """XPolicyLab model interface, with one persistent RPent worker per episode."""

    def __init__(self, config):
        from awam.execution.executor import PrimitiveWAMDeployment, load_native_policy

        self.config = dict(config)
        for name in ("physical_review_enabled", "record_physical_head"):
            if type(config.get(name, False)) is not bool:
                raise ValueError(name + " must be an explicit boolean")
        if config.get("physical_review_enabled", False) and not config.get(
            "stage2_checkpoint"
        ):
            raise ValueError(
                "Physical review requires a complete paired Stage2 checkpoint"
            )
        if config.get("online_memory_root") and not config.get("stage2_checkpoint"):
            raise ValueError("Online experience requires a paired Stage2 model")
        if config.get("online_memory_root") and (
            type(config.get("memory_learning_turns", 16)) is not int
            or config.get("memory_learning_turns", 16) < 4
        ):
            raise ValueError(
                "Online Memory requires at least four bounded learning turns"
            )
        if (
            config.get("eval_batch", False)
            or config.get("action_type", "joint") != "joint"
        ):
            raise ValueError("AWAM supports single-environment joint policy evaluation")
        from datetime import datetime
        from uuid import uuid4

        invocation = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
        self.output = Path(config["output_dir"]).resolve() / invocation
        self.output.mkdir(parents=True, exist_ok=False)
        self.stage2_checkpoint = (
            Path(config["stage2_checkpoint"])
            if config.get("stage2_checkpoint")
            else None
        )
        self.deployment = PrimitiveWAMDeployment(
            checkpoint=Path(config["wam_checkpoint"]),
            dataset_stats=Path(config["normalization"]),
            model_base=Path(config["wan_model_base"]),
            device=config.get("wam_device", "cuda:0"),
            seed=int(config.get("policy_seed", 42)),
            inference_steps=int(config.get("inference_steps", 10)),
            deployment_config=Path(config["deployment_config"]),
            execute_prefix_steps=28,
            action_checkpoint=(
                self.stage2_checkpoint / "action.pt" if self.stage2_checkpoint else None
            ),
        )
        self.identity = self.deployment.identity()
        self.policy = load_native_policy(self.deployment)
        self.head = None
        if self.stage2_checkpoint:
            from awam.execution.physical_review import load_stage2_physical_head

            self.head, self.head_mask, self.stage2_manifest = load_stage2_physical_head(
                self.stage2_checkpoint,
                base_wam_sha256=self.identity["checkpoint_sha256"],
                device=config.get("wam_device", "cuda:0"),
            )
        elif config.get("record_physical_head", False):
            if self.identity["inference_mode"] != "one_pass_future_cache":
                raise ValueError(
                    "PHead diagnostics require the official one-pass deployment"
                )
            from awam.execution.physical_review import load_physical_head

            self.head, self.head_mask = load_physical_head(
                Path(config["wam_checkpoint"]),
                expected_sha256=self.identity["checkpoint_sha256"],
                device=config.get("wam_device", "cuda:0"),
            )
        self.worker = None
        self.environment = None
        self.episode_index = 0
        self.binding = None

    def bind_task(self, payload):
        if self.worker is not None and self.worker.is_alive():
            raise RuntimeError("cannot bind a new task while policy worker is active")
        self.binding = dict(payload)

    def reset(self):
        if self.environment is not None:
            self.environment.finish()
        if self.worker is not None:
            self.worker.join(timeout=self._finish_timeout())
            if self.worker.is_alive():
                raise RuntimeError(
                    "previous policy episode did not stop; restart policy server"
                )
        self.environment = None
        self.worker = None

    def update_obs(self, obs):
        if self.environment is None:
            instruction = obs.get("instruction")
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError(
                    "official native observation must provide its task instruction"
                )
            self.environment = OfficialPolicyEnvironment(
                instruction, self.config.get("request_timeout_s", 900)
            )
        self.environment.update_obs(obs)

    def get_action(self):
        if self.environment is None:
            raise RuntimeError("update_obs must precede get_action")
        if self.worker is None:
            self.worker = threading.Thread(target=self._run_episode, daemon=True)
            self.worker.start()
        return self.environment.get_action()

    def audit_context(self):
        return self.environment.audit_context() if self.environment else {}

    def finish(self, payload):
        if self.environment is not None:
            self.environment.finish(payload.get("final_obs"))
        if self.worker is not None:
            self.worker.join(timeout=self._finish_timeout())

    def _finish_timeout(self):
        return (
            self.config.get("request_timeout_s", 900)
            if self.config.get("online_memory_root")
            else 30
        )

    def _run_episode(self):
        try:
            self._evaluate_episode()
        except BaseException as error:
            self.environment.fail(error)
            (self.output / "worker_error.txt").write_text(
                f"{type(error).__name__}: {error}\n"
            )

    def _evaluate_episode(self):
        from dataclasses import asdict
        from awam.contracts.common import canonical_hash
        from awam.evaluation.episode import evaluate_episode
        from awam.memory.layered import LayeredPlannerMemory
        from awam.adapters.robodojo.catalog import load_memory_conditions
        from awam.planner.models.api import ApiPlannerConfig, NativeAuditedApiModel

        env = self.environment
        directory = self.output / f"episode_{self.episode_index:05d}"
        self.episode_index += 1
        directory.mkdir(parents=True, exist_ok=False)
        try:
            task = (self.binding or {}).get("task", self.config["task_name"])
            config = ApiPlannerConfig.from_yaml(self.config["planner_config"])
            config.install_credentials()
            model = NativeAuditedApiModel.from_config(config, benchmark="robodojo")
            memory = LayeredPlannerMemory(
                Path(self.config["planner_memory"]), benchmark="robodojo"
            )
            memory.verify_integrity()
            online_memory = None
            if self.config.get("online_memory_root"):
                from awam.memory.physical_feedback import TaskSpecificMemory

                online_memory = TaskSpecificMemory(
                    memory.root, Path(self.config["online_memory_root"])
                )
                memory = LayeredPlannerMemory(online_memory.root, benchmark="robodojo")
            policy = self.policy
            review_enabled = self.config.get("physical_review_enabled", False)
            if self.head is not None:
                from awam.execution.physical_review import PhysicalHeadDiagnosticPolicy

                policy = PhysicalHeadDiagnosticPolicy(
                    policy,
                    self.head,
                    directory / "physical_head",
                    checkpoint_sha256=self.head.checkpoint_sha256,
                    training_mask=self.head_mask,
                )
            (directory / "policy_binding.json").write_text(
                json.dumps(
                    {
                        "task": task,
                        "memory_task": memory.resolve_task(task),
                        "planner_model": config.model,
                        "official_binding": self.binding,
                        "deployment": self.identity,
                        "stage2": (
                            {
                                "paired_manifest": self.stage2_manifest,
                                "prediction_controls_execution": review_enabled,
                                "physical_review": self.config.get(
                                    "physical_review", {}
                                ),
                                "max_physical_decisions": int(
                                    self.config.get("max_physical_decisions", 200)
                                ),
                            }
                            if self.stage2_checkpoint
                            else None
                        ),
                        "role": "strategy only; no evaluator success access",
                    },
                    indent=2,
                )
                + "\n"
            )
            session = RoboDojoPrimitiveSession(env, policy, directory / "actions")
            execute = session.execute
            experience = None
            if self.stage2_checkpoint and (review_enabled or online_memory is not None):
                from awam.memory.physical_feedback import PhysicalExperienceMemory

                experience = PhysicalExperienceMemory(
                    directory / "instance_memory.jsonl",
                    task=task,
                    evidence_root=directory,
                )

                def record_experience(planned, prediction, result):
                    if result.get("executed_rows", 0) > 0:
                        result["observed_evidence"] = experience.record_observation(
                            env.get_obs(), executed_rows=result["executed_rows"]
                        )
                    return experience(planned, prediction, result)

                if not review_enabled:

                    def execute(planned, **controllers):
                        from awam.execution.physical_review import PhysicalPrediction

                        result = session.execute(planned, **controllers)
                        diagnostic = getattr(policy, "last_diagnostic", None)
                        if diagnostic is not None:
                            try:
                                feedback = record_experience(
                                    planned,
                                    PhysicalPrediction(**diagnostic["prediction"]),
                                    result,
                                )
                                if feedback is not None:
                                    result["memory_feedback"] = feedback
                            except Exception as error:
                                result["memory_update_error"] = type(error).__name__
                        return result

            if self.stage2_checkpoint and review_enabled:
                from awam.execution.physical_review import (
                    ReviewedPrimitiveExecutor,
                    PhysicalReviewer,
                )

                def imagine(observation, planned):
                    step = env.action_steps
                    candidate, prediction = policy.imagine_and_record(
                        observation, planned, controls_execution=True
                    )
                    if env.action_steps != step:
                        raise ValueError(
                            "Environment advanced during physical imagination"
                        )
                    candidate["observation_action_step"] = step
                    return candidate, prediction

                def record_review(planned, candidate, prediction, review):
                    from awam.contracts.common import append_jsonl

                    append_jsonl(
                        directory / "physical_reviews.jsonl",
                        dict(
                            instruction=planned.condition,
                            invocation_id=prediction.invocation_id,
                            commands_sha256=candidate["commands_sha256"],
                            diagnostic=candidate["diagnostic"],
                            decision=review["decision"],
                            prediction_controls_execution=True,
                        ),
                    )

                def execute_cached(candidate, planned, **controllers):
                    return session.execute_reviewed(candidate, planned, **controllers)

                execute = ReviewedPrimitiveExecutor(
                    capture=env.get_obs,
                    imagine=imagine,
                    execute_cached=execute_cached,
                    on_outcome=record_experience,
                    on_review=record_review,
                    reviewer=PhysicalReviewer(**self.config.get("physical_review", {})),
                    max_decisions=int(self.config.get("max_physical_decisions", 200)),
                )
            steps = load_memory_conditions(memory.root, task)
            from awam.adapters.robodojo.catalog import bind_task_conditions

            steps, capabilities = bind_task_conditions(
                steps, memory.resolve_task(task), env.task_instruction
            )
            # Memory/catalogue stays in the model interpreter. The Isaac
            # observer receives declared targets only, never Planner imports.
            import yaml
            from awam.adapters.robodojo.native_bindings import resolve_native_binding

            binding_path = (
                Path(__file__).resolve().parents[3]
                / "train_awam/configs/robodojo/native_bindings.yaml"
            )
            binding_spec = yaml.safe_load(binding_path.read_text())["tasks"].get(
                task.removesuffix("_random"), {}
            )
            binding_sha = file_sha256(binding_path)
            memory_sha = file_sha256(memory.root / "release_manifest.json")

            def audit_binding(context):
                matches = [
                    c for c in steps if c.released_step_id == context["condition_id"]
                ]
                condition = matches[0] if len(matches) == 1 else None
                return dict(
                    native_binding=resolve_native_binding(
                        context["composition"],
                        binding_spec,
                        condition=condition,
                        catalog=steps,
                    ),
                    bindings_sha256=binding_sha,
                    memory_manifest_sha256=memory_sha,
                )

            env.audit_binding_provider = audit_binding

            def learn_instance(loop, executing_model, run, summary):
                if online_memory is None:
                    return
                try:
                    report = online_memory.learn(
                        loop,
                        executing_model,
                        experience,
                        # The official policy never receives evaluator success.
                        # False here would incorrectly label every solved run failed.
                        solved=None,
                        max_turns=int(self.config.get("memory_learning_turns", 16)),
                        mounted_memory=run / "memory",
                    )
                except Exception as error:
                    # Post-episode learning cannot rewrite actual motion or scores.
                    report = dict(
                        status="ERROR", error=f"{type(error).__name__}: {error}"
                    )
                (directory / "memory_learning.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )

            result = evaluate_episode(
                model=model,
                steps=steps,
                observe_scene=session.observe,
                execute_primitive=execute,
                task_success=env.solved,
                evaluation_stopped=env.stopped,
                recover_arms=session.recover,
                reset_arms=session.reset,
                capture_state=env.snapshot,
                task_instruction=env.task_instruction,
                task=task,
                benchmark="robodojo",
                output_dir=directory / "loop",
                layered_memory=memory,
                memory_enabled=True,
                checkpoint_identity=canonical_hash(self.identity),
                execution_steps=28,
                runtime_capabilities=capabilities,
                seed=int((self.binding or {}).get("layout", 0)),
                task_config=self.config.get("env_cfg_type", "arx_x5"),
                post_episode_memory=(
                    learn_instance if online_memory is not None else None
                ),
            )
            (directory / "policy_loop.json").write_text(
                json.dumps(
                    {
                        "scope": "policy lifecycle only; official evaluator owns all scores",
                        "result": asdict(result),
                    },
                    indent=2,
                )
                + "\n"
            )
            if not env.stopped():
                raise RuntimeError(
                    "RPent stopped before official evaluator ended the episode"
                )
        except BaseException as error:
            env.fail(error)
            (directory / "policy_error.txt").write_text(
                f"{type(error).__name__}: {error}\n"
            )
