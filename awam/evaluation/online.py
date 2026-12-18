"""Run online Task + Primitive Memory evaluation through RPent and PrimitiveWAM."""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import traceback
import types
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml
from PIL import Image

from awam.execution.observation import (
    THREE_CAMERA_LAYOUT_ID, build_three_camera_mosaic,
)
from awam.simulation.environments.robotwin import build_wam_environment, configure_sapien_egl
from awam.simulation.environments.bicoord import OFFICIAL_SOURCE, camera_contract_provenance
from awam.contracts.common import canonical_hash, file_sha256, project_path
from awam.evaluation.episode import evaluate_episode
from awam.execution.executor import (
    PrimitiveWAMDeployment, PrimitiveWAMExecutor, load_native_policy,
)
from awam.memory.layered import LayeredPlannerMemory
from awam.planner.models.qwen_backend import InProcessQwenConfig
from awam.planner.models.qwen import Qwen35PydanticModel
from awam.planner.models.api import ApiPlannerConfig, NativeAuditedApiModel
from awam.planner.primitives import (
    primitive_lane_call,
    refine_lane_references,
)
from awam.execution.codec import PROMPT, condition_cache_path, prepare_cached_context

import torch


_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_TRAINING_ALIGNED_ASSETS_ROOT = _REPOSITORY_ROOT / "data/datasets/assets"
_CURRENT_PLANNER_MEMORY = (
    _REPOSITORY_ROOT / "train_awam/data/prior_memory_bicoord")
_CURRENT_CONDITION_CATALOG = (
    _REPOSITORY_ROOT
    / "data/datasets/awam_planner/bicoord_rpent_EV/condition_catalog_v1/catalog.json")
_ROBOT_CAMERA_URDF = Path(
    "embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf")
_OFFICIAL_STEP_LIMITS = {
    "robotwin": (_REPOSITORY_ROOT /
                 "third_party/RoboTwin/env_cfg/task_config/_eval_step_limit.yml"),
    "bicoord": (_REPOSITORY_ROOT /
                "third_party/BiCoord-Bench/task_config/_eval_step_limit.yml"),
}
_EXPERT_SOURCE_ROOTS = {
    "robotwin": _REPOSITORY_ROOT / "data/datasets/robotwin_source",
    "bicoord": _REPOSITORY_ROOT / "data/datasets/bicoord_source",
}


def _write_run_manifest(path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist evaluation lifecycle state."""
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    temporary.replace(path)


def _bicoord_device_binding(
        device: str, visible_devices: str | None = None) -> dict[str, str]:
    """Bind BiCoord rendering and PrimitiveWAM to one process-visible GPU.

    Selecting ``cuda:N`` alone does not constrain OIDN: it may still create a
    default context on physical GPU 0. Production BiCoord workers therefore
    expose exactly one physical GPU and address it as logical ``cuda:0``.
    """
    normalized = str(device).strip().lower()
    visible = (os.environ.get("CUDA_VISIBLE_DEVICES")
               if visible_devices is None else visible_devices)
    entries = [item.strip() for item in str(visible or "").split(",")
               if item.strip()]
    if len(entries) != 1 or normalized != "cuda:0":
        raise ValueError(
            "BiCoord requires process-level single-GPU isolation: set "
            "CUDA_VISIBLE_DEVICES to exactly one physical GPU and pass "
            f"--device cuda:0; got visible={visible!r}, device={device!r}")
    return {
        "contract": "bicoord-simulator-primitivewam-colocated/v1",
        "physical_visible_device": entries[0],
        "simulator_render_device": normalized,
        "primitivewam_device": normalized,
    }


def _assets_provenance(assets_root: Path) -> dict[str, Any]:
    """Bind the simulator camera geometry used for model-visible RGB."""
    root = assets_root.expanduser().resolve()
    robot_urdf = root / _ROBOT_CAMERA_URDF
    if not robot_urdf.is_file():
        raise FileNotFoundError(
            f"assets root is missing the camera-bearing robot URDF: {robot_urdf}")
    camera = camera_contract_provenance(root)
    return {
        "assets_root": project_path(root),
        "robot_camera_urdf": project_path(robot_urdf),
        "robot_camera_urdf_sha256": camera["source_urdf_sha256"],
        "effective_robot_camera_urdf_sha256": camera["effective_urdf_sha256"],
        "camera_contract": camera["contract"],
        "camera_contract_source": "awam.simulation.environments.bicoord.CAMERA_CONTRACT",
    }


def _resolve_task_instruction(task: str, environment_instruction: Any) -> tuple[str, str]:
    if isinstance(environment_instruction, str) and environment_instruction.strip():
        return environment_instruction.strip(), "benchmark_environment"
    return ("Complete the benchmark task: " + task.replace("_", " ") + ".",
            "benchmark_task_id_fallback")


@dataclass(frozen=True)
class PlannedStep:
    step: Any
    record_index: int = 0
    condition: str = ""
    arm: str = "right"
    source_step_id: str | None = None
    released_step_id: str | None = None


def _released_condition_rows(steps: list[PlannedStep]) -> tuple[dict[str, Any], ...]:
    """Expose the same structured catalog rows used by offline judgment."""
    rows = []
    for planned in steps:
        left, right = refine_lane_references(
            planned.condition,
            primitive_lane_call(getattr(planned.step, "left", None)),
            primitive_lane_call(getattr(planned.step, "right", None)),
        )
        rows.append({
            "condition_id": planned.released_step_id or planned.step.step_id,
            "instruction": planned.condition,
            "left": left.model_dump() if left else None,
            "right": right.model_dump() if right else None,
        })
    return tuple(rows)


@dataclass(frozen=True)
class V10SemanticAnchor:
    instance_id: str
    referring_expression: str


@dataclass(frozen=True)
class V10SemanticArguments:
    target: V10SemanticAnchor
    reference: V10SemanticAnchor | None = None


@dataclass(frozen=True)
class V10SemanticLane:
    primitive: str
    arguments: V10SemanticArguments


@dataclass(frozen=True)
class V10ExecutionBudget:
    max_wam_calls: int = 1
    max_action_steps: int = 28
    termination_stable_steps: int = 1


@dataclass(frozen=True)
class V10SemanticConditionStep:
    """Runtime tool identity for v10; the WAM contract is its condition text."""

    step_id: str
    left: V10SemanticLane | None
    right: V10SemanticLane | None
    skill_id: str
    execution_budget: V10ExecutionBudget
    local_execution_goal: str

    def validate(self) -> None:
        if not self.step_id or not self.skill_id or not self.local_execution_goal.strip():
            raise ValueError("v10 semantic condition step has an empty identity")
        if self.left is None and self.right is None:
            raise ValueError("v10 semantic condition step has no active arm")
        if self.execution_budget.max_wam_calls < 1 or self.execution_budget.max_action_steps < 1:
            raise ValueError("v10 semantic condition step has an invalid budget")


@dataclass(frozen=True)
class ObservedPrimitiveOutcome:
    outcome_id: str
    step_id: str
    success: bool | None
    failure_reason: str | None
    wam_calls: int
    executed_action_steps: int
    termination_stable_steps: int
    chunks: tuple[Any, ...]
    robot_motion_summary: dict[str, Any]
    dispatch_completed: bool = False
    primitive_completion: str = "unverified"
    completion_evidence: dict[str, Any] | None = None
    tool_budget_exhausted: bool = False
    precondition_conflicts: tuple[dict[str, Any], ...] = ()

    @property
    def executed_rows(self) -> int:
        return self.executed_action_steps


class _PrimitiveExecutionEnv:
    """Expose the executor protocol while preserving RoboTwin's qpos batching."""

    def __init__(self, wrapper, *, video_path: Path | None = None,
                 video_camera: str = "observer_camera", video_fps: int = 10):
        self.wrapper = wrapper
        self.actions: list[np.ndarray] = []
        self.observed_actions: list[np.ndarray] = []
        self.ee_paths: dict[str, list[np.ndarray]] = {"left": [], "right": []}
        self.gripper_paths: dict[str, list[float]] = {"left": [], "right": []}
        self.video_path = video_path
        self.video_camera = video_camera
        self.video_fps = video_fps
        self._video_writer = None
        self._video_frame_count = 0
        self._video_shape: tuple[int, int] | None = None
        self._reset_lane_override = None
        self.capture_mosaic = False
        self.mosaic_frames = []

    def record_video_frame(self, observation: dict[str, Any] | None = None) -> None:
        """Append one audit frame without changing Planner or WAM input."""
        if self.video_path is None:
            return
        if self.video_camera == "observer_camera":
            cameras = getattr(self.wrapper.env, "cameras", None)
            getter = getattr(cameras, "get_observer_rgb", None)
            if getter is None:
                raise ValueError(
                    "AWAM execution video camera is unavailable: observer_camera")
            frame = np.asarray(getter(), dtype=np.uint8)
        else:
            camera = ((observation or {}).get("observation") or {}).get(
                self.video_camera)
            if not isinstance(camera, dict) or camera.get("rgb") is None:
                raise ValueError(
                    f"AWAM execution video camera is unavailable: {self.video_camera}")
            frame = np.asarray(camera["rgb"], dtype=np.uint8)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"AWAM execution video requires HxWx3 RGB, got {frame.shape}")
        height, width = map(int, frame.shape[:2])
        if self._video_shape is None:
            import imageio.v2 as imageio
            self.video_path.parent.mkdir(parents=True, exist_ok=True)
            self._video_shape = (height, width)
            self._video_writer = imageio.get_writer(
                str(self.video_path), fps=self.video_fps, codec="libx264",
                pixelformat="yuv420p", macro_block_size=2)
        elif self._video_shape != (height, width):
            raise ValueError(
                "AWAM execution video frame geometry changed: "
                f"{self._video_shape} != {(height, width)}")
        self._video_writer.append_data(frame)
        self._video_frame_count += 1

    def close_video(self) -> dict[str, Any] | None:
        """Finalize and identify the execution-video camera exactly once."""
        if self._video_writer is not None:
            self._video_writer.close()
            self._video_writer = None
        if self.video_path is None or not self.video_path.is_file():
            return None
        height, width = self._video_shape or (0, 0)
        return {
            "path": project_path(self.video_path),
            "sha256": file_sha256(self.video_path),
            "camera": self.video_camera,
            "fps": self.video_fps,
            "frame_count": self._video_frame_count,
            "width": width,
            "height": height,
        }

    def capture_mosaic_frame(self, observation):
        cameras = observation["observation"]
        self.mosaic_frames.append(build_three_camera_mosaic(
            cameras["head_camera"]["rgb"], cameras["left_camera"]["rgb"],
            cameras["right_camera"]["rgb"]))

    def begin_capture(self) -> None:
        self.mosaic_frames = []
        self.capture_start_step = int(self.wrapper.env.take_action_cnt)
        if self.capture_mosaic:
            self.capture_mosaic_frame(self.wrapper.get_obs())
        self.actions = []
        self.observed_actions = [np.asarray(
            self.wrapper.get_obs()["joint_action"]["vector"], dtype=np.float32).copy()]
        self.ee_paths = {side: [self._ee_xyz(side)] for side in ("left", "right")}
        self.gripper_paths = {side: [self._gripper_value(side)]
                              for side in ("left", "right")}

    def _ee_xyz(self, side: str) -> np.ndarray:
        robot = self.wrapper.env.robot
        method = getattr(robot, f"get_{side}_tcp_pose", None)
        if method is None:
            method = getattr(robot, f"get_{side}_ee_pose")
        pose = method()
        return np.asarray(pose[:3], dtype=np.float64)

    def _gripper_value(self, side: str) -> float:
        return float(getattr(self.wrapper.env.robot, f"get_{side}_gripper_val")())

    def get_obs(self):
        return self.wrapper.get_obs()

    def take_action(self, action, action_type: str = "qpos"):
        if action_type != "qpos":
            raise ValueError(f"WAM requires qpos execution, got {action_type!r}")
        if self._reset_lane_override is not None:
            side, targets, index = self._reset_lane_override
            action = np.asarray(action,dtype=np.float32).copy()
            cols = slice(0,7) if side=='left' else slice(7,14)
            action[cols] = targets[index,cols]
            self._reset_lane_override = (side,targets,index+1) if index+1<len(targets) else None
        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        result = self.wrapper.take_joint_action(action)
        observation = self.wrapper.get_obs()
        self.record_video_frame(observation)
        if self.capture_mosaic:
            self.capture_mosaic_frame(observation)
        self.observed_actions.append(np.asarray(
            observation["joint_action"]["vector"], dtype=np.float32).copy())
        for side in ("left", "right"):
            self.ee_paths[side].append(self._ee_xyz(side))
            self.gripper_paths[side].append(self._gripper_value(side))
        return result

    def path_length(self, side: str) -> float:
        path = self.ee_paths[side]
        return float(sum(np.linalg.norm(right - left)
                         for left, right in zip(path, path[1:])))

    def motion_summary(self) -> dict[str, Any]:
        """Return bounded numeric evidence for commanded and observed motion."""
        commanded = np.asarray(self.actions, dtype=np.float32)
        observed = np.asarray(self.observed_actions, dtype=np.float32)
        arms = {}
        for side, lane in (("left", slice(0, 7)), ("right", slice(7, 14))):
            tcp = self.ee_paths[side]
            arm: dict[str, Any] = {
                "path_length_m": self.path_length(side),
                "tcp_start_xyz": tcp[0].tolist(),
                "tcp_end_xyz": tcp[-1].tolist(),
                "tcp_net_displacement_m": float(np.linalg.norm(tcp[-1] - tcp[0])),
                "gripper_start": self.gripper_paths[side][0],
                "gripper_end": self.gripper_paths[side][-1],
            }
            for name, values in (("commanded_qpos", commanded),
                                 ("observed_qpos", observed)):
                lane_values = values[:, lane] if values.size else np.empty((0, 7))
                if len(lane_values):
                    arm[f"{name}_start"] = lane_values[0].tolist()
                    arm[f"{name}_end"] = lane_values[-1].tolist()
                    arm[f"{name}_range"] = np.ptp(lane_values, axis=0).tolist()
                    arm[f"{name}_max_row_delta_l2"] = float(max(
                        (np.linalg.norm(right - left)
                         for left, right in zip(lane_values, lane_values[1:])),
                        default=0.0))
            arms[side] = arm
        return {"provider": "executed_robot_motion/v2", "sample_count": len(self.actions),
                "arms": arms}



def _png(array: Any) -> bytes:
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format="PNG", compress_level=1)
    return stream.getvalue()


def _runtime_lane_primitive(lane: dict[str, Any], *, side: str = "",
                            condition: str = "") -> str:
    """Project placement-bound Hold analysis labels onto the executed verb."""
    primitive = str(lane["primitive"])
    clauses = condition.lower().replace(", and ", "\n").splitlines()
    explicit_place = any(clause.strip().startswith("place ") and
                         f"with the {side} arm" in clause for clause in clauses)
    if primitive == "Hold" and (explicit_place or lane.get("destination") or
                                 (lane.get("arguments") or {}).get("destination")):
        return "Place"
    return primitive




def _official_step_limit(benchmark: str, task: str) -> tuple[int, Path]:
    key = benchmark.lower()
    if key not in _OFFICIAL_STEP_LIMITS:
        raise ValueError(f"unsupported official step-limit benchmark: {benchmark}")
    source = _OFFICIAL_STEP_LIMITS[key]
    limits = yaml.safe_load(source.read_text())
    value = int(limits.get(task, 1000))
    if value <= 0:
        raise ValueError(
            f"invalid {benchmark} episode step limit for {task}: {value}")
    return value, source


def _expert_trajectory_path(benchmark: str, task: str, episode: int) -> Path:
    """Resolve the source expert episode that defines the test horizon."""
    key = benchmark.lower()
    if key not in _EXPERT_SOURCE_ROOTS:
        raise ValueError(f"unsupported expert-source benchmark: {benchmark}")
    root = _EXPERT_SOURCE_ROOTS[key] / task
    direct = root / "demo_clean" / "data" / f"episode{int(episode)}.hdf5"
    candidates = ([direct] if direct.is_file() else sorted(
        path for path in root.glob(
            f"**/aloha-agilex_clean_50/data/episode{int(episode)}.hdf5")
        if path.is_file()))
    if len(candidates) != 1:
        raise FileNotFoundError(
            "expected one expert trajectory for the default online budget, found "
            f"{len(candidates)} under {root}")
    return candidates[0]


def _expert_trajectory_rows(path: Path) -> int:
    """Read and cross-check the authoritative action horizon from HDF5."""
    import h5py

    with h5py.File(path, "r") as episode:
        lengths = {
            name: int(episode[name].shape[0])
            for name in ("endpose", "joint_action/vector")
            if name in episode
        }
    if not lengths:
        raise ValueError(f"expert trajectory has no action rows: {path}")
    if len(set(lengths.values())) != 1:
        raise ValueError(
            f"expert trajectory action arrays disagree: {path}: {lengths}")
    rows = next(iter(lengths.values()))
    if rows <= 0:
        raise ValueError(f"expert trajectory is empty: {path}")
    return rows


def _expert_trajectory_step_limit(
        expert_action_rows: int, multiplier: float = 1.5,
        action_chunk: int = 28) -> int:
    """Scale expert rows and round up to a complete WAM chunk."""
    import math

    if expert_action_rows <= 0:
        raise ValueError("expert action rows must be positive")
    if multiplier < 1.0 or action_chunk <= 0:
        raise ValueError("multiplier/action chunk must be >=1/positive")
    scaled_rows = math.ceil(expert_action_rows * multiplier)
    return math.ceil(scaled_rows / action_chunk) * action_chunk




def _semantic_steps_from_catalog(catalog_path: Path, task: str) -> tuple[list[PlannedStep], list[dict[str, Any]]]:
    """Compile exact released conditions without turning the catalog into Memory."""
    catalog = json.loads(catalog_path.read_text())
    if catalog.get("schema") != "primitivewam-released-condition-catalog-v1":
        raise ValueError("released condition catalog schema mismatch")
    if catalog.get("status") != "PASS":
        raise ValueError("released condition catalog is not PASS")
    expected_hash = canonical_hash({
        "tasks": catalog.get("tasks", {}),
        "skills": {key: {canonical_hash({
            "lineage": row.get("lineage"), "skill_id": row.get("skill_id"),
            "instruction": row.get("instruction")
        }): row for row in values}
                   for key, values in catalog.get("skill_references", {}).items()},
    })
    if catalog.get("catalog_hash") != expected_hash:
        raise ValueError("released condition catalog hash mismatch")
    entries = catalog.get("tasks", {}).get(task)
    if not entries:
        raise ValueError(f"released condition catalog has no task: {task}")
    # Dispatch only complete entries in the hash-bound catalog. A paired
    # entry does not independently publish either of its lanes.
    steps: list[PlannedStep] = []
    records: list[dict[str, Any]] = []

    def anchor(value: Any, side: str, kind: str) -> V10SemanticAnchor:
        if isinstance(value, dict):
            expression = str(value.get("referring_expression") or
                             value.get("category") or value.get("instance_id") or
                             "the current semantic target")
        else:
            expression = str(value or "the current semantic target")
        return V10SemanticAnchor(
            instance_id="semantic-role:" + canonical_hash({
                "task": task, "expression": expression,
                "side": side, "kind": kind})[:20],
            referring_expression=expression)

    for entry in entries:
        instruction = str(entry.get("condition") or "")
        source = entry.get("step") or {}
        lanes: dict[str, V10SemanticLane | None] = {}
        released_lanes: dict[str, Any] = {}
        for side in ("left", "right"):
            lane = source.get(side)
            released_lanes[side] = lane
            if lane is None:
                lanes[side] = None
                continue
            # Normalize through the same public Planner-call contract used by
            # T Memory compilation.  Reading only target/reference/destination
            # here silently erased valid v11 roles such as hold_relation,
            # placement_relation, receiver_container, source and tool.
            public_lane = primitive_lane_call(lane)
            if public_lane is None:  # guarded by ``lane is None`` above
                raise AssertionError("released lane normalization returned no lane")
            lanes[side] = V10SemanticLane(
                primitive=public_lane.primitive,
                arguments=V10SemanticArguments(
                    target=anchor(public_lane.object, side, "target"),
                    reference=(anchor(public_lane.reference, side, "reference")
                               if public_lane.reference else None)))
        active = [side for side in ("left", "right") if lanes[side] is not None]
        if not instruction or not active:
            raise ValueError(f"invalid released condition entry for {task}")
        step_id = str(entry.get("entry_id") or canonical_hash({
            "task": task, "condition": instruction, "step": source}))
        step = V10SemanticConditionStep(
            step_id=step_id, left=lanes["left"], right=lanes["right"],
            skill_id=f"released-condition-catalog:{task}",
            execution_budget=V10ExecutionBudget(),
            local_execution_goal=instruction)
        step.validate()
        arm = active[0] if len(active) == 1 else "both"
        records.append({
            "type": "+".join(lanes[side].primitive for side in active),
            "released_wam_condition": instruction,
            "skill_instruction": None,
            "released_step": {
                "step_id": step_id, **released_lanes,
                "projection": entry.get("projection"),
            },
        })
        steps.append(PlannedStep(
            step=step, record_index=len(records) - 1, condition=instruction,
            arm=arm,
            source_step_id=(
                (entry.get("projection") or {}).get("source_entry_id")),
            released_step_id=step_id))
    return steps, records


def _bind_training_text_cache(policy, cache_root: Path,
                              conditions: list[str]) -> dict[str, str]:
    """Make deployment consume the exact hash-bound contexts used by SFT."""
    contexts = {}
    hashes = {}
    for condition in conditions:
        path = condition_cache_path(cache_root, condition).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"training text cache is missing: {path}")
        context, mask = prepare_cached_context(
            torch.load(path, map_location="cpu", weights_only=False))
        contexts[PROMPT.format(condition=condition)] = (context, mask)
        hashes[condition] = file_sha256(path)

    def encode_prompt(self, prompt):
        if not isinstance(prompt, str) or prompt not in contexts:
            raise ValueError("deployment prompt is absent from the bound training text cache")
        context, mask = contexts[prompt]
        return (context.unsqueeze(0).to(device=self.device, dtype=self.torch_dtype),
                mask.unsqueeze(0).to(device=self.device, dtype=torch.bool))

    policy.model.encode_prompt = types.MethodType(encode_prompt, policy.model)
    return hashes


def _condition_cache_hashes(cache_root: Path,
                            conditions: list[str]) -> dict[str, str]:
    """Bind online prompts to the released training instruction catalog.

    The cache files establish instruction identity only. Their stored text
    embeddings are deliberately not loaded into the inference model.
    """
    hashes = {}
    for condition in conditions:
        path = condition_cache_path(cache_root, condition).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"training condition is missing: {path}")
        hashes[condition] = file_sha256(path)
    return hashes


def _steps_for_text_mode(
    steps: list[PlannedStep], cache_root: Path, text_encoding: str,
) -> list[PlannedStep]:
    """Cached encoding requires a stored embedding for each complete condition."""
    if text_encoding == "online":
        return steps
    return [planned for planned in steps
            if condition_cache_path(cache_root, planned.condition).is_file()]


def _build_api_planner(model: str, *, base_url: str | None,
                       config: ApiPlannerConfig | None) -> NativeAuditedApiModel:
    """Pass the actual provider configuration into every online API episode."""
    cfg = config or ApiPlannerConfig(model=model)
    return NativeAuditedApiModel.from_config(replace(cfg, model=model, base_url=base_url))


def main(argv: list[str] | None = None,
         resident_models: dict[str, Any] | None = None,
         post_episode_memory: Callable[..., None] | None = None,
         release_stage: str | None = None) -> int:
    # Select only the environment assembly; both use the same RPent episode.
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--benchmark")
    selected, _ = selector.parse_known_args(argv)
    if release_stage is not None and selected.benchmark != "bicoord":
        raise ValueError("Stage1 release supports BiCoord only")
    if selected.benchmark == "robodojo":
        from awam.evaluation.robodojo import main as robodojo_main
        return robodojo_main(argv, post_episode_memory=post_episode_memory)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", choices=("robotwin", "bicoord", "robodojo"),
                        default="robotwin")
    parser.add_argument("--task", default="move_stapler_pad")
    parser.add_argument("--episode", type=int, default=33)
    parser.add_argument("--reset-seed", type=int, default=37)
    parser.add_argument("--official-test-case", type=Path,
                        help="BiCoord official expert-screened test-case evidence")
    parser.add_argument("--skip-expert-check", action="store_true",
                        help="Explicitly permit a test case without official expert screening")
    parser.add_argument("--policy-seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int,
                        help="explicit episode simulator-step budget override")
    parser.add_argument(
        "--episode-budget-multiplier", type=float, default=1.5,
        help=("expert-trajectory budget multiplier used when --max-steps is "
              "absent; the result is rounded up to a complete 28-step chunk"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--qwen-device", default="cuda:1")
    parser.add_argument("--render-mode", choices=("raster", "rt"), default="rt")
    parser.add_argument(
        "--record-video", action=argparse.BooleanOptionalAction, default=True,
        help="record observer_camera into this run's data/video")
    parser.add_argument("--record-prediction-video", action=argparse.BooleanOptionalAction, default=False,
                        help="unsupported for official one-pass inference; use recorded execution video")
    parser.add_argument("--record-primitives", action="store_true",
                        help="Capture immutable real Planner-to-WAM boundary states; off by default")
    parser.add_argument("--primitive-record-split", choices=("train", "development"),
                        help="Required declared source split when recording primitives")
    parser.add_argument(
        "--capture-model-inputs", action="store_true",
        help=("persist the exact local-Qwen provider messages and images for "
              "visual-grounding audit"))
    parser.add_argument("--agent-input", choices=("semantic",), default="semantic")
    parser.add_argument("--agent-mode", choices=("harnessvla",),
                        default="harnessvla")
    parser.add_argument("--replay-manifest", type=Path,
                        help="optional exact source replay identity gate")
    parser.add_argument(
        "--runtime-root", type=Path, default=OFFICIAL_SOURCE,
        help=("compatibility argument; BiCoord evaluation is pinned to the "
              "project-owned third_party/BiCoord-Bench runtime"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--deployment-config", type=Path,
                        help="Hash-bound portable deployment settings for an exported checkpoint")
    parser.add_argument("--action-checkpoint", type=Path,
                        help="hash-bound action-only post-training checkpoint")
    parser.add_argument("--stats", type=Path, default=Path(
        "data_public/data_models/WAM/robotwin/dataset_stats.json"))
    parser.add_argument("--text-cache", type=Path, default=Path(
        "data/datasets/primitivewam_11/text_cache"))
    parser.add_argument("--text-encoding", choices=("online", "cached"),
                        default="online")
    parser.add_argument(
        "--assets-root", type=Path, default=_TRAINING_ALIGNED_ASSETS_ROOT,
        help=("simulator assets that define model-visible camera geometry; "
              "defaults to the project-local assets used to build primitivewam_11"))
    parser.add_argument("--model-base", type=Path,
                        default=Path("data_public/data_models"))
    parser.add_argument("--qwen", type=Path, default=Path("data/models/Qwen3.5-27B"))
    parser.add_argument("--planner-provider", choices=("qwen-local", "api"),
                        default="qwen-local")
    parser.add_argument("--planner-model",
                        help="RPent provider-prefixed model ID for the API planner")
    parser.add_argument("--planner-base-url")
    parser.add_argument("--planner-config", type=Path,
                        help="Optional non-secret RPent API Planner YAML configuration")
    parser.add_argument("--memory-mode", choices=("disabled", "enabled"),
                        default="disabled")
    parser.add_argument(
        "--planner-memory", type=Path, default=_CURRENT_PLANNER_MEMORY,
        help="read-only RPent Memory release mounted once at episode bootstrap")
    parser.add_argument(
        "--condition-catalog", type=Path, default=_CURRENT_CONDITION_CATALOG,
        help="released action registry used independently of Planner Memory")
    args = parser.parse_args(argv)
    if args.record_prediction_video:
        parser.error("Official one-pass inference provides shared video features, not decoded prediction video")
    if release_stage is not None:
        from awam.release_policy import validate_stage1_runtime
        validate_stage1_runtime(args, post_episode_memory=post_episode_memory,
                            release_stage=release_stage)
    if args.record_primitives and (args.benchmark != "bicoord"
                                  or args.agent_mode != "harnessvla"
                                  or args.primitive_record_split is None):
        parser.error("Primitive recording requires real BiCoord Planner inference and explicit split")
    provider_config = None
    if args.planner_config:
        provider_config = ApiPlannerConfig.from_yaml(args.planner_config)
        provider_config.install_credentials()
        if args.planner_provider == "qwen-local":
            args.planner_provider = "api"
        args.planner_model = args.planner_model or provider_config.model
        args.planner_base_url = args.planner_base_url or provider_config.base_url
    if args.planner_provider == "api" and not args.planner_model:
        parser.error("--planner-model is required for --planner-provider api")
    if (args.benchmark == "bicoord" and
            args.runtime_root.expanduser().resolve() != OFFICIAL_SOURCE.resolve()):
        parser.error(
            "BiCoord runtime is code-owned and pinned to "
            f"{OFFICIAL_SOURCE}; do not select an external runtime copy")
    # BiCoord's official asset overlay changes cwd while constructing the
    # environment. Freeze every user path before importing/resetting it.
    for name in ("checkpoint", "action_checkpoint", "deployment_config", "stats", "text_cache", "assets_root",
                 "model_base", "qwen", "planner_memory",
                 "condition_catalog", "runtime_root",
                 "replay_manifest"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    image_dir = output / "data" / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    assets_provenance = _assets_provenance(args.assets_root)
    device_binding = (_bicoord_device_binding(args.device)
                      if args.benchmark == "bicoord" else None)
    if args.benchmark == "bicoord":
        from awam.memory.bindings import DEFAULT_BICOORD_MEMORY
        task_bindings_root = (args.planner_memory if release_stage == "stage1" else Path(
            os.environ.get("AWAM_PLANNER_MEMORY", str(DEFAULT_BICOORD_MEMORY))))
        task_bindings_root = task_bindings_root.expanduser().resolve()
        task_bindings_manifest = task_bindings_root / "release_manifest.json"
    else:
        task_bindings_root = None
        task_bindings_manifest = None
    log: dict[str, Any] = {"schema": "awam-rpent-one-task-evaluation/v1",
                           "release_stage": release_stage,
                           "benchmark": args.benchmark, "task": args.task,
                           "episode": args.episode,
                           "reset_seed": args.reset_seed,
                           "policy_seed": args.policy_seed,
                           "bicoord_runtime_revision_policy": (
                               "USER_WAIVED_MISSING_GIT_USE_FILE_HASH_PROVENANCE"
                               if (args.benchmark == "bicoord" and
                                   os.environ.get("AWAM_ALLOW_UNVERSIONED_BICOORD_RUNTIME") == "1")
                               else "REQUIRE_PINNED_GIT_REVISION"),
                           "status": "RUNNING",
                           "device_binding": device_binding,
                           "task_binding_owner": (project_path(task_bindings_root)
                                                  if task_bindings_root else None),
                           "task_binding_owner_manifest_sha256": (
                               file_sha256(task_bindings_manifest)
                               if task_bindings_manifest is not None
                               and task_bindings_manifest.is_file() else None),
                           **assets_provenance}
    manifest_path = output / "run_manifest.json"
    _write_run_manifest(manifest_path, log)
    wrapper = None
    primitive_env = None
    primitive_recorder = None
    try:
        layered_memory = (LayeredPlannerMemory(args.planner_memory)
                          if args.memory_mode == "enabled" else None)
        expert_primitive_count = None
        if args.benchmark == "bicoord":
            from awam.memory.bindings import load_task_binding_row
            expert_primitive_count = int(load_task_binding_row(
                args.task, task_bindings_root)["expert_primitive_count"])
        if args.condition_catalog is not None:
            steps, execution_records = _semantic_steps_from_catalog(
                args.condition_catalog, args.task)
        else:
            raise ValueError(
                "semantic Agent input requires a released condition catalog")
        replay_manifest_path = args.replay_manifest.resolve() if args.replay_manifest else None
        if replay_manifest_path is not None:
            replay_manifest = json.loads(replay_manifest_path.read_text())
            if (replay_manifest.get("status") != "EXACT_REPLAY"
                    or int(replay_manifest.get("episode", -1)) != args.episode
                    or int(replay_manifest.get("source_seed", -1)) != args.reset_seed
                    or float(replay_manifest.get("joint_parity", {}).get("max_abs", math.inf)) != 0.0):
                raise ValueError("episode/reset seed is not backed by an exact source replay")
        expert_source_path = None
        expert_action_rows = None
        if args.max_steps is None and args.official_test_case is None:
            expert_source_path = _expert_trajectory_path(
                args.benchmark, args.task, args.episode)
            expert_action_rows = _expert_trajectory_rows(expert_source_path)
        steps = _steps_for_text_mode(
            steps, args.text_cache, args.text_encoding)
        if not steps:
            raise ValueError("task has no text-cache-bound semantic Primitive instructions")
        _released_condition_rows(steps)
        if args.deployment_config is None:
            checkpoint_manifest = args.checkpoint.with_suffix(".manifest.json")
            expected_checkpoint = json.loads(checkpoint_manifest.read_text())["checkpoint_sha256"]
            if file_sha256(args.checkpoint.resolve()) != expected_checkpoint:
                raise ValueError("checkpoint hash does not match its identity manifest")
        # Load code/model dependencies before BiCoord installs its official
        # process-local env overlay and purges the conflicting RoboTwin modules.
        resident_models = resident_models if resident_models is not None else {}
        if args.deployment_config is not None:
            portable = json.loads(args.deployment_config.read_text())
            if portable.get('benchmark') != args.benchmark:
                raise ValueError('portable deployment benchmark mismatch')
        deployment = PrimitiveWAMDeployment(
            checkpoint=args.checkpoint, dataset_stats=args.stats,
            model_base=args.model_base, device=args.device,
            seed=args.policy_seed, action_checkpoint=args.action_checkpoint,
            deployment_config=args.deployment_config)
        policy = resident_models.get("policy")
        if policy is None:
            policy = load_native_policy(deployment)
            resident_models["policy"] = policy
        elif getattr(policy, "deployment_identity", None) != deployment.identity():
            raise ValueError("resident policy differs from requested deployment identity")
        if args.record_prediction_video:
            raise ValueError("Official WAM one-pass inference does not generate prediction video")
        policy.capture_prediction_video = False
        deployment_identity = policy.deployment_identity
        conditions = list(dict.fromkeys(planned.condition for planned in steps))
        cached_conditions = [
            condition for condition in conditions
            if condition_cache_path(args.text_cache, condition).is_file()
        ]
        text_cache_hashes = _condition_cache_hashes(
            args.text_cache, cached_conditions)
        online_condition_hashes = {
            condition: canonical_hash({"condition": condition})
            for condition in conditions
        }
        runtime_derived_conditions = [
            condition for condition in conditions
            if condition not in text_cache_hashes
        ]
        if args.text_encoding == "cached":
            _bind_training_text_cache(policy, args.text_cache, conditions)
        qwen = None
        if args.planner_provider == "qwen-local":
            qwen = resident_models.get("qwen")
            if qwen is None:
                qwen = Qwen35PydanticModel(InProcessQwenConfig(
                    model_path=str(args.qwen), device_map=args.qwen_device,
                    camera_mode="harnessvla_views", max_new_tokens=256))
                resident_models["qwen"] = qwen
        else:
            # Each RPent solve() owns a fresh asyncio.run(). API transports
            # may bind to that loop, so they must not survive into the next
            # resident-worker episode. Only heavyweight local models are
            # safe and useful to retain.
            qwen = _build_api_planner(
                args.planner_model, base_url=args.planner_base_url,
                config=provider_config)
        if args.capture_model_inputs:
            if args.planner_provider != "qwen-local":
                parser.error(
                    "--capture-model-inputs is supported only by qwen-local")
            qwen.set_model_input_capture(output / "model_inputs")
        configure_sapien_egl()
        if args.benchmark == "bicoord":
            from awam.simulation.environments.bicoord import build_bicoord_environment
            from awam.adapters.bicoord.episode import BiCoordEpisodeAdapter
            wrapper = build_bicoord_environment(
                args.task, args.reset_seed,
                runtime_root=args.runtime_root.resolve(),
                assets_root=args.assets_root.resolve(),
                task_config="demo_clean", render_device=args.device)
            simulator_binding = BiCoordEpisodeAdapter(
                args.task, wrapper, args.reset_seed)
        else:
            from awam.adapters.robotwin.episode import RoboTwinEpisodeAdapter
            wrapper = build_wam_environment(
                args.task, args.reset_seed, task_config="demo_clean",
                render_mode=args.render_mode, assets_root=args.assets_root.resolve(),
                episode_index=args.episode, reset_is_test=False,
                reset_eval_mode=False)
            simulator_binding = RoboTwinEpisodeAdapter(
                args.task, wrapper, args.reset_seed)
        from awam.evaluation.primitive_verifier import SimulatorPrimitiveVerifier
        simulator_verifier = SimulatorPrimitiveVerifier(
            simulator_binding,
            facts_audit_path=output / "loop/states/primitive_physical_facts.jsonl")
        native_step_limit_raw = wrapper.env.step_lim
        if args.official_test_case is not None:
            case = json.loads(args.official_test_case.read_text())
            from awam.evaluation.bicoord_screening import validate_test_case
            if args.benchmark != "bicoord":
                raise ValueError("invalid official BiCoord test-case evidence")
            validate_test_case(case, args.task, args.reset_seed,
                               allow_skip=args.skip_expert_check)
            if args.max_steps is not None and args.max_steps != int(native_step_limit_raw):
                raise ValueError("official test must use the native step limit")
            wrapper.env.set_instruction(instruction=case["instruction"])
            log["official_test_case"] = {
                "path": project_path(args.official_test_case),
                "sha256": file_sha256(args.official_test_case),
                "reset_seed": args.reset_seed,
                "expert_check_passed": case.get("expert_check_passed") is True,
                "expert_check_skipped": case.get("expert_check_skipped") is True,
                "protocol": ("test_seed_without_expert_screening"
                             if case.get("expert_check_skipped") else
                             "official_test_scene_and_budget_30_case_subset"),
            }
        native_step_limit = (int(native_step_limit_raw)
                             if native_step_limit_raw is not None else None)
        official_step_limit, official_step_limit_source = _official_step_limit(
            args.benchmark, args.task)
        if args.max_steps is not None:
            episode_step_limit = int(args.max_steps)
        elif args.official_test_case is not None:
            episode_step_limit = native_step_limit
        elif expert_action_rows is not None:
            episode_step_limit = _expert_trajectory_step_limit(
                expert_action_rows, multiplier=args.episode_budget_multiplier)
        else:
            raise ValueError(
                "default online budget requires an authoritative expert "
                "Primitive route; pass --max-steps for unsupported benchmarks")
        if episode_step_limit is None or episode_step_limit <= 0:
            raise ValueError("--max-steps must be positive")
        wrapper.env.step_lim = episode_step_limit
        if args.record_primitives:
            from awam.adapters.bicoord.recording import PrimitiveRecorder, record_lineage
            lineage = record_lineage(args.stats.parent, args.task, args.episode,
                                     args.reset_seed, args.primitive_record_split)
            primitive_recorder = PrimitiveRecorder(
                output / "primitive_records", task=args.task, scene_seed=args.reset_seed,
                lineage=lineage, identity={
                    "wam_parent_hash": deployment_identity["checkpoint_sha256"],
                    "normalization_hash": deployment_identity["dataset_stats_sha256"],
                    "action_checkpoint_hash": deployment_identity.get("action_checkpoint_sha256"),
                    "scene_config_hash": canonical_hash({"task": args.task, "seed": args.reset_seed,
                        "assets": assets_provenance, "task_config": "demo_clean"}),
                    "scene_config": {"task_config": "demo_clean", "assets_root": str(args.assets_root)},
                    "planner_contract_version": "resolved-production-primitive-condition/v1"})
            log["primitive_record_source_hashes"] = {
                project_path(path): file_sha256(path) for path in (
                    Path(__file__), Path(__file__).parents[1] / "primitive_recorder.py",
                    Path(__file__).parents[1] / "simulation/primitive_state.py")}
        video_path = (output / "data" / "video" /
                      "awam_execution_observer_camera.mp4"
                      if args.record_video else None)
        primitive_env = _PrimitiveExecutionEnv(wrapper, video_path=video_path)
        primitive_env.capture_mosaic = args.record_prediction_video
        initial_observation = wrapper.get_obs()
        episode_start_joint_action = np.asarray(
            initial_observation["joint_action"]["vector"],
            dtype=np.float32,
        ).copy()
        if args.record_video:
            primitive_env.record_video_frame(initial_observation)
        executions: list[dict[str, Any]] = []
        shadow_chunk_trace: list[dict[str, Any]] = [{
            "schema": "awam-bicoord-shadow-chunk/v1",
            "condition": None, "wam_call_index": None,
            "action_step": int(wrapper.env.take_action_cnt),
            "native_stage_eval_score": (
                float(wrapper.env.stage_eval_score)
                if args.benchmark == "bicoord" else None),
            "native_task_success": bool(wrapper.env.check_success()),
            "agent_visible": False, "control_authority": False,
            "images": None,
        }]
        def robot_observables() -> dict[str, Any]:
            # Robot proprioception and physical finger joint state are
            # deployable. Scene contacts and object poses remain private.
            from awam.execution.gripper_observables import measured_gripper_observables
            arms = {}
            for side in ("left", "right"):
                arm = measured_gripper_observables(wrapper.env, side)
                robot = wrapper.env.robot
                pose_method = getattr(robot, f"get_{side}_tcp_pose", None)
                if pose_method is None:
                    pose_method = getattr(robot, f"get_{side}_ee_pose")
                arm["tcp_xyz_m"] = np.asarray(
                    pose_method()[:3], dtype=np.float64).tolist()
                arms[side] = arm
            return {"provider": "robotwin_measured_gripper/v2", "arms": arms}

        def save_mosaic(name: str) -> str:
            camera = wrapper.get_obs()["observation"]
            mosaic = build_three_camera_mosaic(
                camera["head_camera"]["rgb"], camera["left_camera"]["rgb"],
                camera["right_camera"]["rgb"])
            path = image_dir / name
            Image.fromarray(mosaic).save(path, format="PNG", compress_level=1)
            return project_path(path)

        def save_review_views(stem: str) -> dict[str, str]:
            """Save the synchronized Planner Head/Left Wrist/Right Wrist views."""
            raw = wrapper.get_obs()
            camera = raw["observation"]
            frames = {
                "head": np.asarray(camera["head_camera"]["rgb"], dtype=np.uint8),
                "left_wrist": np.asarray(
                    camera["left_camera"]["rgb"], dtype=np.uint8),
                "right_wrist": np.asarray(
                    camera["right_camera"]["rgb"], dtype=np.uint8),
            }
            paths = {}
            for view, frame in frames.items():
                path = image_dir / f"{stem}_{view}.png"
                Image.fromarray(frame).save(path, format="PNG", compress_level=1)
                paths[view] = project_path(path)
            return paths

        def record_execution(outcome, record: dict[str, Any], planned: PlannedStep) -> None:
            index = len(executions) + 1
            released = record["released_step"]
            display_lanes = {}
            for side in ("left", "right"):
                lane = released.get(side)
                runtime_lane = getattr(planned.step, side)
                if runtime_lane is None:
                    continue
                target = getattr(runtime_lane.arguments, "target", None)
                target_expression = getattr(target, "referring_expression", None)
                released_primitive = (
                    lane.get("primitive") if isinstance(lane, dict)
                    else runtime_lane.primitive)
                if isinstance(lane, dict):
                    released_target = (
                        lane.get("target")
                        or lane.get("source")
                        or lane.get("target_part")
                    )
                else:
                    released_target = target_expression
                display_lanes[side] = {
                    "primitive": runtime_lane.primitive,
                    "released_primitive": released_primitive,
                    "runtime_semantic_projection": (
                        "released_bimanual_lane_projection/v1"
                        if str(planned.released_step_id or "").startswith(
                            "lane-projection:")
                        else "destination_bound_hold_to_place/v1"
                        if runtime_lane.primitive != released_primitive else None),
                    "target": released_target,
                }
            executions.append({
                **asdict(outcome), "primitive": record["type"],
                "condition": planned.condition, "arm": planned.arm,
                "source_step_id": planned.source_step_id,
                "released_step": {
                    "skill_instruction": record.get("skill_instruction"),
                    **display_lanes},
                "final_images": save_review_views(
                    f"primitive_{index:02d}_after"),
            })

        active_temporal_condition: str | None = None
        primitive_start_images: dict[str, bytes] = {}
        primitive_start_observables: dict[str, Any] | None = None
        local_start_images: dict[str, bytes] = {}
        local_start_observables: dict[str, Any] | None = None
        last_primitive_start_joint_action: np.ndarray | None = None

        def planner_views() -> tuple[dict[str, bytes], dict[str, Any]]:
            raw = wrapper.get_obs()
            camera = raw["observation"]
            return ({
                "head": _png(camera["head_camera"]["rgb"]),
                "left_wrist": _png(camera["left_camera"]["rgb"]),
                "right_wrist": _png(camera["right_camera"]["rgb"]),
            }, robot_observables())

        def snapshot() -> dict[str, Any]:
            raw = wrapper.get_obs()
            camera = raw["observation"]
            public_observation = robot_observables()
            result = {"action_step": int(wrapper.env.take_action_cnt),
                    "planner_camera_contract": (
                        "rpent-current-synchronized-triplet-v1"),
                    "planner_visual_evidence_policy": "rpent_current_triplet",
                    "planner_image_order": [
                        "current head", "current left_wrist", "current right_wrist"],
                    "robot_observables": public_observation,
                    "primitive_start_anchor": primitive_start_observables,
                    "local_start_anchor": local_start_observables,
                    "planner_memory_version": (
                        layered_memory.memory_version if layered_memory else None),
                    "planner_judgment_card": None,
                    "_image_bytes": _png(camera["head_camera"]["rgb"]),
                    "_image_cam_bytes": _png(camera["left_camera"]["rgb"]),
                    "_image_wrist_bytes": _png(camera["right_camera"]["rgb"])}
            return result

        def observe_chunk(planned: PlannedStep, call_index: int) -> dict[str, str]:
            images = save_review_views(
                f"primitive_{len(executions) + 1:02d}_"
                f"chunk_{call_index + 1:02d}_after")
            shadow_chunk_trace.append({
                "schema": "awam-bicoord-shadow-chunk/v1",
                "condition": planned.condition,
                "wam_call_index": call_index,
                "action_step": int(wrapper.env.take_action_cnt),
                "native_stage_eval_score": (
                    float(wrapper.env.stage_eval_score)
                    if args.benchmark == "bicoord" else None),
                "native_task_success": bool(wrapper.env.check_success()),
                "agent_visible": False,
                "control_authority": False,
                "images": images,
            })
            return images

        def execute(planned: PlannedStep, *, reset_arm=None, reset_lift=False):
            if reset_lift:
                return {"executed_rows": 0, "error": "Reset lift is unavailable on this backend"}
            nonlocal active_temporal_condition
            nonlocal primitive_start_images, primitive_start_observables
            nonlocal local_start_images, local_start_observables
            nonlocal last_primitive_start_joint_action
            start_images, start_observables = planner_views()
            local_start_images = start_images
            local_start_observables = start_observables
            composition_key = (planned.condition,reset_arm)
            if active_temporal_condition != composition_key:
                active_temporal_condition = composition_key
                primitive_start_images = dict(start_images)
                primitive_start_observables = dict(start_observables)
                # Anchor Recover once for the complete current Primitive
                # composition, not once per 28-row execution chunk.
                last_primitive_start_joint_action = np.asarray(
                    wrapper.get_obs()["joint_action"]["vector"],
                    dtype=np.float32,
                ).copy()
            step = planned.step
            record = execution_records[planned.record_index]
            remaining = max(0, int(wrapper.env.step_lim) - int(wrapper.env.take_action_cnt))
            available_primitive_steps = (remaining // 28) * 28
            if available_primitive_steps == 0:
                conflicts = [{"predicate": "official_episode_step_limit_remaining",
                              "required_min": 1, "observed": 0,
                              "configured_limit": int(wrapper.env.step_lim)}]
                body = {"step_id": step.step_id, "success": False,
                        "failure_reason": "episode_budget_exhausted", "wam_calls": 0,
                        "executed_action_steps": 0, "termination_stable_steps": 0,
                        "chunks": ()}
                outcome = ObservedPrimitiveOutcome(
                    outcome_id=canonical_hash({**body, "conflicts": conflicts}), **body,
                    robot_motion_summary={"provider": "robotwin_measured_motion/v1",
                                          "arms": {}},
                    precondition_conflicts=tuple(conflicts))
                record_execution(outcome, record, planned)
                return outcome
            requested_steps = 28
            tool_steps = min(available_primitive_steps, requested_steps)
            if step.execution_budget.max_action_steps != tool_steps:
                budget = replace(
                    step.execution_budget,
                    max_action_steps=tool_steps,
                    max_wam_calls=tool_steps // 28)
                step = replace(step, execution_budget=budget)
            if reset_arm is not None:
                from awam.execution.posture import reset_target
                current = np.asarray(wrapper.get_obs()['joint_action']['vector'],dtype=np.float32)
                target = reset_target(current,episode_start_joint_action,arm=reset_arm)
                primitive_env._reset_lane_override = (reset_arm,np.linspace(current,target,29,dtype=np.float32)[1:],0)
            executor = PrimitiveWAMExecutor(
                policy, execute_prefix_steps=28,
                condition_resolver=lambda _step: planned.condition,
                chunk_observer=lambda call_index: observe_chunk(planned, call_index))
            captured_record = (primitive_recorder.begin(wrapper, instruction=planned.condition,
                               planner_output=_released_condition_rows([planned])[0])
                               if primitive_recorder is not None else None)
            primitive_env.begin_capture()
            try:
                native = executor.execute(primitive_env, step, timeout_s=900)
            except Exception as error:
                if primitive_recorder is not None:
                    primitive_recorder.finish(captured_record, wrapper, actions=primitive_env.actions,
                                              outcome={"error": f"{type(error).__name__}: {error}"})
                raise
            if primitive_recorder is not None:
                primitive_recorder.finish(captured_record, wrapper, actions=primitive_env.actions,
                                          outcome=asdict(native))
            # Agent-visible execution evidence must not contain simulator-private
            # contact or object-pose truth.
            summary = primitive_env.motion_summary()
            native_result = asdict(native)
            # The executor can prove only that its bounded chunk was dispatched.
            dispatch_completed = (
                native_result["failure_reason"] is None and
                native.executed_action_steps > 0 and
                native.executed_action_steps % 28 == 0)
            primitive_completion = "unverified" if dispatch_completed else "failed"
            native_result["success"] = None if dispatch_completed else False
            outcome = ObservedPrimitiveOutcome(
                **native_result, robot_motion_summary=summary,
                dispatch_completed=dispatch_completed,
                primitive_completion=primitive_completion,
                completion_evidence=None,
                tool_budget_exhausted=False)
            record_execution(outcome, record, planned)
            return outcome

        def move_arms_to(target: np.ndarray, *, schema: str,
                         target_name: str):
            from awam.execution.posture import posture_reached
            current = np.asarray(wrapper.get_obs()["joint_action"]["vector"], dtype=np.float32).copy()
            if posture_reached(current, target):
                return {"schema": schema, "success": True,
                        "executed_action_steps": 0, "already_at_target": True,
                        "scene_reset": False, "target": target_name}
            remaining = max(
                0, int(wrapper.env.step_lim) - int(wrapper.env.take_action_cnt))
            if remaining < 28:
                return {
                    "schema": schema, "success": False,
                    "failure_reason": "episode_budget_exhausted",
                    "executed_action_steps": 0,
                }
            current = np.asarray(
                wrapper.get_obs()["joint_action"]["vector"],
                dtype=np.float32,
            ).copy()
            primitive_env.begin_capture()
            for alpha in np.linspace(1.0 / 28.0, 1.0, 28, dtype=np.float32):
                primitive_env.take_action(
                    current + alpha * (target - current), action_type="qpos")
            confirmed = posture_reached(wrapper.get_obs()["joint_action"]["vector"], target)
            return {
                "schema": schema, "success": confirmed,
                "executed_action_steps": 28,
                "scene_reset": False, "target": target_name,
                **({"failure_reason": "posture_target_not_reached"} if not confirmed else {}),
                "robot_motion_summary": primitive_env.motion_summary(),
            }

        def recover_arms():
            """Return to the current Primitive's first posture without replay."""
            if last_primitive_start_joint_action is None:
                return {
                    "schema": "awam-current-primitive-recover/v2",
                    "success": False,
                    "failure_reason": "no_primitive_start_posture",
                    "executed_action_steps": 0,
                }
            result = move_arms_to(
                last_primitive_start_joint_action.copy(),
                schema="awam-current-primitive-recover/v2",
                target_name="current_primitive_initial_joint_posture",
            )
            simulator_verifier.reset_stability()
            return result

        def reset_arms(arm="both", lift_arms=()):
            if lift_arms:
                return {"executed_rows": 0, "error": "Reset lift is unavailable on this backend"}
            """Return home and restore the episode-start open grippers."""
            nonlocal active_temporal_condition
            nonlocal primitive_start_images, primitive_start_observables
            nonlocal last_primitive_start_joint_action
            target = np.asarray(wrapper.get_obs()["joint_action"]["vector"], dtype=np.float32).copy()
            selected = slice(0,7) if arm == "left" else slice(7,14) if arm == "right" else slice(0,14)
            target[selected] = episode_start_joint_action[selected]
            for side, index in (("left",6),("right",13)):
                if arm in (side,"both"):
                    target[index] = 1.0
            result = move_arms_to(
                target,
                schema="awam-arm-reset/v2",
                target_name="episode_start_joint_posture",
            )
            if result.get("success") is True or result.get("executed_action_steps", 0) > 0:
                active_temporal_condition = None
                primitive_start_images = {}
                primitive_start_observables = None
                last_primitive_start_joint_action = None
            simulator_verifier.reset_stability()
            return result

        def observe_scene():
            target = np.asarray(wrapper.get_obs()["joint_action"]["vector"], dtype=np.float32).copy()
            samples = []
            for _ in range(min(28, max(0, int(wrapper.env.step_lim) - int(wrapper.env.take_action_cnt)))):
                primitive_env.take_action(target.copy(), action_type="qpos")
                raw = wrapper.get_obs()
                samples.append({"step":int(wrapper.env.take_action_cnt), "png":_png(raw["observation"]["head_camera"]["rgb"])})
            return {"observed_steps":len(samples), "samples":samples}

        initial_review_images = save_review_views("initial")
        initial_mosaic_path = save_mosaic("initial_mosaic.png")
        task_instruction, task_instruction_source = _resolve_task_instruction(
            args.task, wrapper.env.get_instruction())
        # RPent owns the bootstrap prompt and obtains synchronized images through
        # view_env_state(step=0); do not inject a parallel AWAM multimodal prompt.
        context_audit_start = len(getattr(qwen, "context_audits", ()))
        planner_max_turns = None
        evaluation = evaluate_episode(
            model=qwen, steps=steps, execute_primitive=execute,
            task_success=lambda: bool(wrapper.env.check_success()),
            evaluation_stopped=lambda: (
                int(wrapper.env.step_lim) - int(wrapper.env.take_action_cnt) < 28),
            recover_arms=recover_arms,
            reset_arms=reset_arms,
            observe_scene=observe_scene,
            capture_state=snapshot, output_dir=output / "loop",
            # The environment success boundary and simulator-step budget
            # are the only episode limits. Rejected/text-only corrections
            # must not consume an independent request quota.
            task_instruction=task_instruction,
            max_turns=planner_max_turns,
            task=args.task,
            benchmark=args.benchmark,
            layered_memory=layered_memory,
            memory_enabled=args.memory_mode == "enabled",
            seed=args.reset_seed,
            task_config="demo_clean",
            checkpoint_identity=canonical_hash(deployment_identity),
            capture_primitive_facts=simulator_verifier.capture,
            evaluate_primitive_completion=simulator_verifier.evaluate,
            post_episode_memory=post_episode_memory)
        execution_video = primitive_env.close_video()
        states_path = output / "loop" / "states" / "states.json"
        tool_trace = []
        if states_path.is_file():
            recorded = json.loads(states_path.read_text())
            tool_trace = [{"step_idx": row.get("step_idx"),
                           "command": row.get("command") or {},
                           "result": row.get("result") or {}}
                          for row in recorded.get("steps", [])]
        native_task_success = bool(wrapper.env.check_success())
        planner_context_audits = list(
            getattr(qwen, "context_audits", ())[context_audit_start:])
        log.update({"status": ("ERROR" if evaluation.error else
                               "PASS" if evaluation.success else "FAIL"),
                    "error": evaluation.error,
                    "native_task_success": native_task_success,
                    "native_stage_eval_score": (
                        float(wrapper.env.stage_eval_score)
                        if args.benchmark == "bicoord" else None),
                    "successful_trajectory_length": (
                        int(wrapper.env.take_action_cnt)
                        if args.benchmark == "bicoord" and native_task_success else None),
                    "simulator_steps": int(wrapper.env.take_action_cnt),
                    "expert_action_rows": expert_action_rows,
                    "expert_primitive_count": expert_primitive_count,
                    "expert_source_member": (project_path(expert_source_path)
                                             if expert_source_path else None),
                    "expert_source_sha256": (file_sha256(expert_source_path)
                                             if expert_source_path else None),
                    "native_simulator_step_limit": native_step_limit,
                    "simulator_step_budget": wrapper.env.step_lim,
                    "simulator_complete_chunk_capacity": (
                        int(wrapper.env.step_lim) // 28 * 28),
                    "episode_budget_policy": (
                        "official_native_step_limit" if args.official_test_case is not None else
                        "explicit_user_max_steps_override" if args.max_steps is not None else
                        "expert_action_rows_times_multiplier_chunk_aligned"),
                    "episode_budget_multiplier": (
                        None if args.max_steps is not None or args.official_test_case is not None else
                        args.episode_budget_multiplier),
                    "episode_budget_repair_allowance": None,
                    "requested_max_steps": args.max_steps,
                    "episode_budget_benchmark": args.benchmark,
                    "episode_budget_source": (
                        "simulator.step_lim" if args.official_test_case is not None else
                        "explicit_user_max_steps" if args.max_steps is not None
                        else project_path(task_bindings_manifest)),
                    "episode_budget_source_sha256": (
                        None if args.max_steps is not None or args.official_test_case is not None
                        else file_sha256(task_bindings_manifest)),
                    "official_benchmark_step_limit": official_step_limit,
                    "official_benchmark_step_limit_source": project_path(
                        official_step_limit_source),
                    "official_benchmark_step_limit_source_sha256": file_sha256(
                        official_step_limit_source),
                    "camera_layout_id": THREE_CAMERA_LAYOUT_ID,
                    "review_media_contract": "complete_images_and_video/v1",
                    "record_execution_video": args.record_video,
                    "execution_video": execution_video,
                    "initial_images": {
                        "mosaic": initial_mosaic_path, **initial_review_images},
                    "task_instruction": task_instruction,
                    "task_instruction_source": task_instruction_source,
                    "planner_provider": (args.planner_provider),
                    "planner_model": (str(args.qwen)
                                       if args.planner_provider == "qwen-local"
                                       else args.planner_model),
                    "planner_device": (args.qwen_device
                                       if args.planner_provider == "qwen-local" else None),
                    "planner_loaded": args.agent_mode == "harnessvla",
                    "planner_qwen_context": (
                        "rpent_native_persistent_history"),
                    "planner_decision_protocol": (
                        "rpent_native_attention"),
                    "planner_required_decision_tool": (
                        "execute_primitive"),
                    "planner_max_turns": (
                        planner_max_turns),
                    "planner_turn_budget_policy": (
                        "no_independent_request_limit_step_budget_only/v1"),
                    "planner_camera_mode": ("head_left_right_wrist_views"),
                    "planner_image_names": [
                        "head_camera", "left_camera", "right_camera"],
                    "primitivewam_device": args.device,
                    "primitivewam_camera_mode": THREE_CAMERA_LAYOUT_ID,
                    "evaluation": asdict(evaluation),
                    "planner_context_audits": planner_context_audits,
                    "tool_trace": tool_trace,
                    "executions": executions,
                    "shadow_chunk_trace": shadow_chunk_trace,
                    "shadow_chunk_trace_contract": (
                        "evaluation_only_never_agent_input_or_control/v1"),
                    "agent_input": args.agent_input,
                    "agent_mode": args.agent_mode,
                    "binding": None,
                    "binding_sha256": None,
                    "checkpoint": project_path(args.checkpoint),
                    "checkpoint_sha256": file_sha256(args.checkpoint.resolve()),
                    "action_checkpoint": (project_path(args.action_checkpoint)
                                          if args.action_checkpoint else None),
                    "action_checkpoint_sha256": deployment_identity["action_checkpoint_sha256"],
                    "deployment_identity": deployment_identity,
                    "dataset_stats": project_path(args.stats),
                    "dataset_stats_sha256": file_sha256(args.stats.resolve()),
                    "normalization_mode": "z-score",
                    "render_mode": args.render_mode,
                    "reset_contract": {
                        "episode": args.episode, "seed": args.reset_seed,
                        "is_test": args.benchmark == "bicoord",
                        "eval_mode": args.benchmark == "bicoord",
                    },
                    "replay_manifest": (str(replay_manifest_path)
                                        if replay_manifest_path else None),
                    "replay_manifest_sha256": (file_sha256(replay_manifest_path)
                                               if replay_manifest_path else None),
                    "policy_seed": args.policy_seed,
                    "text_cache": project_path(args.text_cache),
                    "text_cache_hashes": text_cache_hashes,
                    "online_condition_hashes": online_condition_hashes,
                    "runtime_derived_conditions": runtime_derived_conditions,
                    "text_encoding_mode": (
                        "online_text_encoder" if args.text_encoding == "online"
                        else "bound_training_cache"),
                    "qwen": (project_path(args.qwen)
                             if args.planner_provider == "qwen-local" else None)})
        log.update({
            "memory_mode": args.memory_mode,
            "planner_memory": (project_path(args.planner_memory)
                              if args.memory_mode == "enabled" else None),
            "planner_memory_release_sha256": (file_sha256(
                args.planner_memory.resolve() / "release_manifest.json")
                                     if args.memory_mode == "enabled" else None),
            "condition_catalog": (project_path(args.condition_catalog)
                                  if args.condition_catalog else None),
            "condition_catalog_sha256": (file_sha256(args.condition_catalog)
                                         if args.condition_catalog else None),
            "memory_trace": str((output / "loop" / "states" /
                                  "memory_trace.json").resolve()),
        })
    except Exception as exc:
        log.update({"status": "ERROR", "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()})
    finally:
        if primitive_recorder is not None:
            try:
                primitive_recorder.close()
                log["primitive_records"] = project_path(primitive_recorder.root)
            except Exception as exc:
                log["primitive_record_finalization_error"] = f"{type(exc).__name__}: {exc}"
        if primitive_env is not None:
            execution_video = primitive_env.close_video()
            if execution_video is not None and not log.get("execution_video"):
                # Preserve partial execution footage for infrastructure errors;
                # its presence is evidence, never a task-success claim.
                log["execution_video"] = execution_video
        if wrapper is not None:
            wrapper.close()
        _write_run_manifest(manifest_path, log)
    print(json.dumps({key: log.get(key) for key in
                      ("status", "native_task_success", "simulator_steps", "error")},
                     ensure_ascii=False))
    return 0 if log["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
