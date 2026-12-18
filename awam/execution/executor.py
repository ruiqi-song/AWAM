"""Fail-closed PrimitiveWAM execution boundary for HarnessWAM.

This module deliberately wraps only WAM's frozen native inference call.
It does not import any legacy AWAM planner, candidate ranker, or action tool.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import sys
import types
import time
from typing import Any, Callable, Protocol
import json

import numpy as np

from awam.contracts.common import ContractError, canonical_hash, file_sha256, require
from awam.execution.observation import validate_native_observation, primitive_image_tensor, robodojo_image_tensor
from awam.execution.request import PrimitiveWAMModelRequest, V8_RENDERER_CONTRACT
from awam.execution.physical_head import INFERENCE_MODE


class PrimitiveWAMPolicy(Protocol):
    def _infer_action_chunk(self, observation: dict[str, Any], instruction: str) -> np.ndarray: ...


def deployment_sim_task(checkpoint: Path) -> str:
    """Select the inference architecture from the checkpoint's train lineage.

    Dense and sparse checkpoints can share key names but have incompatible
    attention tensor shapes. Bind the architecture to recorded training metadata.
    """
    checkpoint = Path(checkpoint).resolve()
    run_root = checkpoint.parents[2]
    resolved = run_root / "resolved_config.json"
    config_yaml = run_root / "config.yaml"
    if resolved.is_file():
        payload = json.loads(resolved.read_text())
        native = str(payload.get("base", {}).get("native_task_config", ""))
    elif config_yaml.is_file():
        # The native SFT trainer writes its fully resolved OmegaConf payload as
        # config.yaml rather than the older AWAM resolved_config.json.  Bind the
        # architecture only when the identifying WAM surface is explicit.
        import yaml
        payload = yaml.safe_load(config_yaml.read_text())
        model = payload.get("model", {})
        require(model.get("_target_") in {
                    "wam.runtime.create_wam",
                    "train_wam.training.physical_head.create_joint_wam"},
                f"unsupported PrimitiveWAM model factory in {config_yaml}")
        require(model.get("action_dit_config", {}).get("action_dim") == 14,
                f"unsupported PrimitiveWAM action architecture in {config_yaml}")
        native = "robotwin_wam_3cam_384_1e-4.yaml"
    else:
        require(False, "PrimitiveWAM resolved training config is missing: "
                f"{resolved} or {config_yaml}")
    name = Path(native).name
    if name == "robotwin_uncond_3cam_384_1e-4.yaml":
        return "robotwin_fastwam_3cam_384_1e-4"
    if name == "robotwin_wam_3cam_384_1e-4.yaml":
        return "robotwin_wam_3cam_384_1e-4"
    raise ContractError(f"unsupported PrimitiveWAM training architecture: {native!r}")


class PrimitiveEnvironment(Protocol):
    def get_obs(self) -> dict[str, Any]: ...
    def take_action(self, action: np.ndarray, action_type: str = "qpos") -> None: ...


@dataclass(frozen=True)
class PrimitiveWAMDeployment:
    checkpoint: Path
    dataset_stats: Path
    model_base: Path
    device: str = "cuda:0"
    seed: int = 0
    action_horizon: int = 32
    execute_prefix_steps: int = 28
    action_dim: int = 14
    inference_steps: int = 10
    normalization_mode: str = "z-score"
    action_checkpoint: Path | None = None
    deployment_config: Path | None = None

    def validate(self) -> "PrimitiveWAMDeployment":
        for name in ("checkpoint", "dataset_stats"):
            require(getattr(self, name).is_file(), f"PrimitiveWAM {name} is missing")
        if self.action_checkpoint is not None:
            require(self.action_checkpoint.is_file(), "PrimitiveWAM action_checkpoint is missing")
        require((self.model_base / "Wan2.2-TI2V-5B").exists(), "Wan model is missing")
        require((self.model_base / "Wan2.1-T2V-1.3B").exists(), "tokenizer model is missing")
        require(self.normalization_mode == "z-score",
                "PrimitiveWAM deployment must use official WAM z-score normalization")
        try:
            statistics = json.loads(self.dataset_stats.read_text(encoding="utf-8"))
            for group in ("action", "state"):
                values = statistics[group]["default"]
                mean = np.asarray(values["global_mean"], dtype=np.float64)
                std = np.asarray(values["global_std"], dtype=np.float64)
                require(mean.shape == (14,) and std.shape == (14,),
                        f"{group} z-score statistics must be 14-D")
                require(np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all(),
                        f"{group} z-score statistics must be finite with std > 0")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ContractError("invalid WAM z-score dataset statistics") from error
        require(self.action_horizon == 32 and self.action_dim == 14,
                "frozen PrimitiveWAM codec must be 32x14")
        require(1 <= self.execute_prefix_steps <= self.action_horizon,
                "execute prefix must be within the generated action horizon")
        return self

    def identity(self) -> dict[str, Any]:
        self.validate()
        portable = None
        if self.deployment_config is not None:
            from awam.execution.deployment import read_deployment_config
            portable = read_deployment_config(self.deployment_config, self.checkpoint,
                                              self.dataset_stats)
        inference_mode = (portable['inference_mode'] if portable else
                          INFERENCE_MODE)
        return {
            "checkpoint": str(self.checkpoint.resolve()),
            "checkpoint_sha256": file_sha256(self.checkpoint),
            "dataset_stats": str(self.dataset_stats.resolve()),
            "dataset_stats_sha256": file_sha256(self.dataset_stats),
            "normalization_mode": self.normalization_mode,
            "image_preprocessing": ("robodojo-native-antialias/v1" if portable and
                                    portable['camera_codec'] == 'robodojo-native-antialias/v1'
                                    else "primitive-training-float-bilinear/v1"),
            "action_shape": [self.action_horizon, self.action_dim],
            "execute_prefix_steps": self.execute_prefix_steps,
            "camera_codec": (portable['camera_codec'] if portable else
                             "robotwin-head320x256-plus-left-right160x128/v1"),
            "sim_task": (portable['sim_task'] if portable else deployment_sim_task(self.checkpoint)),
            "deployment_config_sha256": (file_sha256(self.deployment_config)
                                         if self.deployment_config else None),
            "proprio_dim": 14,
            "inference_mode": inference_mode,
            "policy_seed": self.seed,
            "inference_steps": self.inference_steps,
            "action_checkpoint": (str(self.action_checkpoint.resolve())
                                  if self.action_checkpoint is not None else None),
            "action_checkpoint_sha256": (file_sha256(self.action_checkpoint)
                                         if self.action_checkpoint is not None else None),
        }


@dataclass(frozen=True)
class ActionChunkEvidence:
    wam_call_index: int
    request_id: str
    generated_chunk_id: str
    generated_shape: tuple[int, int]
    executed_action_ids: tuple[str, ...]
    final_images: dict[str, str] | None = None


@dataclass(frozen=True)
class PrimitiveExecutionOutcome:
    outcome_id: str
    step_id: str
    success: bool
    failure_reason: str | None
    wam_calls: int
    executed_action_steps: int
    termination_stable_steps: int
    chunks: tuple[ActionChunkEvidence, ...]

    @property
    def action_ids(self) -> tuple[str, ...]:
        return tuple(action for chunk in self.chunks for action in chunk.executed_action_ids)




@contextmanager
def action_compute_view(model):
    """Use native parameter dtypes without losing the FP32 optimizer masters."""
    from torch.nn.utils.stateless import _reparametrize_module

    parameters = {name: value.to(dtype=model.torch_dtype)
                  for name, value in model.action_expert.named_parameters()}
    # Cast tensors retain autograd edges to masters. The context restores the
    # original Parameters even on errors; no backbone operation is replaced.
    with _reparametrize_module(model.action_expert, parameters, tie_weights=True):
        yield


def configure_action_master(model):
    """Preserve official BF16 action math with FP32 optimizer parameters.

    Autocasting a FP32 LayerNorm changes native inference numerics. A temporary
    native-dtype parameter view instead preserves the existing operations.
    Video/VAE/text computations are untouched.
    """
    model.action_expert.float()
    original = model._predict_action_noise_with_cache
    if getattr(original, "_awam_action_master", False):
        return

    def predict(*args, **kwargs):
        with action_compute_view(model):
            return original(*args, **kwargs)

    predict._awam_action_master = True
    model._predict_action_noise_with_cache = predict


def _load_action_delta(policy: Any, config: PrimitiveWAMDeployment,
                       identity: dict[str, Any]) -> None:
    """Apply the portable action-only state without importing a training package."""
    if config.action_checkpoint is None:
        return
    import torch

    payload = torch.load(config.action_checkpoint, map_location="cpu", weights_only=True)
    require(isinstance(payload, dict) and payload.get("schema") == "train-wam-action-delta/v1",
            "unsupported PrimitiveWAM action checkpoint schema")
    base = payload.get("base_identity", {})
    for key in ("checkpoint_sha256", "dataset_stats_sha256"):
        require(base.get(key) == identity[key], f"action checkpoint {key} differs from deployment")
    sampling = payload.get("sampling", {})
    from awam.execution.physical_head import CFM_CONTRACT, INFERENCE_MODE
    require(sampling.get('inference_mode') == identity['inference_mode']
            == policy.action_infer_mode == INFERENCE_MODE,
            'action checkpoint inference mode differs from official WAM')
    require(sampling.get('cfm_world_condition') == CFM_CONTRACT
            and sampling.get('seed_policy') == 'per_invocation'
            and sampling.get('fp32_action_master') is True,
            'FPO++ checkpoint requires the official cached-condition contract')
    require(sampling.get("action_shape") == [config.action_horizon, config.action_dim],
            "action checkpoint action shape differs from deployment")
    require(sampling.get("num_inference_steps") == config.inference_steps,
            "action checkpoint inference steps differ from deployment")
    require(sampling.get("sigma_shift") == policy.sigma_shift,
            "action checkpoint sigma shift differs from deployment")
    state = payload.get("action_state_dict")
    require(isinstance(state, dict) and bool(state), "action checkpoint state is missing")
    require(all(isinstance(value, torch.Tensor) and bool(torch.isfinite(value).all())
                for value in state.values()), "action checkpoint state must contain finite tensors")
    try:
        policy.model.action_expert.float()
        policy.model.action_expert.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ContractError("action checkpoint architecture differs from ActionDiT") from error
    configure_action_master(policy.model)


def load_native_policy(config: PrimitiveWAMDeployment) -> PrimitiveWAMPolicy:
    """Load the released PrimitiveWAM without enabling WAM's legacy AWAM hooks."""
    identity = config.identity()
    root = Path(__file__).resolve().parents[2] / "train_wam/model"
    for path in (root, root / "src", root / "experiments/robotwin"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    get_model = import_module(
        "experiments.robotwin.wam_policy.deploy_policy"
    ).get_model
    policy = get_model({
        "ckpt_setting": str(config.checkpoint.resolve()),
        "dataset_stats_path": str(config.dataset_stats.resolve()),
        "device": config.device,
        "mixed_precision": "bf16",
        "sim_cfg_name": "sim_robotwin.yaml",
        "sim_task": identity['sim_task'],
        "action_horizon": config.action_horizon,
        "replan_steps": config.execute_prefix_steps,
        "num_inference_steps": config.inference_steps,
        "seed": config.seed,
        "timing_enabled": True,
        "action_infer_mode": identity['inference_mode'],
        "model_id": str((config.model_base / "Wan2.2-TI2V-5B").resolve()),
        "tokenizer_model_id": str((config.model_base / "Wan2.1-T2V-1.3B").resolve()),
        "redirect_common_files": False,
        "awam_initial_reranking": False,
    })
    if config.deployment_config is not None:
        import torch
        # Native loading is permissive; portable deployments must cover every
        # action-producing parameter, regardless of the original run directory.
        saved = torch.load(config.checkpoint, map_location='cpu', weights_only=True, mmap=True)
        for name in ('mot', 'proprio_encoder'):
            module = getattr(policy.model, name)
            module.load_state_dict(saved[name], strict=True)
        del saved
    # Every Primitive checkpoint uses the training float/Tensor resize codec,
    # including ordinary deployments without a portable descriptor.
    image_tensor = (robodojo_image_tensor if identity.get('camera_codec') == 'robodojo-native-antialias/v1'
                    else primitive_image_tensor)
    policy._build_robotwin_image_tensor = types.MethodType(
        lambda obj, obs: image_tensor(obs, device=obj.model.device,
                                               dtype=obj.model.torch_dtype), policy)
    modes = {
        normalizer.mode
        for group in policy.processor.normalizer.normalizers.values()
        for normalizer in group.values()
    }
    require(modes == {config.normalization_mode},
            f"WAM processor normalization drift: {sorted(modes)}")
    _load_action_delta(policy, config, identity)
    policy.deployment_identity = identity
    return policy


class PrimitiveWAMExecutor:
    def __init__(self, policy: PrimitiveWAMPolicy, *,
                 chunk_observer: Callable[[int], dict[str, str]] | None = None,
                 execute_prefix_steps: int = 28,
                 condition_resolver: Callable[[Any], str] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        require(execute_prefix_steps == 28,
                "AWAM executes one complete 28-row prefix per Planner tool call")
        self._policy = policy
        self._chunk_observer = chunk_observer
        self._execute_prefix_steps = execute_prefix_steps
        self._condition_resolver = condition_resolver
        self._clock = clock

    def infer(self, observation: dict[str, Any], step: Any,
              *, wam_call_index: int = 0) -> tuple[PrimitiveWAMModelRequest, np.ndarray]:
        step.validate()
        proprio = validate_native_observation(observation)
        require(self._condition_resolver is not None,
                "v10 deployment requires an exact released condition resolver")
        condition = self._condition_resolver(step)
        require(isinstance(condition, str) and bool(condition.strip()),
                "released PrimitiveWAM condition must be non-empty")
        request = PrimitiveWAMModelRequest(
            observation=observation["observation"], proprioception=proprio,
            condition=condition, renderer_contract=getattr(
                step, "template_contract", V8_RENDERER_CONTRACT),
            step_hash=canonical_hash({"step_id": step.step_id,
                                      "condition": condition})).validate()
        chunk = np.asarray(
            self._policy._infer_action_chunk(observation, request.condition), dtype=np.float32
        )
        if chunk.shape != (32, 14) or not np.isfinite(chunk).all():
            raise ContractError(f"PrimitiveWAM output must be finite [32,14], got {chunk.shape}")
        return request, chunk

    def execute_reviewed(self, env: PrimitiveEnvironment, step: Any, candidate: dict,
                         *, timeout_s: float) -> PrimitiveExecutionOutcome:
        """Execute one approved cached candidate through the normal prefix path."""
        from awam.execution.physical_review import ReviewedCandidatePolicy
        cached = PrimitiveWAMExecutor(ReviewedCandidatePolicy(candidate),
            chunk_observer=self._chunk_observer, execute_prefix_steps=self._execute_prefix_steps,
            condition_resolver=self._condition_resolver, clock=self._clock)
        return cached.execute(env, step, timeout_s=timeout_s)

    def execute(self, env: PrimitiveEnvironment, step: Any,
                *, timeout_s: float) -> PrimitiveExecutionOutcome:
        step.validate()
        require(timeout_s > 0, "PrimitiveWAM timeout must be positive")
        require(step.execution_budget.max_action_steps >= self._execute_prefix_steps,
                "PrimitiveWAM budget must permit one complete action prefix")
        started = self._clock()
        chunks: list[ActionChunkEvidence] = []
        executed = 0
        stable = 0
        success = False
        failure: str | None = None

        for call_index in range(1):
            if self._clock() - started >= timeout_s:
                failure = "wam_timeout"
                break
            request, chunk = self.infer(env.get_obs(), step, wam_call_index=call_index)
            request_id = canonical_hash({"step": step.step_id, "call": call_index,
                                         "request": request})
            chunk_id = canonical_hash({"request_id": request_id, "action": chunk})
            action_ids: list[str] = []
            remaining = step.execution_budget.max_action_steps - executed
            submitted_rows = min(self._execute_prefix_steps, max(0, remaining))
            for row_index, row in enumerate(chunk[:submitted_rows]):
                if self._clock() - started >= timeout_s:
                    failure = "wam_timeout"
                    break
                action_id = canonical_hash({"chunk_id": chunk_id, "row": row_index,
                                            "action": row})
                env.take_action(row, action_type="qpos")
                action_ids.append(action_id)
                executed += 1
            chunks.append(ActionChunkEvidence(
                wam_call_index=call_index, request_id=request_id,
                generated_chunk_id=chunk_id, generated_shape=tuple(chunk.shape),
                executed_action_ids=tuple(action_ids),
                final_images=(self._chunk_observer(call_index)
                              if getattr(self, "_chunk_observer", None) is not None
                              else None),
            ))
            if success or failure is not None or executed >= step.execution_budget.max_action_steps:
                break

        # This result records dispatch only. Native environment termination and
        # evaluator-private physical facts retain their independent authority.
        if failure is None and executed == self._execute_prefix_steps:
            success = True

        if not success and failure is None:
            failure = "primitive_budget_exhausted"
        body = {
            "step_id": step.step_id, "success": success, "failure_reason": failure,
            "wam_calls": len(chunks), "executed_action_steps": executed,
            "termination_stable_steps": stable, "chunks": chunks,
        }
        return PrimitiveExecutionOutcome(outcome_id=canonical_hash(body), **body)
