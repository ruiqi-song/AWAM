"""Official WAM one-pass sampling and fixed-cache ActionDiT FPO++."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from awam.execution.executor import action_compute_view, configure_action_master
from awam.execution.codec import PROMPT
from awam.execution.physical_head import (
    CFM_CONTRACT,
    INFERENCE_MODE,
    capture_video_feature,
)

ACTION_SHAPE = (32, 14)
ACTION_CHECKPOINT_SCHEMA = "train-wam-action-delta/v1"
WORLD_CONDITION_CONTRACT = CFM_CONTRACT


@dataclass(frozen=True)
class FrozenCondition:
    context: torch.Tensor
    context_mask: torch.Tensor
    proprio: torch.Tensor
    video_kv_cache: tuple[dict[str, torch.Tensor] | None, ...]
    attention_masks: tuple[torch.Tensor, ...]
    video_seq_len: int
    identity: str
    frozen_revision: str


@dataclass(frozen=True)
class CFMProbes:
    """Independent, reusable estimator noise; unrelated to rollout initial noise."""

    sigma: torch.Tensor
    noise: torch.Tensor

    def validate(self) -> "CFMProbes":
        if self.sigma.ndim != 1 or not self.sigma.numel():
            raise ValueError("CFM sigma must be a nonempty [M] tensor")
        if self.noise.shape != (len(self.sigma), *ACTION_SHAPE):
            raise ValueError("CFM noise must be [M,32,14]")
        if not bool(torch.isfinite(self.noise).all()):
            raise ValueError("CFM noise must be finite")
        if not bool(
            torch.isfinite(self.sigma).all()
            & (self.sigma >= 0).all()
            & (self.sigma <= 1).all()
        ):
            raise ValueError("CFM sigma must be finite and in [0,1]")
        return self


@dataclass(frozen=True)
class ObservationCondition:
    image: torch.Tensor
    proprio: torch.Tensor
    context: torch.Tensor
    context_mask: torch.Tensor
    identity: str
    frozen_revision: str


@contextmanager
def _saved_tensors_on_cpu():
    """Offload saved activations without losing padded attention-bias strides."""

    def pack(tensor):
        # Collapse broadcast axes before copying; overlapping expanded storage
        # cannot be copied into. Keep padding, which CUDA attention requires.
        base = tensor.detach()[
            tuple(
                slice(0, 1) if size > 1 and stride == 0 else slice(None)
                for size, stride in zip(tensor.shape, tensor.stride())
            )
        ]
        host = torch.empty_strided(
            base.shape,
            base.stride(),
            dtype=tensor.dtype,
            device="cpu",
            pin_memory=tensor.is_cuda,
        )
        host.copy_(base)
        return tensor.device, tensor.shape, host

    def unpack(packed):
        device, shape, host = packed
        if device.type == "cpu":
            return host.expand(shape)
        restored = torch.empty_strided(
            host.shape, host.stride(), dtype=host.dtype, device=device
        )
        restored.copy_(host)
        return restored.expand(shape)

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield


class FPOActionPolicy:
    """Train ActionDiT only; world, text and image encoders remain frozen."""

    def __init__(
        self,
        native_policy: Any,
        *,
        base_identity: Mapping[str, Any] | None = None,
    ):
        if native_policy.action_infer_mode != INFERENCE_MODE:
            raise ValueError("FPO++ requires official one_pass_future_cache inference")
        self.native_policy = native_policy
        self.model = native_policy.model
        if (
            native_policy.action_horizon,
            self.model.action_expert.action_dim,
        ) != ACTION_SHAPE:
            raise ValueError("FPO action contract must be 32x14")
        self.base_identity = dict(base_identity or {})
        self._prompt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._frozen_revision = hashlib.sha256(
            json.dumps(
                {
                    "base_identity": self.base_identity,
                    "num_video_frames": native_policy._num_video_frames,
                    "sigma_shift": native_policy.sigma_shift,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()
        self.configure_trainable_scope()
        self._frozen_revision = hashlib.sha256(
            (WORLD_CONDITION_CONTRACT + ":" + self._frozen_revision).encode()
        ).hexdigest()
        configure_action_master(self.model)

    @property
    def device(self) -> torch.device:
        return torch.device(self.model.device)

    @property
    def frozen_revision(self) -> str:
        return self._frozen_revision

    def configure_trainable_scope(self) -> None:
        # eval() disables stochastic layers; it does not disable autograd.
        self.model.eval()
        self.model.requires_grad_(False)
        self.model.action_expert.requires_grad_(True)
        self.assert_trainable_scope()

    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        self.assert_trainable_scope()
        return list(self.model.action_expert.parameters())

    def assert_trainable_scope(self) -> None:
        expected = {id(value) for value in self.model.action_expert.parameters()}
        actual = {id(value) for value in self.model.parameters() if value.requires_grad}
        if not expected or expected != actual:
            raise RuntimeError("FPO trainable scope must be exactly action_expert")
        for name in ("video_expert", "text_encoder", "vae"):
            module = getattr(self.model, name, None)
            if isinstance(module, torch.nn.Module) and any(
                id(p) in expected for p in module.parameters()
            ):
                raise RuntimeError("Action parameters must not alias frozen " + name)
        if any(
            p.grad is not None for p in self.model.parameters() if id(p) not in expected
        ):
            raise RuntimeError("Frozen model received parameter gradients")

    @torch.no_grad()
    def prime_prompt_cache(self, instructions):
        for instruction in instructions:
            if instruction not in self._prompt_cache:
                context, mask = self.model.encode_prompt(
                    PROMPT.format(condition=instruction)
                )
                self._prompt_cache[instruction] = (
                    context.detach().cpu(),
                    mask.detach().cpu(),
                )

    @staticmethod
    def _tensor_digest(*values: torch.Tensor) -> str:
        digest = hashlib.sha256()
        for value in values:
            tensor = value.detach().contiguous().cpu()
            digest.update(str((tensor.shape, tensor.dtype)).encode())
            digest.update(tensor.view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    @torch.no_grad()
    def build_condition(
        self, observation: dict[str, Any], instruction: str
    ) -> ObservationCondition:
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("A complete current Primitive instruction is required")
        image = self.native_policy._build_robotwin_image_tensor(observation)
        state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError("Observation proprio must be finite [14]")
        proprio = self.native_policy._normalize_state(state)
        self.prime_prompt_cache((instruction,))
        context, context_mask = self._prompt_cache[instruction]
        return self.build_condition_tensors(image, proprio, context, context_mask)

    def _velocity_timestep(
        self, condition: FrozenCondition, action: torch.Tensor, timestep: torch.Tensor
    ) -> torch.Tensor:
        self.assert_trainable_scope()
        if condition.frozen_revision != self._frozen_revision:
            raise ValueError("Condition cache belongs to a different frozen policy")
        if action.ndim != 3 or action.shape[1:] != ACTION_SHAPE:
            raise ValueError("Noisy action must be [B,32,14]")
        batch = action.shape[0]
        if timestep.shape != (batch,):
            raise ValueError("Timestep must be [B]")
        if condition.context.device != self.device:
            raise ValueError(
                "Move condition to the policy device before computing velocity"
            )
        dtype = self.model.torch_dtype
        context = condition.context.to(dtype=dtype).expand(batch, -1, -1)
        context_mask = condition.context_mask.expand(batch, -1)
        cache = [
            (
                None
                if entry is None
                else {
                    key: value.to(dtype=dtype).expand(batch, *value.shape[1:])
                    for key, value in entry.items()
                }
            )
            for entry in condition.video_kv_cache
        ]
        with action_compute_view(self.model):
            pre = self.model.action_expert.pre_dit(
                action_tokens=action.to(device=self.device, dtype=dtype),
                timestep=timestep.to(device=self.device, dtype=dtype),
                context=context,
                context_mask=context_mask,
            )
            tokens = self.model.mot.forward_action_with_video_cache(
                action_tokens=pre["tokens"],
                action_freqs=pre["freqs"],
                action_t_mod=pre["t_mod"],
                action_context_payload={
                    "context": pre["context"],
                    "mask": pre["context_mask"],
                },
                video_kv_cache=cache,
                attention_mask=condition.attention_masks,
                video_seq_len=condition.video_seq_len,
            )
            return self.model.action_expert.post_dit(tokens, pre)

    def velocity(
        self,
        condition: FrozenCondition,
        noisy_action: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        return self._velocity_timestep(
            condition,
            noisy_action,
            sigma.float()
            * float(self.model.train_action_scheduler.num_train_timesteps),
        )

    def denormalize(self, action: torch.Tensor) -> np.ndarray:
        if action.shape != ACTION_SHAPE:
            raise ValueError("Action must be [32,14]")
        return np.asarray(
            self.native_policy._denormalize_action(action.detach())[0], dtype=np.float32
        )

    @staticmethod
    def make_probes(action: torch.Tensor, *, count: int, seed: int) -> CFMProbes:
        if action.shape != ACTION_SHAPE or count < 1:
            raise ValueError("CFM requires [32,14] action and positive count")
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        return CFMProbes(
            sigma=torch.rand(count, generator=generator, dtype=torch.float32),
            noise=torch.randn(
                count, *ACTION_SHAPE, generator=generator, dtype=torch.float32
            ),
        )

    @torch.no_grad()
    def prepare_learner(self, instructions):
        """Replay uses saved latents; retain only VideoDiT/ActionDiT on GPU."""
        self.prime_prompt_cache(instructions)
        for name in ("text_encoder", "vae"):
            module = getattr(self.model, name, None)
            if isinstance(module, torch.nn.Module):
                module.to("cpu")
        self.learner_only = True
        self.assert_trainable_scope()

    @torch.no_grad()
    def build_condition_tensors(self, input_image, proprio, context, context_mask):
        if (
            input_image.ndim != 4
            or input_image.shape[:2] != (1, 3)
            or proprio.shape != (1, 14)
            or context.ndim != 3
            or context.shape[0] != 1
            or context_mask.shape != context.shape[:2]
            or context_mask.dtype != torch.bool
            or any(
                not torch.isfinite(value).all()
                for value in (input_image, proprio, context)
            )
        ):
            raise ValueError(
                "Finite synchronized image/proprio/context tensors required"
            )
        identity = self._tensor_digest(input_image, proprio, context, context_mask)
        return ObservationCondition(
            input_image.detach().cpu(),
            proprio.detach().cpu(),
            context.detach().cpu(),
            context_mask.detach().cpu(),
            hashlib.sha256((self.frozen_revision + identity).encode()).hexdigest(),
            self.frozen_revision,
        )

    @torch.no_grad()
    def sample(self, condition, *, seed, num_inference_steps=None):
        if getattr(self, "learner_only", False):
            raise RuntimeError("Learner-only policy cannot collect rollouts")
        if condition.frozen_revision != self.frozen_revision:
            raise ValueError("Observation condition revision mismatch")
        steps = self.native_policy.num_inference_steps
        if num_inference_steps is not None and num_inference_steps != steps:
            raise ValueError("Sampling steps must match the native deployment")
        with capture_video_feature(self.model, capture_inputs=True) as captured:
            result = self.model.infer_action_one_pass_future_cache(
                prompt=None,
                input_image=condition.image.to(self.device),
                action_horizon=32,
                num_video_frames=self.native_policy._num_video_frames,
                proprio=condition.proprio.to(self.device),
                context=condition.context.to(self.device),
                context_mask=condition.context_mask.to(self.device),
                num_inference_steps=steps,
                seed=seed,
                rand_device=self.native_policy.rand_device,
                sigma_shift=self.native_policy.sigma_shift,
                tiled=self.native_policy.tiled,
            )
        self.last_rollout = captured.video_inputs
        self.last_world_feature = captured.feature.detach().float().cpu()
        action = result["action"].detach().float()
        if action.shape != ACTION_SHAPE or not torch.isfinite(action).all():
            raise ValueError("Native sample must be a finite [32,14] action")
        return action

    @torch.no_grad()
    def _world_inputs(self, condition, trace):
        """Replay the exact video input used by native one-pass sampling.

        Action probes vary; the video cache condition never changes between
        probes or updates. No generated future is resampled or re-noised.
        """
        if condition.frozen_revision != self.frozen_revision:
            raise ValueError("Video cache condition revision mismatch")
        inputs = trace["video_inputs"]
        dtype = self.model.torch_dtype
        latents = inputs["latents"].to(device=self.device, dtype=dtype)
        timestep = inputs["timestep"].to(device=self.device, dtype=dtype)
        if (
            latents.ndim != 5
            or latents.shape[0] != 1
            or timestep.shape != (1,)
            or not torch.isfinite(latents).all()
            or not torch.isfinite(timestep).all()
        ):
            raise ValueError("Finite native video cache inputs required")
        context = condition.context.to(self.device, dtype=dtype)
        mask = condition.context_mask.to(self.device)
        proprio = condition.proprio.to(self.device, dtype=dtype)
        context, mask = self.model._append_proprio_to_context(
            context=context, context_mask=mask, proprio=proprio
        )
        return latents, timestep, context, mask

    @torch.no_grad()
    def world_condition(self, condition, trace):
        latents, timestep, context, mask = self._world_inputs(condition, trace)
        dtype = self.model.torch_dtype
        proprio = condition.proprio.to(device=self.device, dtype=dtype)
        pre = self.model.video_expert.pre_dit(
            x=latents,
            timestep=timestep,
            context=context,
            context_mask=mask,
            action=None,
            fuse_vae_embedding_in_latents=bool(
                getattr(self.model.video_expert, "fuse_vae_embedding_in_latents", False)
            ),
        )
        sequence = pre["tokens"].shape[1]
        per_frame = int(pre["meta"]["tokens_per_frame"])
        video_mask = self.model._build_video_attention_mask(
            video_seq_len=sequence, video_tokens_per_frame=per_frame, device=self.device
        )
        cache = self.model.mot.prefill_video_cache(
            video_tokens=pre["tokens"],
            video_freqs=pre["freqs"],
            video_t_mod=pre["t_mod"],
            video_context_payload={
                "context": pre["context"],
                "mask": pre["context_mask"],
            },
            video_attention_mask=video_mask,
        )
        masks = self.model._build_mot_attention_masks(
            video_seq_len=sequence,
            action_seq_len=32,
            video_tokens_per_frame=per_frame,
            device=self.device,
        )
        return FrozenCondition(
            context.detach(),
            mask.detach(),
            proprio.detach(),
            tuple(cache),
            tuple(masks),
            sequence,
            condition.identity,
            self.frozen_revision,
        )

    def save_action_checkpoint(
        self, path: str | Path, metadata: Mapping[str, Any] | None = None
    ) -> None:
        self.assert_trainable_scope()
        required = {"checkpoint_sha256", "dataset_stats_sha256"}
        if not required <= self.base_identity.keys():
            raise ValueError(
                "Action checkpoint requires base model and normalization hashes"
            )
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": ACTION_CHECKPOINT_SCHEMA,
            "action_state_dict": {
                key: value.detach().cpu().clone()
                for key, value in self.model.action_expert.state_dict().items()
            },
            "base_identity": self.base_identity,
            "sampling": {
                "seed_policy": "per_invocation",
                "num_inference_steps": self.native_policy.num_inference_steps,
                "sigma_shift": self.native_policy.sigma_shift,
                "action_shape": list(ACTION_SHAPE),
                "inference_mode": INFERENCE_MODE,
                "cfm_world_condition": WORLD_CONDITION_CONTRACT,
                "fp32_action_master": True,
            },
            "metadata": dict(metadata or {}),
        }
        temporary = destination.with_name(destination.name + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(destination)

    def load_action_checkpoint(self, path):
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        sampling = data.get("sampling", {})
        if (
            data.get("schema") != ACTION_CHECKPOINT_SCHEMA
            or sampling.get("inference_mode") != INFERENCE_MODE
            or sampling.get("cfm_world_condition") != WORLD_CONDITION_CONTRACT
            or data.get("base_identity") != self.base_identity
        ):
            raise ValueError("One-pass FPO checkpoint/base/CFM condition mismatch")
        state = data.get("action_state_dict")
        expected = self.model.action_expert.state_dict()
        if (
            not isinstance(state, dict)
            or set(state) != set(expected)
            or any(
                not isinstance(state[k], torch.Tensor)
                or state[k].shape != expected[k].shape
                or not torch.isfinite(state[k]).all()
                for k in expected
            )
        ):
            raise ValueError(
                "One-pass FPO action architecture or finite-state mismatch"
            )
        if (
            sampling.get("action_shape") != list(ACTION_SHAPE)
            or sampling.get("seed_policy") != "per_invocation"
            or sampling.get("num_inference_steps")
            != self.native_policy.num_inference_steps
            or sampling.get("sigma_shift") != self.native_policy.sigma_shift
            or sampling.get("fp32_action_master") is not True
        ):
            raise ValueError("One-pass FPO checkpoint sampling contract mismatch")
        self.model.action_expert.float()
        self.model.action_expert.load_state_dict(state, strict=True)
        self.configure_trainable_scope()
        return data.get("metadata", {})


class NativeFPO:
    def __init__(self, policy, mc_samples=2):
        if mc_samples < 1:
            raise ValueError("Positive probe count required")
        self.policy, self.mc_samples = policy, mc_samples

    @torch.no_grad()
    def sample(self, condition, *, seed):
        action = self.policy.sample(condition, seed=seed)
        trace = {
            "action": action.cpu(),
            "probes": self.policy.make_probes(
                action, count=self.mc_samples, seed=seed + 2000003
            ),
            "video_inputs": self.policy.last_rollout,
            "sampling_seed": int(seed),
            "cfm_world_condition": WORLD_CONDITION_CONTRACT,
        }
        trace["world_feature"] = self.policy.last_world_feature
        trace["old_terms"] = self.recompute(condition, trace).detach().cpu()
        return action, trace

    def recompute(self, condition, trace):
        return torch.stack(list(self.iter_recompute(condition, trace)))

    def iter_recompute(self, condition, trace):
        """Yield action probes against one shared frozen native video cache."""
        probes = trace["probes"].validate()
        action = trace["action"].to(self.policy.device, dtype=torch.float32)
        if action.shape != ACTION_SHAPE or not torch.isfinite(action).all():
            raise ValueError("CFM target must be a finite [32,14] action")
        mask = trace.get("valid_rows", torch.ones(32, dtype=torch.bool)).to(
            self.policy.device
        )
        if mask.shape != (32,) or mask.dtype != torch.bool or not bool(mask.any()):
            raise ValueError("Nonempty valid action-row mask required")
        if trace.get("cfm_world_condition") != WORLD_CONDITION_CONTRACT:
            raise ValueError("Official one-pass cache condition required")
        world = self.policy.world_condition(condition, trace)
        for sigma, noise in zip(probes.sigma, probes.noise):
            noisy = (1 - sigma.to(action)) * action + sigma.to(action) * noise.to(
                action
            )
            offload = (
                _saved_tensors_on_cpu()
                if torch.is_grad_enabled() and action.device.type == "cuda"
                else nullcontext()
            )
            with offload:
                predicted = self.policy.velocity(
                    world, noisy[None], sigma.reshape(1).to(action.device)
                )
            weight = self.policy.model.train_action_scheduler.training_weight(
                sigma.to(action.device)
                * self.policy.model.train_action_scheduler.num_train_timesteps
            )
            yield (predicted[0].float() - (noise.to(action) - action)).square().mean(
                -1
            )[mask].sum() * weight
            del noisy, predicted, weight

    @torch.no_grad()
    def validate_native_cfm(self, condition, trace, *, atol=0.02, rtol=0.01):
        """Compare learner velocity with the unchanged native cached-action helper."""
        world = self.policy.world_condition(condition, trace)
        device, model = self.policy.device, self.policy.model
        sigma = trace["probes"].sigma[0].to(device)
        action = trace["action"].to(device)
        noise = trace["probes"].noise[0].to(device)
        noisy = ((1 - sigma) * action + sigma * noise)[None]
        native = model._predict_action_noise_with_cache(
            latents_action=noisy.to(model.torch_dtype),
            timestep_action=(sigma * model.train_action_scheduler.num_train_timesteps)
            .reshape(1)
            .to(model.torch_dtype),
            context=world.context,
            context_mask=world.context_mask,
            video_kv_cache=list(world.video_kv_cache),
            attention_mask=list(world.attention_masks),
            video_seq_len=world.video_seq_len,
        )
        cached = self.policy.velocity(world, noisy, sigma.reshape(1))
        error = float((native.float() - cached.float()).abs().max())
        if not torch.allclose(native.float(), cached.float(), atol=atol, rtol=rtol):
            raise ValueError(f"Cached/native CFM velocity mismatch: {error}")
        return dict(
            status="PASS_NATIVE_CFM_FORWARD",
            max_abs_error=error,
            atol=atol,
            rtol=rtol,
            contract=WORLD_CONDITION_CONTRACT,
        )
