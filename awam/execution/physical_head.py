"""Shared Physical Head architecture and explicitly masked supervision.

Predictions describe an imagined outcome; they are never execution evidence.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

LABELS = (
    "success",
    "intermediate",
    "failure",
    "forbidden_collision",
    "interaction_formed",
)
INPUT_CONTRACT = "shared-video-latent/v2"
INFERENCE_MODE = "one_pass_future_cache"
CFM_CONTRACT = "native-one-pass-cache-cfm/v1"
ANNOTATION_TRAINING_MASK = (True, True, True, False, False)


@contextmanager
def capture_video_feature(model, *, capture_inputs=False):
    """Read the native final video block without changing any computation.

    Native SparseMoT calls expert blocks internally, so a temporary read-only
    method tap observes the original return. All methods are restored on exit.
    The caller must serialize access to this model, as for native inference.
    """
    mot = model.mot
    if getattr(mot, "_awam_capture_active", False):
        raise RuntimeError("A video feature capture is already active")
    capture = SimpleNamespace(feature=None, video_inputs=None)
    final_block = model.video_expert.blocks[-1]
    owners = []

    def tap(owner, name, wrap):
        present = name in owner.__dict__
        original = getattr(owner, name)
        owners.append((owner, name, present, original))
        setattr(owner, name, wrap(original))

    def post_wrapper(original):
        def post(*args, **kwargs):
            result = original(*args, **kwargs)
            block = kwargs.get("block", args[0] if args else None)
            if block is final_block:
                capture.feature = result.float().mean(dim=1)
            return result

        return post

    def pre_wrapper(original):
        def pre(*args, **kwargs):
            result = original(*args, **kwargs)
            x = kwargs.get("x", args[0] if args else None)
            capture.video_inputs = dict(
                latents=x.detach().cpu().clone(),
                timestep=kwargs["timestep"].detach().cpu().clone(),
            )
            return result

        return pre

    mot._awam_capture_active = True
    try:
        tap(mot, "_apply_post_with_optional_checkpoint", post_wrapper)
        if capture_inputs:
            tap(model.video_expert, "pre_dit", pre_wrapper)
        yield capture
        if capture.feature is None:
            raise RuntimeError("Native inference did not expose a shared video feature")
    finally:
        for owner, name, present, original in reversed(owners):
            if present:
                setattr(owner, name, original)
            else:
                delattr(owner, name)
        delattr(mot, "_awam_capture_active")


def executed_prefix_mask(mask, executed_rows, *, target=None, expected_rows=28):
    """Mask unexecuted future outcomes, retaining already observed collisions.

    Collision and its absorbing failure are known from an executed prefix;
    success, collision absence and end-of-prefix retention need the full prefix.
    """
    mask = list(mask)
    if len(mask) != len(LABELS) or any(type(value) is not bool for value in mask):
        raise ValueError("Five boolean physical label masks required")
    if (
        type(expected_rows) is not int
        or expected_rows < 1
        or type(executed_rows) is not int
        or not 0 <= executed_rows <= expected_rows
    ):
        raise ValueError("Executed physical prefix length is invalid")
    if executed_rows == expected_rows:
        return mask
    return (
        observed_collision_mask(mask, target)
        if executed_rows
        else [False] * len(LABELS)
    )


def observed_collision_mask(mask, target):
    """Keep a measured collision and its absorbing failure, without absence claims."""
    retained = [False] * len(LABELS)
    if target is not None:
        if len(target) != len(LABELS) or len(mask) != len(LABELS):
            raise ValueError("Five physical targets and masks required")
        if mask[3] and target[3] == 1:
            retained[3] = True
            if all(mask[:3]) and list(target[:3]) == [0, 0, 1]:
                retained[:3] = [True] * 3
    return retained


def validate_training_mask(mask):
    """One shared checkpoint/sampler/inference contract for trained outputs."""
    if (
        not isinstance(mask, (tuple, list))
        or len(mask) != len(LABELS)
        or any(type(value) is not bool for value in mask)
        or not all(mask[:3])
    ):
        raise ValueError(
            "Physical Head requires five boolean masks and a supervised result triplet"
        )
    return tuple(mask)


class PhysicalHead(nn.Module):
    def __init__(self, input_dim=3072, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.world_encoder = nn.Sequential(
            nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU()
        )
        self.network = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 5),
        )

    def forward(self, world_feature):
        """Read the existing video branch feature; never condition on actions."""
        if (
            world_feature.ndim != 2
            or world_feature.shape[-1] != self.world_encoder[1].in_features
        ):
            raise ValueError("Physical Head expects shared video features [B,D]")
        if not torch.isfinite(world_feature).all():
            raise ValueError("Physical Head inputs must be finite")
        return self.network(self.world_encoder(world_feature))


def masked_physical_head_loss(logits, target, mask, *, allow_verified_events=False):
    if (
        logits.ndim != 2
        or logits.shape != target.shape
        or mask.shape != target.shape
        or logits.shape[-1] != 5
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("finite logits/target/mask must share shape [B,5]")
    if mask.dtype != torch.bool:
        raise ValueError("mask must be boolean training eligibility")
    enabled = mask[:, :3].all(-1)
    if (mask[:, :3].any(-1) != enabled).any():
        raise ValueError("result triplet must be wholly supervised or masked")
    if mask[:, 3:].any() and not allow_verified_events:
        raise ValueError("collision and interaction losses are disabled at this stage")
    if not (((target[mask] == 0) | (target[mask] == 1)).all()):
        raise ValueError("supervised targets must be binary")
    if not (target[enabled, :3].sum(-1) == 1).all():
        raise ValueError("result target must be one-hot")
    result = (
        F.cross_entropy(logits[enabled, :3].float(), target[enabled, :3].argmax(-1))
        if enabled.any()
        else logits[:, :3].sum() * 0
    )
    events = mask[:, 3:]
    event = (
        F.binary_cross_entropy_with_logits(
            logits[:, 3:][events].float(), target[:, 3:][events].float()
        )
        if events.any()
        else logits[:, 3:].sum() * 0
    )
    accuracy = (
        (logits[enabled, :3].argmax(-1) == target[enabled, :3].argmax(-1))
        .float()
        .mean()
        if enabled.any()
        else logits.new_zeros(())
    )
    return result + event, {
        "physical_head_loss_result": float(result.detach()),
        "physical_head_loss_consequence": float(event.detach()),
        "physical_head_result_accuracy": float(accuracy.detach()),
    }
