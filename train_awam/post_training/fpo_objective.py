"""Per-probe FPO clipping, replay consistency and optimizer scope checks."""

from __future__ import annotations

import torch
from torch import Tensor


def validate_old_policy_replay(
    old_terms: Tensor, replayed_terms: Tensor, *, atol: float = 1e-5, rtol: float = 1e-5
) -> float:
    """Refuse stale rollout surrogates before the first actor optimizer step.

    This checks the identical stored probes, not a newly sampled MC estimate.
    It establishes replay consistency, not likelihood or task effectiveness.
    """
    old = old_terms.detach().float().cpu()
    replayed = replayed_terms.detach().float().cpu()
    if old.shape != replayed.shape or not old.numel():
        raise ValueError("old-policy replay requires equal nonempty CFM shapes")
    if not torch.isfinite(old).all() or not torch.isfinite(replayed).all():
        raise FloatingPointError("Nonfinite old-policy CFM replay")
    error = float((old - replayed).abs().max())
    if not torch.allclose(old, replayed, atol=atol, rtol=rtol):
        raise RuntimeError(
            f"Old-policy CFM replay mismatch ({error:.8g}); actor update refused"
        )
    return error


def fpo_clip_loss(
    old_terms: Tensor,
    new_terms: Tensor,
    advantages: Tensor,
    *,
    clip_epsilon: float = 0.2,
    log_ratio_limit: float = 20.0,
) -> tuple[Tensor, dict[str, float]]:
    """Return a loss, keeping each MC probe's ratio separate until reduction.

    Terms have shape [batch, MC] or [MC]; advantages have [batch] or scalar.
    The caller must evaluate old/new at identical action, condition, sigma and
    epsilon. A symmetric log-ratio bound preserves rho=1 when old=new. This is
    a CFM surrogate, not an exactly measured action likelihood or KL.
    """
    if (
        old_terms.shape != new_terms.shape
        or new_terms.ndim not in (1, 2)
        or not new_terms.numel()
    ):
        raise ValueError("old/new CFM terms must share [MC] or [batch, MC] shape")
    if not (0 < clip_epsilon < 1) or not (0 < log_ratio_limit <= 40):
        raise ValueError("invalid PPO clip or numerical log-ratio limit")
    new = new_terms.float()
    old = old_terms.detach().to(device=new.device, dtype=torch.float32)
    if not torch.isfinite(old).all() or not torch.isfinite(new).all():
        raise ValueError("nonfinite CFM terms")
    advantage = torch.as_tensor(
        advantages, device=new.device, dtype=torch.float32
    ).detach()
    expected = () if new.ndim == 1 else (new.shape[0],)
    if advantage.shape != expected or not torch.isfinite(advantage).all():
        raise ValueError(f"advantages require finite shape {expected}")
    if new.ndim == 2:
        advantage = advantage[:, None]
    delta = old - new
    # Keep the numerical safeguard symmetric, with no hidden per-arm averaging
    # or asymmetric CFM flooring that would make old=current differ from one.
    ratio = delta.clamp(-log_ratio_limit, log_ratio_limit).exp()
    clipped_ratio = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon)
    objective = torch.minimum(ratio * advantage, clipped_ratio * advantage)
    loss = -objective.mean()
    with torch.no_grad():
        metrics = {
            "loss": float(loss.detach()),
            "ratio_mean": float(ratio.mean()),
            "ratio_min": float(ratio.min()),
            "ratio_max": float(ratio.max()),
            "clip_fraction": float(((ratio - 1).abs() > clip_epsilon).float().mean()),
            "numerical_clamp_fraction": float(
                (delta.abs() > log_ratio_limit).float().mean()
            ),
            "cfm_difference_abs_max": float(delta.abs().max()),
        }
    return loss, metrics


def validate_optimizer_scope(optimizer, parameters):
    """Reject missing, repeated or extra parameters before any optimizer state changes."""
    parameters = list(parameters)
    actual = [p for group in optimizer.param_groups for p in group["params"]]
    if (
        not parameters
        or not all(p.requires_grad for p in parameters)
        or len({id(p) for p in parameters}) != len(parameters)
        or len({id(p) for p in actual}) != len(actual)
        or {id(p) for p in actual} != {id(p) for p in parameters}
    ):
        raise ValueError(
            "Optimizer must contain exactly the intended trainable parameters"
        )
    return parameters
