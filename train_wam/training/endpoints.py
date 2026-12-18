"""Endpoint masks and action residual weighting; never model-visible conditions."""
import math
import torch


def boundary_flags(row, primitive_intervals):
    start = int(row['frame_index'])
    end = start + int(row['target']['action_ref']['valid_length'])
    instruction = start < int(row['composition_interval'][1]) <= end
    primitive = any(start < int(interval[1]) <= end for interval in primitive_intervals)
    return {'instruction_end': instruction, 'primitive_end': primitive,
            'instruction_only_end': instruction and not primitive,
            'middle_window': not (instruction or primitive)}


def tail_mask(action_is_pad, steps):
    if steps not in (4, 8):
        raise ValueError('endpoint tail must contain 4 or 8 valid actions')
    valid = ~torch.as_tensor(action_is_pad).bool()
    if valid.ndim not in (1, 2):
        raise ValueError('action padding must be [T] or [B,T]')
    ranks = valid.long().cumsum(-1)
    return valid & (ranks > (valid.sum(-1, keepdim=True) - steps))


def endpoint_weights(pad, flags, steps=8, factor=2.):
    if not math.isfinite(factor) or factor < 1:
        raise ValueError('endpoint action loss factor must be finite and >=1')
    weights = torch.ones_like(torch.as_tensor(pad), dtype=torch.float32)
    if flags['instruction_end'] or flags['primitive_end']:
        weights[tail_mask(pad, steps)] = factor
    return weights


def action_loss_increment(aux, weights):
    """Extra native diffusion MSE, retaining its original valid-token denominator.

    Thus non-tail gradients are unchanged, not divided by an inflated weight sum.
    Native timestep weighting is retained, and padded predictions have zero effect.
    """
    prediction, target = aux['action_prediction'], aux['action_target']
    token = (prediction.float() - target.float()).square().mean(-1)
    weights = weights.to(token)
    pad = aux['action_is_pad']
    valid = (torch.ones_like(token, dtype=torch.bool) if pad is None else ~pad.bool().to(token.device))
    if weights.shape != token.shape or not torch.isfinite(weights).all() or (weights < 1).any():
        raise ValueError('endpoint weights must be finite [B,T] values >=1')
    extra = torch.where(valid, token * (weights - 1), 0).sum(-1) / valid.sum(-1).clamp_min(1)
    return (extra * aux['action_timestep_weight'].to(extra)).mean()
