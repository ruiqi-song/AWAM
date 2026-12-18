"""Independent observation-value critic and termination-aware temporal GAE."""

import numpy as np
import torch
from torch import nn


def observation_features(observation):
    """Public RGB/proprioception only; simulator truth never enters V inputs."""
    camera = observation["observation"]
    colors = [
        np.asarray(camera[name]["rgb"], dtype=np.float32).mean(axis=(0, 1)) / 255.0
        for name in ("head_camera", "left_camera", "right_camera")
    ]
    state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
    features = np.concatenate([state, *colors])
    if features.shape != (23,) or not np.isfinite(features).all():
        raise ValueError("Critic requires finite public 14D state and three RGB means")
    return torch.from_numpy(features)


class StateValueCritic(nn.Module):
    def __init__(self, input_dim=23, hidden_dim=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features):
        return self.network(features.float()).squeeze(-1)


@torch.no_grad()
def temporal_gae(rewards, values, terminated, bootstrap, *, gamma=0.99, lam=0.95):
    rewards, values = torch.as_tensor(rewards).float(), torch.as_tensor(values).float()
    terminal = torch.as_tensor(terminated, device=rewards.device, dtype=torch.bool)
    values = values.to(rewards.device)
    if (
        rewards.ndim != 1
        or not rewards.numel()
        or values.shape != rewards.shape
        or terminal.shape != rewards.shape
        or not 0 <= gamma <= 1
        or not 0 <= lam <= 1
        or not torch.isfinite(rewards).all()
        or not torch.isfinite(values).all()
    ):
        raise ValueError("GAE requires finite nonempty aligned temporal vectors")
    next_value = torch.as_tensor(bootstrap, device=rewards.device, dtype=torch.float32)
    if next_value.numel() != 1 or not torch.isfinite(next_value).all():
        raise ValueError("GAE bootstrap must be a finite scalar")
    advantage = torch.zeros_like(rewards)
    carry = rewards.new_zeros(())
    for t in range(len(rewards) - 1, -1, -1):
        live = (~terminal[t]).float()
        delta = rewards[t] + gamma * live * next_value - values[t]
        carry = delta + gamma * lam * live * carry
        advantage[t] = carry
        next_value = values[t]
    return advantage, advantage + values
