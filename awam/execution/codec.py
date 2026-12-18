"""Shared PrimitiveWAM instruction and action codec for training and inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

PROMPT = "A video recorded from a robot's point of view executing the following instruction: {condition}"


class DatasetContractError(RuntimeError):
    pass



def condition_cache_path(root: str | Path, condition: str, context_len: int = 128) -> Path:
    prompt = PROMPT.format(condition=condition)
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    return Path(root) / f"{digest}.t5_len{context_len}.wan22ti2v5b.pt"



def prepare_cached_context(cache: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproduce the context representation used by PrimitiveWAM training.

    Training zeroes padded T5 positions and keeps the fixed 128-token tensor
    visible to cross attention. Deployment must use the identical convention.
    """
    context = cache["context"].float().clone()
    source_mask = cache["mask"].bool()
    if context.shape != (128, 4096) or source_mask.shape != (128,):
        raise DatasetContractError("condition cache tensor shape mismatch")
    context[~source_mask] = 0
    return context, torch.ones_like(source_mask)



class ZScoreNormalizer:
    def __init__(self, path: str | Path, *, mode: str = "z-score"):
        if mode != "z-score":
            raise DatasetContractError(
                "PrimitiveWAM normalization mode must match official WAM z-score"
            )
        self.mode = mode
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        try:
            self.action = payload["action"]["default"]
            self.state = payload["state"]["default"]
        except (KeyError, TypeError) as error:
            raise DatasetContractError("normalization must contain action/state default statistics") from error

    @staticmethod
    def _normalize(value: torch.Tensor, stats: dict[str, Any]) -> torch.Tensor:
        # WAM's released RoboTwin processor explicitly selects
        # ``norm_default_mode: z-score``.  Its statistics file also contains
        # min/max values, so choosing a mode based on whichever keys happen to
        # be present silently changes the training codec.  Keep this class
        # faithful to its name and to the deployment processor.
        try:
            mean = torch.as_tensor(stats["global_mean"], dtype=value.dtype,
                                   device=value.device)
            std = torch.as_tensor(stats["global_std"], dtype=value.dtype,
                                  device=value.device)
        except KeyError as error:
            raise DatasetContractError(
                "z-score normalization requires global_mean/global_std"
            ) from error
        if mean.shape != (14,) or std.shape != (14,) or bool((std <= 0).any()):
            raise DatasetContractError("normalization mean/std must be finite 14-D values with std > 0")
        if not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(std).all()):
            raise DatasetContractError("normalization mean/std must be finite 14-D values with std > 0")
        result = ((value - mean) / (std + 1e-8)).clamp(-5.0, 5.0)
        if not bool(torch.isfinite(result).all()):
            raise DatasetContractError("normalization produced non-finite values")
        return result

    def normalize_action(self, value: torch.Tensor) -> torch.Tensor:
        return self._normalize(value, self.action)

    @staticmethod
    def _denormalize(value: torch.Tensor, stats: dict[str, Any]) -> torch.Tensor:
        mean = torch.as_tensor(stats["global_mean"], dtype=value.dtype,
                               device=value.device)
        std = torch.as_tensor(stats["global_std"], dtype=value.dtype,
                              device=value.device)
        if mean.shape != (14,) or std.shape != (14,) or bool((std <= 0).any()):
            raise DatasetContractError(
                "normalization mean/std must be finite 14-D values with std > 0")
        result = value * (std + 1e-8) + mean
        if not bool(torch.isfinite(result).all()):
            raise DatasetContractError("denormalization produced non-finite values")
        return result

    def denormalize_action(self, value: torch.Tensor) -> torch.Tensor:
        return self._denormalize(value, self.action)

    def normalize_proprio(self, value: torch.Tensor) -> torch.Tensor:
        return self._normalize(value, self.state)
