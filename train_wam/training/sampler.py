"""Primitive SFT epoch ordering with exact distributed tail-padding resume."""
from __future__ import annotations

from typing import Iterator
import hashlib
from pathlib import Path

import torch

from wam.utils.samplers import ResumableEpochSampler


class TaskEpochSampler(ResumableEpochSampler):
    """Keep native Accelerate padding attached to its original permutation.

    BatchSamplerShard fills an incomplete distributed batch by cycling from
    the beginning of its input. If that input was first shortened for resume,
    the repeated samples would change. Padding before slicing preserves the
    uninterrupted rank order, without changing the dataset or epoch budget.
    """

    def __len__(self) -> int:
        global_batch = self.batch_size * self.num_processes
        return ((len(self.dataset) + global_batch - 1) // global_batch) * global_batch

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed + self.epoch + self.epoch_offset)
        indices = self._draw_indices(generator)
        padding = len(self) - len(indices)
        if padding:
            # Also match Accelerate when the entire dataset is smaller than a
            # distributed batch, where its initial_data cycles more than once.
            indices += (indices * ((padding + len(indices) - 1) // len(indices)))[:padding]
        if self.epoch == 0 and self.resume_batch_offset > 0:
            offset = self.resume_batch_offset * self.batch_size * self.num_processes
            indices = indices[offset:]
        return iter(indices)

    def _draw_indices(self, generator):
        return torch.randperm(len(self.dataset), generator=generator).tolist()


class StratifiedTaskEpochSampler(TaskEpochSampler):
    """Fixed weighted draws with exact epoch/distributed-resume semantics."""

    def __init__(self, *args, weights_path, weights_sha256, **kwargs):
        super().__init__(*args, **kwargs)
        path = Path(weights_path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != weights_sha256:
            raise ValueError('sampling weights hash mismatch')
        payload = torch.load(path, map_location='cpu', weights_only=True)
        digest = hashlib.sha256()
        for _, sid, _ in self.dataset.schedule:
            digest.update((sid + '\n').encode())
        if digest.hexdigest() != payload['sample_ids_sha256']:
            raise ValueError('sampling weights do not match dataset order')
        self.weights = payload['weights'].to(dtype=torch.float64, device='cpu')
        if (self.weights.shape != (len(self.dataset),) or
                not torch.isfinite(self.weights).all() or (self.weights < 0).any() or not (self.weights > 0).any()):
            raise ValueError('sampling weights must be finite, nonnegative, contain positive mass and match dataset length')

    def _draw_indices(self, generator):
        return torch.multinomial(self.weights, len(self.dataset), replacement=True,
                                 generator=generator).tolist()
