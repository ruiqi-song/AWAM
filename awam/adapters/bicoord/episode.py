"""Connect one BiCoord episode to current-scene Primitive verification."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from awam.adapters.bicoord.grounding import BiCoordLiveGrounding
from awam.adapters.bicoord.record_bindings import REGISTERED_BICOORD_TASKS


@dataclass
class BiCoordEpisodeAdapter:
    """Keep live verifier identity independent of released expert record bindings."""

    task: str
    wrapper: Any
    seed: int

    def __post_init__(self) -> None:
        if self.task not in REGISTERED_BICOORD_TASKS:
            raise ValueError(f"task is outside the registered BiCoord scope: {self.task}")

    def bind_live_primitive(self, resolved):
        """Resolve private evidence from this scene, rebuilding after env replacement."""
        env = self.wrapper.env
        grounding = getattr(self, "_live_primitive_grounding", None)
        if grounding is None or grounding.env is not env:
            grounding = BiCoordLiveGrounding(self.task, env)
            self._live_primitive_grounding = grounding
        return grounding.bind(resolved)
