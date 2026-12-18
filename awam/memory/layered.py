"""Validated, read-only access to the current native RPent Memory corpus."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .materialization import materialize_rpent_memory, _require_released_hash

RELEASE_SCHEMA = "awam-rpent-layered-memory-release-v5"


class LayeredPlannerMemory:
    """One immutable Task Family and global-leaf release."""

    def __init__(self, root: Path, *, benchmark: str | None = None) -> None:
        self.root = Path(root).resolve()
        manifest_path = self.root / "release_manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"layered Planner Memory manifest is missing: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text())
        self.schema = str(self.manifest.get("schema") or "")
        if self.schema != RELEASE_SCHEMA:
            raise ValueError("layered Planner Memory requires the current native RPent release schema")
        self.benchmark = str(self.manifest.get("benchmark") or
                            (self.manifest.get("task_family_memory") or {}).get("suite") or "")
        if benchmark is not None and self.benchmark != benchmark:
            raise ValueError(
                f"Memory benchmark mismatch: expected {benchmark}, found {self.benchmark}")
        if self.manifest.get("self_contained") is not True:
            raise ValueError("layered Planner Memory is not self-contained")
        if not isinstance((self.manifest.get("global_memory") or {}).get("leaves"), Mapping):
            raise ValueError("layered Planner Memory has no global leaves")
        self.tasks = frozenset((self.manifest.get("tasks") or {}).keys())
        if not self.tasks:
            raise ValueError("layered Planner Memory has no released tasks")
        self.memory_version = self.schema

    def resolve_task(self, task: str) -> str:
        """RoboDojo random variants share the base task's released Memory."""
        if task in self.tasks:
            return task
        base = task.removesuffix('_random')
        if self.benchmark == 'robodojo' and base != task and base in self.tasks:
            return base
        raise ValueError(f"task has no released layered Planner Memory: {task}")

    def require_task(self, task: str) -> None:
        self.resolve_task(task)

    def require_benchmark(self, benchmark: str) -> None:
        if self.benchmark != benchmark:
            raise ValueError(
                f"Memory benchmark mismatch: expected {benchmark}, found {self.benchmark}")

    def verify_integrity(self) -> None:
        """Validate every declared leaf and private provenance artifact."""
        hashes = {**(self.manifest.get("artifacts_sha256") or {}),
                  **((self.manifest.get("memory_artifacts") or {}).get("files") or {}),
                  **((self.manifest.get("global_memory") or {}).get("leaves") or {})}
        if not hashes:
            raise ValueError("layered Planner Memory has no artifact hashes")
        for relative, expected in hashes.items():
            _require_released_hash(self.root, relative, expected)

    def materialize_for_rpent(
        self, destination: Path, *, task: str,
        reference_tag: str | None = None,
    ) -> Any:
        """Mount the complete released task and default global inputs once."""
        task = self.resolve_task(task)
        return materialize_rpent_memory(
            self.root, Path(destination).resolve(), task, include_primitive=True,
            reference_tag=reference_tag)
