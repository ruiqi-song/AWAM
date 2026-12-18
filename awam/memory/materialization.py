"""Read-only layered Memory materialization for production AWAM."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping
from awam.contracts.common import file_sha256, copy_verified_file


@dataclass(frozen=True)
class MaterializedMemoryPaths:
    """Exact independent Memory files mounted for one RPent episode."""

    root: Path
    reference_tag: str | None
    task_audit: Path | None
    task_recipe: Path | None
    task_family: Path | None
    primitive_memory: Path | None
    memory_index: Path | None = None
    global_memory: tuple[Path, ...] = ()
    task_experiences: tuple[Path, ...] = ()

    @property
    def required_reads(self) -> tuple[Path, ...]:
        return tuple(dict.fromkeys(path for path in (
            self.task_family, self.task_audit, self.task_recipe,
            self.memory_index, *self.global_memory, self.primitive_memory,
            *self.task_experiences,
        ) if path is not None))


def _require_released_hash(root: Path, relative: str, expected: Any) -> Path:
    reference = Path(relative)
    if reference.is_absolute() or '..' in reference.parts:
        raise ValueError(f"released Memory path escapes its root: {relative}")
    path = (root / reference).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"released Memory path escapes its root: {relative}") from exc
    if not path.is_file():
        raise FileNotFoundError(f"released Memory artifact is missing: {path}")
    if not isinstance(expected, str) or file_sha256(path) != expected:
        raise ValueError(f"released Memory artifact hash mismatch: {relative}")
    return path


def materialize_rpent_memory(
    source: Path,
    target: Path,
    task: str,
    *,
    include_primitive: bool,
    reference_tag: str | None = None,
) -> MaterializedMemoryPaths:
    """Mount the hash-bound Family, selected experience and global leaves.

    Task priors are mandatory; current phase never filters released knowledge.
    """
    source, target = Path(source).resolve(), Path(target).resolve()
    manifest = json.loads((source / "release_manifest.json").read_text())
    if manifest.get("schema") != "awam-rpent-layered-memory-release-v5":
        raise ValueError("Memory materialization requires the current native RPent release")
    task_entry = (manifest.get("tasks") or {}).get(task)
    if not isinstance(task_entry, Mapping):
        raise ValueError(f"native Task Demonstration has no task: {task}")
    hashes = manifest.get("artifacts_sha256") or {}
    family = str(task_entry.get("task_family") or "").strip()
    if not family:
        raise ValueError(f"native Task Memory has no task-family leaf: {task}")
    # Validate all selected paths before creating the destination.
    source_family = _require_released_hash(source, family, hashes.get(family))
    selected_hashes = {source_family: hashes[family]}
    # Load every available task experience by default, even when an old
    # manifest left default_reference empty. Explicit selection remains scoped.
    references = list(dict.fromkeys(task_entry.get("references") or []))
    for relative in hashes:
        path = Path(relative)
        if (path.parent == Path("task-specific") and path.suffix == ".json"
                and path.stem.startswith(f"{task}_") and path.stem not in references):
            references.append(path.stem)
    if reference_tag:
        if reference_tag not in references:
            raise ValueError(f"native Task Specific reference is not released for {task}: {reference_tag}")
        selected_references = [reference_tag]
    else:
        selected_references = references
        reference_tag = next(iter(references), None)
    experience = []
    for reference in selected_references:
        if not reference.startswith(f"{task}_"):
            raise ValueError(f"native Task Specific reference belongs to another task: {reference}")
        for relative in (f"task-specific/{reference}.json",
                         f"task-specific/{reference}_recipe.jsonl"):
            path = _require_released_hash(source, relative, hashes.get(relative))
            experience.append(path)
            selected_hashes[path] = hashes[relative]
    leaves = []
    if include_primitive:
        global_spec = manifest.get("global_memory") or {}
        for relative in dict.fromkeys(global_spec.get("default_leaves") or []):
            expected = (global_spec.get("leaves") or {}).get(relative)
            path = _require_released_hash(source, relative, expected)
            leaves.append((relative, path))
            selected_hashes[path] = expected
    target.mkdir(parents=True)
    (target / "task-specific").mkdir()

    def copy_leaf(original, relative):
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy_verified_file(original, destination)
        if file_sha256(destination) != selected_hashes[original]:
            destination.unlink()
            raise ValueError(f"released Memory hash mismatch during materialization: {original.name}")
        return destination

    task_family = copy_leaf(source_family, Path("task-family") / source_family.name)
    task_audit, task_recipe = (None, None)
    mounted_experiences = tuple(copy_leaf(p, Path("task-specific") / p.name) for p in experience)
    if mounted_experiences:
        task_audit, task_recipe = mounted_experiences[:2]
    selected = tuple(copy_leaf(p, relative) for relative, p in leaves)
    memory_index = None
    if include_primitive:
        lines = ["# Layered memory index", "",
                 "Task-scoped projection from the released RPent global corpus.",
                 "", "## Primitive definitions", ""]
        lines.extend(f"- [{p.stem}]({relative})" for relative, p in leaves)
        if not selected:
            lines.append("_(none)_")
        lines.extend(["", "## Task Family", "", f"- {task_family.relative_to(target)}",
                      "", "## Task Specific experiences", ""])
        lines.extend(f"- {p.relative_to(target)}" for p in mounted_experiences)
        if not mounted_experiences:
            lines.append("No Task Specific experience is available for this task.")
        memory_index = target / "MEMORY.md"
        memory_index.write_text("\n".join(lines) + "\n")
    return MaterializedMemoryPaths(
        root=target, reference_tag=reference_tag, task_audit=task_audit,
        task_recipe=task_recipe, task_family=task_family, primitive_memory=None,
        memory_index=memory_index, global_memory=selected, task_experiences=mounted_experiences)


def materialize_real_memory(source, destination, task):
    from deploy.AWAM.AWAM.memory_store import RealMemory
    from deploy.AWAM.AWAM.assets import MEMORY_DIR

    memory = RealMemory(source)
    deployed = RealMemory(MEMORY_DIR)
    if memory.manifest_sha256 != deployed.manifest_sha256:
        raise ValueError(
            "RPent real evaluation Memory differs from deployment; publish both together"
        )
    files, index = memory.mount(destination, task)
    entry = memory.manifest["tasks"][task]
    reference = entry.get("default_reference")
    return MaterializedMemoryPaths(
        root=Path(destination),
        reference_tag=reference,
        task_audit=next(
            (
                p
                for p in files
                if p.parent.name == "task-specific" and p.suffix == ".json"
            ),
            None,
        ),
        task_recipe=next(
            (
                p
                for p in files
                if p.parent.name == "task-specific" and p.suffix == ".jsonl"
            ),
            None,
        ),
        task_family=Path(destination) / entry["task_family"],
        primitive_memory=Path(destination) / "global/primitive.md",
        memory_index=index,
        global_memory=tuple(
            Path(destination) / name
            for name in memory.manifest["global_memory"]["default_leaves"]
        ),
    )
