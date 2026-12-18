"""Read hash-bound task records from the selected Planner Memory release."""
from __future__ import annotations

import json
import os
from pathlib import Path

from awam.contracts.common import file_sha256


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BICOORD_MEMORY = PROJECT_ROOT / "train_awam/data/prior_memory_bicoord"
DEFAULT_ROBODOJO_MEMORY = PROJECT_ROOT / "train_awam/data/prior_memory_robodojo"


def default_memory_root(benchmark: str = "bicoord") -> Path:
    """Select by benchmark, never by a task name shared by both suites."""
    roots = {"bicoord": DEFAULT_BICOORD_MEMORY,
             "robodojo": DEFAULT_ROBODOJO_MEMORY,
             "real_robot": PROJECT_ROOT / "deploy/AWAM/AWAM/memory"}
    try:
        return roots[benchmark]
    except KeyError as exc:
        raise ValueError(f"unsupported Memory benchmark: {benchmark}") from exc


def _release(root: str | Path | None = None, *,
             benchmark: str | None = None) -> tuple[Path, dict]:
    root = Path(root or os.environ.get(
        "AWAM_PLANNER_MEMORY", str(default_memory_root(benchmark or "bicoord")))).expanduser().resolve()
    manifest_path = root / "release_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"released Memory v5 is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "awam-rpent-layered-memory-release-v5":
        raise ValueError("runtime binding owner is not a Memory v5 release")
    actual = manifest.get("benchmark") or (manifest.get("task_family_memory") or {}).get("suite")
    if benchmark is not None and actual != benchmark:
        raise ValueError(f"Memory benchmark mismatch: expected {benchmark}, found {actual}")
    return root, manifest


def list_tasks(root: str | Path | None = None, *,
               benchmark: str | None = None) -> tuple[str, ...]:
    """Discover tasks from the same release used to load their bindings."""
    _, manifest = _release(root, benchmark=benchmark)
    return tuple(sorted(manifest.get("tasks") or {}))


def load_task_binding_row(task: str, root: str | Path | None = None, *,
                          benchmark: str | None = None) -> dict:
    # Resolve the release on every call. A resident worker can select another
    # Memory release; a task-only cache would silently retain the previous row.
    root, manifest = _release(root, benchmark=benchmark)
    spec = (manifest.get("tasks") or {}).get(task)
    if not isinstance(spec, dict):
        raise ValueError(f"Memory v5 has no task release for {task}")
    reference = str(spec.get("prior_reference") or "")
    if not reference:
        raise ValueError(f"Memory v5 has no prior reference for {task}")
    relative = str(spec.get("runtime_binding") or "")
    if relative != f"binding/{reference}.json":
        raise ValueError(f"Memory v5 runtime binding is not reference-linked: {task}")
    path = (root / relative).resolve()
    expected = (manifest.get("artifacts_sha256") or {}).get(relative)
    if (not path.is_relative_to(root) or not path.is_file()
            or file_sha256(path) != expected):
        raise ValueError("embedded runtime binding Task Ref hash/path mismatch")
    row = json.loads(path.read_text())
    if not isinstance(row, dict):
        raise ValueError(f"runtime binding sidecar is invalid: {reference}")
    if not row.get("records") or not row.get("object_registry"):
        raise ValueError("embedded runtime binding has no records or object identities")
    return {"task": task, "status": "PASS",
            "expert_primitive_count": len(row["records"]), **row}


def load_task_records(task: str, root: str | Path | None = None, *,
                      benchmark: str | None = None):
    row = load_task_binding_row(task, root, benchmark=benchmark)
    return row["records"], row["object_registry"], row["source_episode"]


def load_task_instruction(task: str, root: str | Path | None = None, *,
                          benchmark: str | None = None) -> str:
    return load_task_binding_row(task, root, benchmark=benchmark)["instruction"]
