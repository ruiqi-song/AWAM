"""Memory contracts, canonical paths and release verification."""
from __future__ import annotations
from pathlib import Path
import json
from awam.memory.layered import LayeredPlannerMemory
import shutil
import tempfile
from awam.memory.bindings import default_memory_root


MEMORY_SYSTEM_VERSION = "v5"
RELEASE_SCHEMA = "awam-rpent-layered-memory-release-v5"
TASK_DEMONSTRATION_SCHEMA = "awam-rpent-task-experience-v5"
PRIMITIVE_MEMORY_SCHEMA = "rpent-global-kind-primitive"

TASK_DEMONSTRATION_NAME = "Task Specific"
GLOBAL_MEMORY_NAME = "Global Memory"
TASK_FAMILY_NAME = "Task Family"

RESPONSIBILITIES = {
    "system_prompt": (
        "Generic Agent and evidence discipline; it contains neither task routes "
        "nor Primitive-specific physical evidence rules."
    ),
    "task_specific": (
        "Task Specific: reviewed experience from actual rollouts only; expert "
        "solutions belong to Task Family. It is not current phase or a cursor."
    ),
    "primitive_def": (
        "Primitive Def: stable authoritative Primitive meaning, local goal, "
        "completion boundary and evidence standard inherited from Memory v4."
    ),
    "global_memory": (
        "Global Memory: authoritative Primitive definitions plus cross-task "
        "perception, strategy and failure leaves; it contains no current-state verdicts."
    ),
    "task_family": (
        "Task Family: task-scoped goal semantics, solution guidance and "
        "task-conditioned Primitive use. It is not a runtime cursor or completion verdict."
    ),
    "observation": (
        "The only authority for current scene state, active phase and whether a "
        "historical action remains applicable."
    ),
    "planner": (
        "Selects or adapts the next action from current observation, task goal, "
        "ordinary conversation and defeasible task/Primitive experience; benchmark-native "
        "termination remains outside Memory."
    ),
}


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
WORK_ROOT = REPOSITORY_ROOT / "outputs" / "awam_memory_v5"
RELEASE_ROOT = REPOSITORY_ROOT / "train_awam/data/prior_memory_bicoord"


def require_canonical_path(path: Path, expected: Path, label: str) -> Path:
    """Reject ad-hoc v5 output roots before any builder writes data."""
    resolved = Path(path).resolve()
    if resolved != expected.resolve():
        raise ValueError(f"{label} must be {expected.relative_to(REPOSITORY_ROOT)}")
    return resolved


def status(*, benchmark: str = "bicoord") -> dict:
    if benchmark not in {'bicoord','robodojo'}:
        raise ValueError('Real Memory is owned by deploy/AWAM')
    release = default_memory_root(benchmark)
    return {**verify(release), "benchmark": benchmark,
            "work_root": str(WORK_ROOT.relative_to(REPOSITORY_ROOT)),
            "release_root": str(release.relative_to(REPOSITORY_ROOT)),
            "memory_layers": {"global_memory": "Global Memory",
                "task_specific": "Task Specific", "task_family": "Task Family",
                "primitive_def": "Primitive Def"}}


def verify(release: Path = RELEASE_ROOT) -> dict:
    memory = LayeredPlannerMemory(release)
    if memory.benchmark == 'real_robot':
        raise ValueError('Real Memory is owned by deploy/AWAM')
    memory.verify_integrity()
    manifest = memory.manifest
    hashes = {**manifest["artifacts_sha256"], **manifest["memory_artifacts"]["files"],
              **manifest["global_memory"]["leaves"]}
    return {"status": "PASS", "tasks": len(memory.tasks), "artifacts": len(hashes)}


def publish(*, benchmark: str = "bicoord") -> dict:
    release = default_memory_root(benchmark)
    if benchmark not in {'bicoord','robodojo'}:
        raise ValueError('Real Memory is owned by deploy/AWAM; use python -m AWAM.offline')
    if benchmark == "robodojo":
        from train_awam.memory.robodojo_memory_builder import build
        from train_awam.memory.video_memory_builder import DEFAULT_ANNOTATIONS, DEFAULT_GOALS
        build_kwargs = {"open_annotations": DEFAULT_ANNOTATIONS, "open_goals": DEFAULT_GOALS}
    else:
        from train_awam.memory.bicoord_memory_builder import build
        build_kwargs = {}
    with tempfile.TemporaryDirectory(prefix=".memory-build-", dir=release.parent) as tmp:
        staged = Path(tmp) / "prior"
        result = build(output=staged, **build_kwargs)
        if benchmark == 'robodojo':
            from train_awam.memory.robodojo_capability_summary import publish_summary
            publish_summary(staged)
        verify(staged)
        previous_manifest = release / "release_manifest.json"
        old_files = (set(json.loads(previous_manifest.read_text()).get("artifacts_sha256", {}))
                     if previous_manifest.exists() else set())
        if any(not (release / name).resolve().is_relative_to(release.resolve()) for name in old_files):
            raise ValueError('obsolete Memory artifact escapes the release directory')
        files = [p.relative_to(staged) for p in staged.rglob("*") if p.is_file()]
        # Publish identity last; remove only stale artifacts owned by the old release.
        files.sort(key=lambda p: p.name == "release_manifest.json")
        for relative in files:
            target = release / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((staged / relative).read_bytes())
        current_files = {str(p) for p in files}
        for relative in old_files - current_files:
            obsolete = (release / relative).resolve()
            if not obsolete.is_relative_to(release.resolve()):
                raise ValueError(f"invalid obsolete Memory artifact: {relative}")
            if obsolete.is_file():
                obsolete.unlink()
    return {**verify(release), "release_id": result["release_id"]}


def prepare_candidate_corpus(base_release: Path, candidate_corpus: Path) -> Path:
    """Clone one immutable release for a learning update; never mutate source."""
    base = Path(base_release).resolve()
    candidate = Path(candidate_corpus).resolve()
    LayeredPlannerMemory(base).verify_integrity()
    if candidate.is_relative_to(base):
        raise ValueError("candidate corpus must be outside the source release")
    if candidate.exists():
        raise FileExistsError(f"refusing to overwrite candidate corpus: {candidate}")
    candidate.parent.mkdir(parents=True, exist_ok=True)
    def copy_file(source, target):
        Path(target).write_bytes(Path(source).read_bytes())
        return target
    shutil.copytree(base, candidate, copy_function=copy_file)
    LayeredPlannerMemory(candidate).verify_integrity()
    return candidate
