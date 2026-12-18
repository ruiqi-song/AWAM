"""Produce AWAM Memory after inference through RPent's native Agent and inbox."""
from __future__ import annotations

import hashlib
import difflib
import json
from pathlib import Path
import re
from typing import Any

import yaml

from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.planner.api_loop import ApiAgentLoop
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_output_dir, init_output_dir

from awam.contracts.common import project_path
from awam.contracts.common import file_sha256 as _sha


MEMORY_PRODUCTION_CONTRACT = "awam-rpent-native-post-run-memory-v5"
MEMORY_PRODUCTION_SYSTEM_PROMPT = """You are the Memory-producing continuation
of an AWAM task execution. The robot inference run is finished and immutable.
Use RPent's common file tools to read its evaluation.json, states/states.json,
states/execution_audits.jsonl when present, and the existing published Memory.
Write only to the supplied RPent memory inbox. Do not execute robot actions.

The environment result in evaluation.json is authoritative for whole-task
success. Dispatch is not Primitive completion. Evaluator-private Primitive
completion may support or contradict an observation, but task success must not
be used to invent per-Primitive truth. Infrastructure, binding, CUDA, service
and process errors are diagnostics, not robot experience.

If the task failed, write only wip/notes.md: summarize observed attempts,
failure symptoms, tested changes, useful counter-evidence and unknown causes.
Do not write a final task-family or global draft from an unsolved run.

If the task succeeded, write exactly one final task-family draft at the supplied
path and one concise task-specific audit at the supplied run-output path. The
task-specific audit is ordinary RPent robot-specific JSON, not an AWAM schema:
record the actual winning sequence, the execution Agent's relevant reasons and
observations, parameters that affected the strategy, strategy_notes, and exact
step/audit references. Keep simulator Primitive judgments as attributed
evidence. Do not copy raw qpos/TCP arrays, complete robot states, token stats or
the full execution audit; those remain in the referenced immutable run files.
The runner exports the exact recipe from executed commands.

Use RPent's native YAML frontmatter for the task-family draft: scope: task-family, suite, regime,
task_id, task_language, evidence.cells, evidence.attempts and confidence:
single-shot. Read the existing canonical prior Task Family before writing.
Keep the body to one to three concise
sentences that could change a future Planner decision: an observable condition,
the useful decision, and at most one essential limitation. It is defeasible
experience, never an episode log, current phase, success claim, mandatory
successor, fixed call count, action whitelist, WAM capability score or
checkpoint ranking.
When the execution Agent's reason and the simulator Primitive judgment disagree,
use the correctly aligned post-action observation to distill only an observable
Recognition, Failure mode or Fragility lesson. The simulator judgment is the
physical authority, but it does not prove that a visual explanation exists. If
the required distinction is occluded or absent, preserve uncertainty instead of
inventing a cue. Integrate any supported Primitive-judgment lesson naturally in
the Task Family prose; do not create a separate Primitive Memory or disagreement
schema.
This update contributes only to the active Task Family; do not write global or
Primitive drafts from one task episode. The exact successful execution is
published separately as RPent's task-specific audit/recipe pair. Finish only
after all writes are complete. Never describe a Primitive as complete, released,
supported or stable when the execution audit reports primitive_completion as
incomplete or unknown. Whole-task success cannot override that boundary."""


class _InboxOnlyMemoryManager(MemoryManager):
    """Retain native reads/merge while denying every write outside one inbox."""

    def __init__(self, root: str | Path, *, inbox_cell_tag: str,
                 allowed_writes: set[Path] | None = None) -> None:
        super().__init__(root, memory_access="inbox_write",
                         inbox_cell_tag=inbox_cell_tag)
        self._awam_inbox = self.root / "_internal" / "inbox" / inbox_cell_tag
        self._awam_allowed_writes = ({path.resolve() for path in allowed_writes}
                                     if allowed_writes is not None else None)

    def authorize_write(self, path: str | Path) -> Path:
        resolved = super().authorize_write(path)
        if (self._awam_allowed_writes is not None
                and resolved not in self._awam_allowed_writes):
            raise PermissionError(
                f"Memory producer may write only declared artifacts: {path}")
        return resolved


def _text_snapshot(root: Path, relative_paths: list[str]) -> dict[str, str | None]:
    snapshots: dict[str, str | None] = {}
    for relative in relative_paths:
        path = root / relative
        snapshots[relative] = path.read_text() if path.is_file() else None
    return snapshots


def _published_changes(before: dict[str, str | None], root: Path) -> list[dict[str, Any]]:
    changes = []
    for relative, previous in before.items():
        path = root / relative
        current = path.read_text() if path.is_file() else None
        if current == previous:
            continue
        status = "ADDED" if previous is None else "REMOVED" if current is None else "MODIFIED"
        diff = "".join(difflib.unified_diff(
            (previous or "").splitlines(keepends=True),
            (current or "").splitlines(keepends=True),
            fromfile=f"before/{relative}", tofile=f"after/{relative}"))
        changes.append({
            "path": relative, "status": status,
            "before_sha256": (hashlib.sha256(previous.encode()).hexdigest()
                              if previous is not None else None),
            "after_sha256": (hashlib.sha256(current.encode()).hexdigest()
                             if current is not None else None),
            "before_content": previous, "after_content": current,
            "unified_diff": diff,
            "model_visible": relative.startswith(("task-family/", "task-specific/", "global/")),
        })
    return changes


def _frontmatter(path: Path) -> tuple[dict[str, Any], str]:
    text = path.read_text()
    if not text.startswith("---"):
        raise ValueError(f"RPent Memory draft lacks frontmatter: {path}")
    end = text.find("\n---", 3)
    if end < 0:
        raise ValueError(f"RPent Memory draft has unterminated frontmatter: {path}")
    metadata = yaml.safe_load(text[3:end])
    if not isinstance(metadata, dict):
        raise ValueError(f"RPent Memory frontmatter is not a mapping: {path}")
    return metadata, text[end + 4:].lstrip()


def _load_execution_evidence(run: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    states_path = run / "states" / "states.json"
    audits_path = run / "states" / "execution_audits.jsonl"
    if not states_path.is_file() or not audits_path.is_file():
        raise FileNotFoundError("Memory production requires states and execution audits")
    state_payload = json.loads(states_path.read_text())
    states = state_payload.get("steps") if isinstance(state_payload, dict) else None
    if not isinstance(states, list):
        raise ValueError("states.json has no steps list")
    audits: list[dict[str, Any]] = []
    for line_number, line in enumerate(audits_path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"execution audit line {line_number} is not an object")
        audits.append(value)
    return states, audits


def _validate_task_family_metadata(metadata: dict[str, Any], *, suite: str,
                                   regime: str, task: str,
                                   task_language: str) -> None:
    expected = {
        "scope": "task-family", "suite": suite, "regime": regime,
        "task_id": task,
        "task_language": task_language, "confidence": "single-shot",
    }
    mismatches = {key: {"expected": value, "actual": metadata.get(key)}
                  for key, value in expected.items() if metadata.get(key) != value}
    if mismatches:
        raise ValueError(f"task-family frontmatter mismatch: {mismatches}")


def _write_native_recipe(run: Path, *, cell_tag: str,
                         audits: list[dict[str, Any]]) -> Path:
    """Export RPent's replay recipe from actual executed robot commands."""
    executed = [row for row in audits
                if row.get("dispatch_completed") and row.get("resolved_primitive")]
    if not executed:
        raise ValueError("solved run has no executed Primitive audit")
    recipe_path = run / f"{cell_tag}_recipe.jsonl"
    recipe_path.write_text("".join(
        json.dumps({"action": "execute_primitive", **row["resolved_primitive"]},
                   ensure_ascii=False) + "\n"
        for row in executed
    ))
    return recipe_path


def _validate_native_task_audit(path: Path) -> dict[str, Any]:
    """Keep the Agent-authored RPent audit concise without imposing a schema."""
    if not path.is_file():
        raise FileNotFoundError("solved run requires an Agent-authored task audit")
    if path.stat().st_size > 16 * 1024:
        raise ValueError("task-specific audit must stay concise and reference raw evidence")
    value = json.loads(path.read_text())
    if not isinstance(value, dict) or not value:
        raise ValueError("task-specific audit must be a non-empty JSON object")
    raw_dump_keys = {
        "commanded_qpos_start", "commanded_qpos_end", "commanded_qpos_range",
        "observed_qpos_start", "observed_qpos_end", "observed_qpos_range",
        "robot_motion_summary", "planner_stats", "robot_state",
    }

    def keys(item: Any) -> set[str]:
        if isinstance(item, dict):
            return set(item) | {key for child in item.values() for key in keys(child)}
        if isinstance(item, list):
            return {key for child in item for key in keys(child)}
        return set()

    forbidden = sorted(keys(value) & raw_dump_keys)
    if forbidden:
        raise ValueError(
            "task-specific audit copied raw run evidence instead of references: "
            f"{forbidden}")
    return value


def _audit_producer_tools(messages: list[dict[str, Any]], *, required_reads: set[Path],
                          allowed_writes: set[Path]) -> dict[str, Any]:
    reads: set[Path] = set()
    writes: list[Path] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            arguments = block.get("input") or {}
            if block.get("name") == "read_text_file" and arguments.get("path"):
                reads.add(Path(arguments["path"]).resolve())
            if block.get("name") == "write_text_file" and arguments.get("path"):
                writes.append(Path(arguments["path"]).resolve())
    missing = required_reads - reads
    if missing:
        raise ValueError(f"Memory producer did not read required evidence: {sorted(map(str, missing))}")
    allowed = {path.resolve() for path in allowed_writes}
    denied_attempts = sorted(str(path) for path in writes if path not in allowed)
    return {
        "required_reads_complete": True,
        "read_count": len(reads),
        "write_count": len(writes),
        "writes_declared_only": not denied_attempts,
        "write_authorization_enforced": True,
        "denied_write_attempts": denied_attempts,
    }


def _publish_task_family_experience(candidate: Path, *, task: str,
                                    native_path: Path, cell_tag: str,
                                    parent_manifest_sha256: str,
                                    merge: dict[str, Any],
                                    publish_task_family: bool = True) -> Path | None:
    """Refresh the release after RPent merged its one canonical family leaf.

    ``MemoryManager.merge_memory`` is the only body/evidence merge authority.
    Equal prose strengthens the canonical leaf; different prose is archived in
    ``_internal/conflicts`` without changing the published body.  This release
    step only binds the resulting canonical file and solved audit/recipe pair.
    """
    if publish_task_family:
        metadata, _ = _frontmatter(native_path)
        if metadata.get("scope") != "task-family" or str(metadata.get("task_id")) != task:
            raise ValueError("merged RPent task-family leaf does not match the AWAM task")
    manifest_path = candidate / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "awam-rpent-layered-memory-release-v5":
        raise ValueError("candidate is not an AWAM Memory v5 corpus")
    if task not in manifest.get("tasks", {}):
        raise ValueError(f"task is absent from candidate release: {task}")
    task_entry = manifest["tasks"][task]
    family_relative = str(task_entry.get("task_family") or "")
    if not family_relative:
        raise ValueError(f"candidate task has no Task Family leaf: {task}")
    destination = candidate / family_relative
    if not destination.is_file():
        raise FileNotFoundError(f"candidate Task Family leaf is missing: {destination}")
    if publish_task_family:
        if destination.resolve() != native_path.resolve():
            raise ValueError(
                "RPent canonical Task Family does not match the released path")
        manifest.setdefault("artifacts_sha256", {})[family_relative] = _sha(destination)
    native_audit = candidate / "task-specific" / f"{cell_tag}.json"
    native_recipe = candidate / "task-specific" / f"{cell_tag}_recipe.jsonl"
    if not native_audit.is_file() or not native_recipe.is_file():
        raise ValueError("native RPent solved audit/recipe pair was not published")
    for key in ("rollout_references", "references"):
        values = task_entry.setdefault(key, [])
        if cell_tag not in values:
            values.append(cell_tag)
            values.sort()
    for path in (native_audit, native_recipe):
        path_relative = str(path.relative_to(candidate))
        manifest["artifacts_sha256"][path_relative] = _sha(path)
    # A native RPent conflict is an archived proposal, not published Memory.
    # The canonical leaf may still have received evidence metadata because that
    # is RPent's native merge behavior, but its prose remains byte-identical.
    family_outcome = (
        "CONFLICT_PENDING_REVIEW" if int(merge.get("conflicts") or 0) else
        "CANONICAL_CREATED" if int(merge.get("task-family") or 0) else
        "CANONICAL_EVIDENCE_STRENGTHENED" if int(merge.get("evidence") or 0) else
        "CANONICAL_UNCHANGED"
    )
    parent_version = str(manifest.get("release_version") or "unknown")
    parent_release_id = str(manifest.get("release_id") or "unknown")
    manifest["parent_release"] = {
        "release_version": parent_version,
        "release_id": parent_release_id,
        "manifest_sha256": parent_manifest_sha256,
    }
    version_cell = cell_tag.replace("_", "-")
    manifest["release_version"] = f"{parent_version}+candidate.{version_cell}"
    manifest["release_id"] = f"{parent_release_id}--candidate-{cell_tag}"
    manifest["candidate_cell"] = cell_tag
    manifest["task_family_update"] = {
        "outcome": family_outcome,
        "canonical_path": family_relative,
        "conflict_count": int(merge.get("conflicts") or 0),
        "body_append_performed": False,
    }
    manifest["status"] = "CANDIDATE_NOT_EFFECTIVENESS_VALIDATED"
    manifest["effectiveness_status"] = "NOT_RUN"
    fingerprint_payload = json.dumps(
        manifest["artifacts_sha256"], sort_keys=True, separators=(",", ":"))
    manifest["declared_content_sha256"] = hashlib.sha256(
        fingerprint_payload.encode()).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return native_path


def produce_memory_from_run(
    *, inference_loop: ApiAgentLoop, model: Any, run_dir: Path,
    candidate_corpus: Path, cell_tag: str,
    task: str, task_language: str, suite: str = "bicoord",
    regime: str = "prior", max_turns: int = 20,
) -> dict[str, Any]:
    """Run a post-inference RPent Agent, then native-merge its inbox cell."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", cell_tag):
        raise ValueError("cell_tag must be lowercase and filesystem-safe")
    run = Path(run_dir).resolve()
    candidate = Path(candidate_corpus).resolve()
    try:
        active_output = get_output_dir()
    except AssertionError:
        init_output_dir(run)
    else:
        if active_output.resolve() != run:
            init_output_dir(run)
    evaluation_path = run / "evaluation.json"
    if not evaluation_path.is_file():
        raise FileNotFoundError("Memory production requires evaluation.json")
    evaluation = json.loads(evaluation_path.read_text())
    solved = evaluation.get("success")
    if type(solved) is not bool:
        raise ValueError("evaluation.json lacks authoritative boolean success")
    if not inference_loop.native_message_history or not inference_loop.conversation_id:
        raise ValueError("Memory production requires the executing RPent conversation")
    inference_model = inference_loop.model
    delegate = getattr(inference_model, "delegate", inference_model)
    if getattr(delegate, "model_name", None) != getattr(model, "model_name", None):
        raise ValueError("Memory producer must use the executing Planner model identity")
    states, audits = _load_execution_evidence(run)
    if solved and (not states or not audits):
        raise ValueError("solved Memory production requires executed state/audit evidence")
    parent_manifest_path = candidate / "release_manifest.json"
    parent_manifest_sha256 = _sha(parent_manifest_path)
    inbox = candidate / "_internal" / "inbox" / cell_tag
    if inbox.exists():
        raise FileExistsError(f"RPent inbox cell already exists: {inbox}")
    inbox.mkdir(parents=True)
    task_family_id = f"task-family_{suite}_{regime}_t{task}"
    final_draft = inbox / f"task-family_{cell_tag}_draft.md"
    task_audit_path = run / f"{cell_tag}.json"
    wip_path = inbox / "wip" / "notes.md"
    manager = _InboxOnlyMemoryManager(
        candidate, inbox_cell_tag=cell_tag,
        allowed_writes=({final_draft, task_audit_path} if solved else {wip_path}))
    tracked_paths = [
        "release_manifest.json",
        f"task-family/{task_family_id}.md",
        f"task-specific/{cell_tag}.json",
        f"task-specific/{cell_tag}_recipe.jsonl",
        f"_internal/merged/{cell_tag}/task-family_{cell_tag}_draft.md",
        f"_internal/conflicts/{task_family_id}__from_{cell_tag}.md",
        f"_internal/inbox/{cell_tag}/wip/notes.md",
    ]
    before = _text_snapshot(candidate, tracked_paths)
    user = json.dumps({
        "contract": MEMORY_PRODUCTION_CONTRACT,
        "run": {
            "evaluation": str(evaluation_path),
            "states": str(run / "states" / "states.json"),
            "execution_audits": str(run / "states" / "execution_audits.jsonl"),
            "environment_solved": solved,
        },
        "memory": {
            "root": str(candidate), "inbox": str(inbox),
            "wip": str(wip_path),
            "final_task_family_draft": str(final_draft),
            "task_specific_audit": str(task_audit_path),
            "task_family_id": task_family_id,
        },
        "identity": {
            "cell_tag": cell_tag, "suite": suite, "regime": regime,
            "task_id": task, "task_language": task_language,
        },
    }, ensure_ascii=False, sort_keys=True)
    toolkit = Toolkit(
        dashboard_events=NullDashboardEventSink(), memory=manager)
    result = inference_loop.continue_solve(
        system_prompt=MEMORY_PRODUCTION_SYSTEM_PROMPT,
        user_message=user, toolkit=toolkit, max_turns=max_turns, model=model)
    producer_messages = list(result.messages)
    claims: list[dict[str, Any]] = []
    validation_error: Exception | None = None
    for repair_attempt in range(3):
        validation_error = None
        try:
            if result.error:
                raise RuntimeError(f"RPent Memory production failed: {result.error}")
            if not result.finish_result:
                raise ValueError("RPent Memory producer did not call finish")
            finish_status = str(result.finish_result.get("status") or "").lower()
            if solved and finish_status != "success":
                raise ValueError("solved run requires RPent finish status=success")
            if not solved and finish_status == "success":
                raise ValueError("unsolved run cannot claim RPent finish success")
            top_level_drafts = sorted(inbox.glob("*.md"))
            if solved and top_level_drafts != [final_draft]:
                raise ValueError(
                    "solved run must produce exactly one supported task-family draft")
            if not solved and top_level_drafts:
                raise ValueError("unsolved run attempted to publish final Memory")
            if solved:
                _validate_native_task_audit(task_audit_path)
                draft_metadata, _ = _frontmatter(final_draft)
                _validate_task_family_metadata(
                    draft_metadata, suite=suite, regime=regime, task=task,
                    task_language=task_language)
                if (draft_metadata.get("evidence") or {}).get("cells") != [cell_tag]:
                    raise ValueError("task-family evidence.cells must contain this cell")
            break
        except (FileNotFoundError, ValueError) as exc:
            validation_error = exc
            if not solved or repair_attempt == 2:
                break
            repair_message = json.dumps({
                "contract": "awam-rpent-memory-draft-repair-v1",
                "rejected_reason": str(exc),
                "instruction": (
                    "Correct only task_specific_audit and final_task_family_draft. "
                    "Keep the audit concise RPent JSON with winning sequence, reasons, "
                    "observations, strategy_notes and raw evidence references; do not "
                    "copy qpos/TCP/state dumps. Keep the Family prose evidence-supported. "
                    "Do not write WIP, Primitive or Global files, then call finish."),
                "required_frontmatter": {
                    "scope": "task-family",
                    "suite": suite, "regime": regime, "task_id": task,
                    "task_language": task_language, "confidence": "single-shot",
                    "evidence": {
                        "cells": [cell_tag], "attempts": 1,
                    },
                    "related": [],
                },
                "final_task_family_draft": str(final_draft),
                "task_specific_audit": str(task_audit_path),
            }, ensure_ascii=False)
            result = inference_loop.continue_solve(
                system_prompt=MEMORY_PRODUCTION_SYSTEM_PROMPT,
                user_message=repair_message, toolkit=toolkit,
                max_turns=max_turns, model=model)
            producer_messages.extend(result.messages)
    if validation_error is not None:
        raise validation_error
    conversation_path = run / "memory_production_conversation.json"
    conversation_path.write_text(json.dumps({
        "schema": "awam-rpent-memory-production-conversation-v1",
        "contract": MEMORY_PRODUCTION_CONTRACT,
        "conversation_id_sha256": hashlib.sha256(
            inference_loop.conversation_id.encode()).hexdigest(),
        "system_prompt_sha256": hashlib.sha256(
            MEMORY_PRODUCTION_SYSTEM_PROMPT.encode()).hexdigest(),
        "submitted_user_message": user,
        "messages": producer_messages,
        "finish_result": result.finish_result,
        "error": result.error,
    }, indent=2, ensure_ascii=False, default=str) + "\n")
    tool_audit = _audit_producer_tools(
        producer_messages,
        required_reads={evaluation_path, run / "states/states.json",
                        run / "states/execution_audits.jsonl"},
        allowed_writes=({final_draft, task_audit_path} if solved else {wip_path}),
    )
    if solved:
        _validate_native_task_audit(task_audit_path)
        _write_native_recipe(run, cell_tag=cell_tag, audits=audits)
    merge = manager.merge_memory(cell_tag=cell_tag, run_state_dir=run, solved=solved)
    projected = None
    if solved:
        native = candidate / "task-family" / f"{task_family_id}.md"
        if not native.is_file():
            raise ValueError("RPent merge did not publish the task-family leaf")
        projected = _publish_task_family_experience(
            candidate, task=task, native_path=native, cell_tag=cell_tag,
            parent_manifest_sha256=parent_manifest_sha256, merge=merge)
    changes = _published_changes(before, candidate)
    family_outcome = (
        "CONFLICT_PENDING_REVIEW" if int(merge.get("conflicts") or 0) else
        "CANONICAL_CREATED" if int(merge.get("task-family") or 0) else
        "CANONICAL_EVIDENCE_STRENGTHENED" if int(merge.get("evidence") or 0) else
        "NOT_APPLICABLE"
    )
    manifest = {
        "schema": "awam-rpent-native-memory-production-v4",
        "status": ("MERGED_CANDIDATE_NOT_EFFECTIVENESS_VALIDATED" if solved
                   else "UNSOLVED_WIP_ONLY"),
        "cell_tag": cell_tag, "task": task, "environment_solved": solved,
        "source": {"evaluation": project_path(evaluation_path),
                   "evaluation_sha256": _sha(evaluation_path),
                   "conversation": project_path(conversation_path),
                   "conversation_sha256": _sha(conversation_path)},
        "producer": getattr(model, "model_name", type(model).__name__),
        "conversation_continuation": {
            "native_history": True,
            "conversation_id_sha256": hashlib.sha256(
                inference_loop.conversation_id.encode()).hexdigest(),
            "same_model_identity": True,
        },
        "producer_contract_sha256": hashlib.sha256(
            MEMORY_PRODUCTION_SYSTEM_PROMPT.encode()).hexdigest(),
        "rpent_finish": result.finish_result,
        "producer_tool_audit": tool_audit,
        "rpent_merge": merge,
        "task_family_update": {
            "outcome": family_outcome,
            "body_append_performed": False,
            "active_memory_changed": family_outcome == "CANONICAL_CREATED",
        },
        "published_task_family": (
            project_path(projected)
            if projected and family_outcome != "CONFLICT_PENDING_REVIEW" else None),
        "conflict_task_family": (
            project_path(candidate / "_internal" / "conflicts" /
                         f"{task_family_id}__from_{cell_tag}.md")
            if family_outcome == "CONFLICT_PENDING_REVIEW" else None),
        "validated_claims": claims,
        "published_changes": changes,
        "effectiveness_validated": False,
    }
    (run / "memory_production_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


__all__ = [
    "MEMORY_PRODUCTION_CONTRACT", "MEMORY_PRODUCTION_SYSTEM_PROMPT",
    "produce_memory_from_run",
]
