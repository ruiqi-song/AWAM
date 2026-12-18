"""Learn observation experience through the executing RPent Agent's continuation.

Drafts remain in native inboxes until independent visual/behavioral validation.
No robot policy, successful recipe, or expert corpus is rewritten here.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from rpent.dashboard.events import NullDashboardEventSink
from rpent.tools.toolkit import Toolkit
from rpent.tools.common import CommonTools
from rpent.tools.base import iter_tools
from rpent.utils.logging import init_output_dir
from pydantic_ai.messages import ModelMessagesTypeAdapter

from awam.contracts.common import project_path
from train_awam.memory.agent_learning import _InboxOnlyMemoryManager, _audit_producer_tools, _frontmatter, _load_execution_evidence, _validate_task_family_metadata


PROMPT = """You are the observation-memory continuation of the executing AWAM
Agent. The episode is finished. Use your original conversation and its actual
Head, Left Wrist, Right Wrist observations and measured robot facts, then read
evaluation.json, states.json, execution_audits.jsonl and the canonical Family.
Use only RPent common file tools. No further robot actions are available.

Learn only how to observe the physical completion of an executed Primitive.
Task success or failure neither proves nor disproves Primitive completion.
Expert phase changes, a command, action repetition and gripper setpoints are
not physical truth. Compare the Agent's original reason with the same lane's
post-action simulator verdict. Do not parse a change of Primitive as a verdict.
Check positive and negative evidence and existing Memory before proposing a
novel lesson. Simulator predicates may also have temporal/definition limits:
preserve uncertainty and flag suspected authority/alignment problems.

Write a concise review to the supplied wip/notes.md: outcome NO_LEARNING or
CANDIDATE, original judgment and reason, matching step/lane/verifier evidence,
observable counter-evidence, uncertainty and what held-out validation must test.
If there is no novel supported observable lesson, write NO_LEARNING and finish.
Missing/occluded images do not justify inventing visual evidence.

If supported, also write one native RPent task-family draft to the supplied
path. Use the supplied identity with confidence single-shot and evidence.cells.
Its body is 1-3 concise sentences describing an observable condition, how that
condition changes completion assessment, and an essential limitation. Preserve
existing expert strategy; do not write a new route, retry count, recovery plan,
task-specific audit/recipe, Primitive definition, or WAM capability score.
Use evidence.claims in YAML frontmatter for auditability; each claim contains
statement, audit_line (1-based), step_idx (actual post-action state index), lane
(left/right), primitive, simulator_verdict (complete/incomplete),
planner_assessment (quote the original expressed judgment, not an inferred one),
observable_evidence (what was actually visible/measured), and limitation.
Only cite dispatched, executed rows with a verified same-lane simulator verdict.
Unknown verdicts support review notes, not completion-rule claims. The review
and draft are candidates; writing them does not validate or publish a rule.
Use read_image(name="head_rgb.png", step=N), and matching left/right wrist
artifact names from states.json, to recheck the specific claimed post-action
observation. The native saved-image tool is available in this continuation.
Do not convert evaluator dwell counters into a new required number of chunks
or a repeat rule. A simulator verdict disagreement with no observable
distinction is an uncertainty/authority issue, not a new completion shortcut.
Do not copy the expert Family body into the draft; write only the new lesson.
The Family body must be usable from ordinary inference observations: private
simulator verdicts, dwell counters and contact flags are not returned to the
Planner. Keep those in evidence/notes, never as a runtime applicability trigger.
If the supported image/measurement cue is already in published Memory, use
NO_LEARNING; a predicate sampling disagreement alone is not a missing rule.
Finish with status success when the analysis is complete, even if the task
failed; this finish refers only to this post-episode analysis.
"""


def _save_native_checkpoint(loop, path: Path):
    """Persist SDK messages losslessly, including binary image content.

    The generic JSON transcript is for review, never a restore substitute.
    """
    history = loop.native_message_history
    payload = ModelMessagesTypeAdapter.dump_json(history)
    restored = ModelMessagesTypeAdapter.validate_json(payload)
    if ModelMessagesTypeAdapter.dump_json(restored) != payload:
        raise ValueError("native RPent history is not serialization-stable")
    path.write_bytes(payload)
    return {"path": project_path(path), "sha256": hashlib.sha256(payload).hexdigest(),
            "conversation_id": loop.conversation_id, "message_count": len(history)}


class _CloseOutToolkit(Toolkit):
    """Native common write/finish tools only; collection has already ended."""
    def _register_common_tools(self):
        self._memory.check_layout()
        for declaration in iter_tools(CommonTools(memory=self._memory)):
            if declaration.name in {"write_text_file", "finish"}:
                self.add_tool(declaration)


def _run_bounded_analysis(loop, model, manager, state, user, max_turns):
    """Reserve turns for writes/finish instead of letting image review use all."""
    if max_turns < 12:
        raise ValueError("analysis requires at least 12 turns including close-out")
    reserve = 8
    result = loop.continue_solve(
        system_prompt=PROMPT, user_message=user,
        toolkit=Toolkit(dashboard_events=NullDashboardEventSink(), memory=manager, state=state),
        max_turns=max_turns - reserve, model=model)
    messages = list(result.messages)
    close_out_used = False
    if not result.error and not result.finish_result:
        close_out_used = True
        # No state store: the SDK's native read_image cannot obtain more images.
        # Common file writes and finish still use native RPent declarations.
        result = loop.continue_solve(
            system_prompt=PROMPT + "\nCLOSE-OUT: image inspection has ended. No more image reads. "
                "Use already collected evidence; write concise notes now, write a draft only "
                "if supported, and call finish. Unresolved evidence means NO_LEARNING. "
                "Do not invent an observation or override a simulator verdict to finish.",
            user_message="Your remaining 8 turns are reserved for saving notes, an optional "
                "supported draft, and finish. Image access is closed; do not request it.",
            toolkit=_CloseOutToolkit(dashboard_events=NullDashboardEventSink(), memory=manager),
            max_turns=reserve, model=model)
        messages.extend(result.messages)
    return result, messages, close_out_used


def validate_observation_claims(metadata, states, audits):
    """Validate physical attribution, without pretending to validate visual prose."""
    claims = (metadata.get("evidence") or {}).get("claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError("observation draft requires evidence.claims")
    executed_states = [s for s in states if
                       (s.get("command") or {}).get("action") == "execute_primitive"]
    if len(executed_states) != len(audits):
        raise ValueError("cannot align execution audit rows to post-action states")
    for claim in claims:
        if not isinstance(claim, dict):
            raise ValueError("claim must be a mapping")
        line = claim.get("audit_line")
        if type(line) is not int or not 1 <= line <= len(audits):
            raise ValueError("invalid audit_line")
        audit, state = audits[line - 1], executed_states[line - 1]
        if not audit.get("dispatch_completed") or int(audit.get("executed_rows") or 0) < 1:
            raise ValueError("claim cites an unexecuted dispatch")
        if type(claim.get("step_idx")) is not int or claim["step_idx"] != state.get("step_idx"):
            raise ValueError("claim step does not match post-action audit")
        lane = claim.get("lane")
        if lane not in ("left", "right"):
            raise ValueError("claim requires one lane")
        primitive = (audit.get("resolved_primitive") or {}).get(lane) or {}
        if not primitive or claim.get("primitive") != primitive.get("primitive"):
            raise ValueError("claim Primitive does not match executed lane")
        evidence = audit.get("completion_evidence") or {}
        physical = (evidence.get("lanes") or {}).get(lane) or {}
        if physical.get("verified") is not True or type(physical.get("predicate_satisfied")) is not bool:
            raise ValueError("claim has no verified lane predicate")
        verdict = "complete" if physical["predicate_satisfied"] else "incomplete"
        if claim.get("simulator_verdict") != verdict:
            raise ValueError("claim contradicts simulator lane verdict")
        for key in ("statement", "planner_assessment", "observable_evidence", "limitation"):
            if not isinstance(claim.get(key), str) or not claim[key].strip():
                raise ValueError(f"claim requires {key}")
    return claims


def produce_primitive_observation_memory(
    *, inference_loop, model: Any, run_dir: Path, candidate_corpus: Path,
    cell_tag: str, task: str, task_language: str, suite="bicoord",
    regime="prior", max_turns=40,
):
    """Stage Agent-authored native drafts after either task outcome."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", cell_tag):
        raise ValueError("cell_tag must be lowercase and filesystem-safe")
    run, root = Path(run_dir).resolve(), Path(candidate_corpus).resolve()
    evaluation_path = run / "evaluation.json"
    evaluation = json.loads(evaluation_path.read_text())
    if type(evaluation.get("success")) is not bool:
        raise ValueError("missing authoritative task outcome")
    if not inference_loop.native_message_history or not inference_loop.conversation_id:
        raise ValueError("requires executing RPent conversation")
    original = getattr(inference_loop.model, "delegate", inference_loop.model)
    if getattr(original, "model_name", None) != getattr(model, "model_name", None):
        raise ValueError("requires executing Planner model identity")
    states, audits = _load_execution_evidence(run)
    inbox = root / "_internal/inbox" / cell_tag
    if inbox.exists():
        raise FileExistsError(inbox)
    family = root / "task-family" / f"task-family_{suite}_{regime}_t{task}.md"
    if not family.is_file():
        raise FileNotFoundError("expert Task Family required")
    inbox.mkdir(parents=True)
    notes = inbox / "wip/notes.md"
    draft = inbox / f"task-family_{cell_tag}_draft.md"
    manager = _InboxOnlyMemoryManager(root, inbox_cell_tag=cell_tag,
                                      allowed_writes={notes, draft})
    required = {evaluation_path, run / "states/states.json",
                run / "states/execution_audits.jsonl", family}
    init_output_dir(run)
    user = json.dumps({
        "read": [str(p) for p in sorted(required)],
        "notes": str(notes), "draft": str(draft),
        "identity": {"scope": "task-family", "suite": suite, "regime": regime,
                     "task_id": task, "task_language": task_language,
                     "confidence": "single-shot", "evidence": {"cells": [cell_tag]}},
    }, ensure_ascii=False)
    checkpoint_before = _save_native_checkpoint(
        inference_loop, run / "memory_production_native_before.json")
    result, messages, close_out_used = _run_bounded_analysis(
        inference_loop, model, manager, getattr(inference_loop, "execution_state", None),
        user, max_turns)
    checkpoint_after = _save_native_checkpoint(
        inference_loop, run / "memory_production_native_after.json")
    conversation = run / "memory_production_conversation.json"
    conversation.write_text(json.dumps({
        "messages": messages, "submitted_user_message": user,
        "system_prompt": PROMPT, "finish_result": result.finish_result,
        "error": result.error,
        "native_checkpoints": {"before": checkpoint_before, "after": checkpoint_after},
        "budget": {"total_turns": max_turns, "reserved_close_out_turns": 8,
                   "close_out_used": close_out_used},
    }, ensure_ascii=False, indent=2, default=str) + "\n")
    if result.error or not result.finish_result:
        raise RuntimeError(f"Primitive observation continuation incomplete: {result.error}")
    if not notes.is_file() or not notes.read_text().strip():
        raise ValueError("Agent must write review notes")
    tool_audit = _audit_producer_tools(messages, required_reads=required,
                                      allowed_writes={notes, draft})
    claims = []
    if draft.is_file():
        metadata, body = _frontmatter(draft)
        _validate_task_family_metadata(metadata, suite=suite, regime=regime,
                                       task=task, task_language=task_language)
        if (metadata.get("evidence") or {}).get("cells") != [cell_tag]:
            raise ValueError("draft must cite current cell")
        if not body.strip():
            raise ValueError("empty observation experience")
        if len(body) > 2000:
            raise ValueError("observation draft must be a concise new lesson, not a copied expert Family")
        claims = validate_observation_claims(metadata, states, audits)
    manifest = {
        "schema": "awam-primitive-observation-learning-v1",
        "status": "STAGED_NEEDS_VALIDATION" if claims else "NO_LEARNING",
        "learning_scope": "primitive_observation", "cell_tag": cell_tag,
        "task": task, "environment_solved": evaluation["success"],
        "producer": getattr(model, "model_name", None),
        "conversation_continuation": {"native_history": True, "same_model_identity": True},
        "native_checkpoints": {"before": checkpoint_before, "after": checkpoint_after},
        "close_out_used": close_out_used,
        "producer_tool_audit": tool_audit,
        "source": {"conversation": project_path(conversation),
                   "sha256": hashlib.sha256(conversation.read_bytes()).hexdigest()},
        "draft": project_path(draft) if claims else None,
        "draft_sha256": hashlib.sha256(draft.read_bytes()).hexdigest() if claims else None,
        "evidence_sha256": {project_path(p): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(required)},
        "review": project_path(notes), "validated_attributions": claims,
        "visual_support_validated": False, "effectiveness_validated": False,
        "task_family_update": {"outcome": "NOT_PUBLISHED", "active_memory_changed": False},
        "published_changes": [], "task_specific_updated": False,
    }
    (run / "memory_production_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def collect_observation_candidates(manifests: list[Path], output: Path):
    """Index native drafts by Primitive; preserve prose and contradictory evidence."""
    groups: dict[str, list[dict[str, Any]]] = {}
    cells: set[str] = set()
    sources = []
    for path in manifests:
        manifest = json.loads(path.read_text())
        if manifest.get("schema") != "awam-primitive-observation-learning-v1":
            raise ValueError(f"not an observation learning manifest: {path}")
        cell = manifest["cell_tag"]
        if cell in cells:
            raise ValueError(f"duplicate cell: {cell}")
        cells.add(cell)
        sources.append({"path": project_path(path),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "status": manifest["status"]})
        if manifest["status"] != "STAGED_NEEDS_VALIDATION":
            continue
        draft = Path(manifest["draft"])
        digest = hashlib.sha256(draft.read_bytes()).hexdigest()
        if digest != manifest.get("draft_sha256"):
            raise ValueError(f"observation draft drift: {draft}")
        for source, expected in manifest["evidence_sha256"].items():
            if hashlib.sha256(Path(source).read_bytes()).hexdigest() != expected:
                raise ValueError(f"observation evidence drift: {source}")
        for claim in manifest["validated_attributions"]:
            groups.setdefault(claim["primitive"], []).append({
                "cell": cell, "task": manifest["task"],
                "draft": project_path(draft), "draft_sha256": digest,
                "claim": claim,
            })
    payload = {"schema": "awam-primitive-observation-pool-v1",
               "sources": sources, "by_primitive": groups,
               "status": "NEEDS_INDEPENDENT_VISUAL_AND_HELD_OUT_VALIDATION",
               "effectiveness_validated": False, "published": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return payload
