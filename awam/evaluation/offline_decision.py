"""One-decision RPent replay with fixed expert history and private references.

No robot or WAM is loaded. Each case ends at the first physical-tool intention,
including rejected calls; no expert future is appended after a prediction.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
import multiprocessing
from pathlib import Path
import time
from typing import Any
from jsonschema import Draft202012Validator

from pydantic_ai.messages import BinaryContent, ModelMessagesTypeAdapter
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.api_loop import ApiAgentLoop
from rpent.tools import ToolResult
from rpent.utils.logging import init_output_dir

from awam.contracts.common import canonical_hash, file_sha256, project_path
from awam.adapters.robodojo.catalog import load_memory_conditions
from awam.evaluation.episode import PLANNER_MAX_OUTPUT_TOKENS
from awam.memory.layered import LayeredPlannerMemory
from awam.planner.models.api import ApiPlannerConfig, NativeAuditedApiModel
from awam.planner.models.terminal import EnvironmentTerminalModel
from awam.planner.primitives import action_lane_models, PrimitiveConditionRegistry
from awam.planner.prompts import evaluation_prompt_variables, render_evaluation_prompts
from awam.planner.toolkit import HarnessVLAToolkit, execute_primitive_input_schema

PHYSICAL_TOOLS = {"execute_primitive", "recover", "reset"}


def _write(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n"
    )
    temporary.replace(path)


def _safe(value: Any) -> Any:
    if isinstance(value, BinaryContent):
        return {
            "media_type": value.media_type,
            "sha256": canonical_hash(value.data),
            "bytes": len(value.data),
        }
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    return value


def load_frozen(root: Path) -> tuple[dict, list[dict]]:
    root = root.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        manifest.get("schema")
        not in {"awam-memory-offline-cases/v1", "awam-memory-offline-cases/v2"}
        or manifest.get("split") != "development"
    ):
        raise ValueError("offline evaluation requires frozen development cases")
    for relative, expected in manifest["artifacts_sha256"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or file_sha256(path) != expected:
            raise ValueError(f"frozen input hash/path mismatch: {relative}")
    cases = [
        json.loads(line) for line in (root / "cases.jsonl").read_text().splitlines()
    ]
    if len(cases) != manifest["case_count"] or len(
        {case["case_id"] for case in cases}
    ) != len(cases):
        raise ValueError("frozen case count/identity mismatch")
    for case in cases:
        digest = case["case_sha256"]
        if (
            canonical_hash({k: v for k, v in case.items() if k != "case_sha256"})
            != digest
        ):
            raise ValueError("frozen case content mismatch")
        if (
            case["split"] != "development"
            or case["current"]["frame"] != case["frame"]
            or any(item["frame"] >= case["frame"] for item in case["history"])
        ):
            raise ValueError("offline case leaks current/future expert evidence")
        segment_observations = []
        for segment in case.get("expert_segments", []):
            start, end = segment["interval"]
            if (
                not 0 <= start <= end < case["frame"]
                or segment["start"]["frame"] != start
                or segment["end"]["frame"] != end
            ):
                raise ValueError("expert segment leaks current/future evidence")
            if (
                segment.get("origin") != "DATASET_EXPERT_RECORD"
                or segment.get("execution_status") != "UNKNOWN"
                or segment.get("completion_status") != "UNVERIFIED"
                or segment.get("runtime_call_count") is not None
            ):
                raise ValueError(
                    "expert annotations cannot claim runtime execution/completion"
                )
            segment_observations.extend([segment["start"], segment["end"]])
        if manifest["schema"].endswith("/v2") and "expert_segments" not in case:
            raise ValueError("v2 case lacks expert segment evidence")
        for observation in [*case["history"], case["current"], *segment_observations]:
            if set(observation["images"]) != {"head", "left_wrist", "right_wrist"}:
                raise ValueError("offline observation lacks synchronized triplet")
            if any(
                name not in manifest["artifacts_sha256"]
                for name in observation["images"].values()
            ):
                raise ValueError("offline image is not hash-bound")
    return manifest, cases


def history_content(case: dict, root: Path, initial_user: str) -> list:
    """Native SDK user content; no reconstructed or fabricated tool history."""
    content: list = [initial_user]
    content.append(
        "OFFLINE DECISION DIAGNOSTIC: The following are fixed recorded expert observations and past intentions, "
        "not actions chosen by you. They supply past context only. Source intention and annotation timing are "
        "not physical completion evidence. The current observation is available through view_env_state(step=0). "
        "Choose one next action from that current observation and the enabled Memory. "
        "The diagnostic records the first robot-tool intention without executing it."
    )
    if "expert_segments" in case:
        content.append(
            "DATASET EXPERT SEGMENTS: annotation parameters and start/end observations follow. "
            "No runtime execution log is available: call count and executed rows are unknown. "
            "Annotation endpoint is not successful completion. These are user-supplied expert records, not your assistant/tool history."
        )
        observations = {}
        for segment in case["expert_segments"]:
            metadata = {
                key: value
                for key, value in segment.items()
                if key not in {"start", "end"}
            }
            content.append(json.dumps(metadata, ensure_ascii=False))
            for key in ("start", "end"):
                observation = segment[key]
                observations[observation["frame"]] = observation
        historical_observations = [
            observations[frame] for frame in sorted(observations)
        ]
    else:
        historical_observations = case["history"]
    for observation in historical_observations:
        text = {
            "recorded_frame": observation["frame"],
            "robot_observables": observation["snapshot"]["robot_observables"],
        }
        if observation.get("expert_action"):
            text["past_expert_intention"] = observation["expert_action"]
        content.append(json.dumps(text, ensure_ascii=False))
        for view in ("head", "left_wrist", "right_wrist"):
            content.append(f"Recorded frame {observation['frame']}: {view}")
            content.append(
                BinaryContent(
                    data=(root / observation["images"][view]).read_bytes(),
                    media_type="image/png",
                )
            )
    content.append(
        f"End of recorded past context. Current recorded frame: {case['frame']}. Begin with the current observation and enabled Memory reads."
    )
    return content


class OfflineDecisionToolkit(HarnessVLAToolkit):
    """Use production schemas/resolution; capture a decision instead of motion."""

    def __init__(self, **kwargs):
        self.decisions: list[dict] = []
        self.tool_audit: list[dict] = []
        super().__init__(**kwargs)

    def execute_tool(self, name: str, input_dict: dict) -> ToolResult:
        if name in PHYSICAL_TOOLS:
            if self.decisions:
                return ToolResult(
                    data={
                        "error": "offline case already recorded its first decision; no robot action was executed"
                    }
                )
            self.decisions.append({"tool": name, "arguments": input_dict})
        result = super().execute_tool(name, input_dict)
        record = {
            "tool": name,
            "arguments": input_dict,
            "error": result.data.get("error"),
        }
        if name == "read_text_file":
            path = Path(input_dict.get("path", ""))
            if not path.is_absolute():
                path = self.memory.root / path
            path = path.resolve()
            if (
                path.is_relative_to(self.memory.root.resolve())
                and path.is_file()
                and not result.is_error
            ):
                record.update(
                    path=project_path(path),
                    sha256=file_sha256(path),
                    characters=len(path.read_text()),
                    max_chars=input_dict.get("max_chars", 40000),
                )
        self.tool_audit.append(record)
        return result


def diagnose(
    case: dict,
    decision: dict | None,
    registry: PrimitiveConditionRegistry,
    reads: list[dict],
    error: str | None = None,
) -> dict:
    reference = case["reference"]
    expected = reference["action"]

    def resolve(action):
        return registry.resolve(**action_lane_models(action))

    try:
        resolve(expected)
        reference_supported = True
    except (TypeError, ValueError):
        reference_supported = False
    result = {
        "case_id": case["case_id"],
        "task": case["task"],
        "episode": case["episode"],
        "frame": case["frame"],
        "reference": reference,
        "decision": decision,
        "reference_train_supported": reference_supported,
        "reference_match": False,
        "registry_resolved": False,
        "canonical_instruction": None,
        "error": error,
        "read_memory": reads,
        "mismatch_fields": [],
        "manual_review_required": True,
        "memory_causality": "UNDETERMINED",
        "physical_completion": "UNVERIFIED",
    }
    if error:
        result["classification"] = "INFRASTRUCTURE_OR_MODEL_ERROR"
    elif decision is None:
        result["classification"] = "NO_DECISION_WITHIN_REQUEST_BUDGET"
    elif decision["tool"] != "execute_primitive":
        result["classification"] = "RECOVERY_OR_RESET_REQUIRES_REVIEW"
    elif not Draft202012Validator(execute_primitive_input_schema()).is_valid(
        decision["arguments"]
    ):
        result["classification"] = "MODEL_TOOL_SCHEMA_ERROR"
        result["schema_errors"] = [
            issue.message
            for issue in Draft202012Validator(
                execute_primitive_input_schema()
            ).iter_errors(decision["arguments"])
        ]
        # Keep a gateway's stringified nested objects visible for diagnosis,
        # never convert them into an accepted runtime call or an exact-match pass.
        interpreted = dict(decision["arguments"])
        for side in ("left", "right", "dual_arm"):
            if isinstance(interpreted.get(side), str):
                try:
                    interpreted[side] = json.loads(interpreted[side])
                except ValueError:
                    pass
        if Draft202012Validator(execute_primitive_input_schema()).is_valid(interpreted):
            result["interpreted_action_for_review_only"] = interpreted
            try:
                intended = resolve(interpreted)
                result["interpreted_instruction_for_review_only"] = intended.instruction
                result["interpreted_reference_match_for_review_only"] = (
                    intended.instruction == reference["instruction"]
                )
            except (TypeError, ValueError):
                pass
    else:
        arguments = decision["arguments"]
        for side in ("left", "right", "dual_arm"):
            actual_lane, expected_lane = arguments.get(side), expected.get(side)
            if bool(actual_lane) != bool(expected_lane):
                result["mismatch_fields"].append(f"{side}.active")
            elif actual_lane:
                for field in sorted(set(actual_lane) | set(expected_lane)):
                    if actual_lane.get(field) != expected_lane.get(field):
                        result["mismatch_fields"].append(f"{side}.{field}")
        try:
            resolved = resolve(arguments)
            result.update(
                registry_resolved=True,
                canonical_instruction=resolved.instruction,
                reference_match=resolved.instruction == reference["instruction"],
            )
            result["classification"] = (
                "REFERENCE_MATCH"
                if result["reference_match"]
                else "ALTERNATIVE_ACTION_REQUIRES_REVIEW"
            )
        except (TypeError, ValueError) as exc:
            result.update(classification="UNRESOLVED_ACTION", resolution_error=str(exc))
    if not reference_supported:
        result["reference_capability_gap"] = (
            "HELD_OUT_REFERENCE_ABSENT_FROM_TRAIN_CAPABILITIES; do not attribute this gap to Memory alone"
        )
    result["possible_memory_sections"] = []
    for read in reads:
        path = Path(read.get("path", ""))
        if not read.get("error") and path.is_file():
            for number, line in enumerate(path.read_text().splitlines(), 1):
                if line.startswith("## "):
                    result["possible_memory_sections"].append(
                        {
                            "path": read["path"],
                            "line": number,
                            "heading": line[3:],
                            "status": "READ_FILE_SECTION_NOT_CAUSAL_ATTRIBUTION",
                        }
                    )
    return result


def evaluate_case(
    case: dict,
    frozen: Path,
    memory_root: Path,
    output: Path,
    model: Any,
    *,
    max_requests: int = 12,
    timeout: float = 180,
) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    init_output_dir(output)
    memory = LayeredPlannerMemory(memory_root, benchmark="robodojo")
    memory.verify_integrity()
    paths = memory.materialize_for_rpent(output / "memory", task=case["task"])
    # Match online inference: capabilities come from the selected published
    # train-only Memory, never held-out annotations in the recorded dataset.
    steps = load_memory_conditions(memory_root, case["task"])
    registry = PrimitiveConditionRegistry(steps)
    variables = evaluation_prompt_variables(
        task=case["task"],
        task_language=case["task_instruction"],
        benchmark="robodojo",
        seed=case["episode"],
        task_config="recorded_development",
        checkpoint="not_loaded_offline_decision",
        memory_dir=paths.root,
        task_family=paths.task_family or "disabled",
        task_specific="disabled",
        task_recipe="disabled",
        memory_index=paths.memory_index or "disabled",
        global_memory=", ".join(map(str, paths.global_memory)) or "disabled",
    )
    system, user, prompt_audit = render_evaluation_prompts(variables)

    def snapshot():
        observation = case["current"]
        result = dict(observation["snapshot"])
        for name, key in (
            ("head", "_image_bytes"),
            ("left_wrist", "_image_cam_bytes"),
            ("right_wrist", "_image_wrist_bytes"),
        ):
            result[key] = (frozen / observation["images"][name]).read_bytes()
        return result

    def no_motion(*args):
        return {
            "executed_rows": 0,
            "failure_reason": "offline_intention_recorded_no_robot_execution",
        }

    toolkit = OfflineDecisionToolkit(
        steps=steps,
        execute_primitive=no_motion,
        output_dir=output / "states",
        capture_state=snapshot,
        task_success=lambda: False,
        recover_arms=no_motion,
        reset_arms=no_motion,
        memory_root=paths.root,
        task_language=variables["task_language"],
    )
    toolkit.configure_backend("robodojo")
    pin_memory = getattr(model, "pin_enabled_memory", None)
    if callable(pin_memory):
        pin_memory(paths.required_reads)

    def physical_intents():
        return [
            {"tool": call["name"], "arguments": call["arguments"]}
            for audit in getattr(model, "context_audits", [])
            for call in audit.get("accepted_tool_calls", [])
            if call["name"] in PHYSICAL_TOOLS
        ]

    loop = ApiAgentLoop(
        model=EnvironmentTerminalModel(
            model,
            lambda: False,
            lambda: bool(toolkit.decisions) or bool(physical_intents()),
        ),
        max_tokens=getattr(model, "max_output_tokens", PLANNER_MAX_OUTPUT_TOKENS),
        timeout_s=timeout,
        dashboard_events=NullDashboardEventSink(),
    )
    started = time.monotonic()
    try:
        # RPent passes native multimodal user content directly to PydanticAI.
        # No synthetic assistant/tool messages or model-predicted history enter it.
        result = loop.solve(
            system_prompt=system,
            user_message=history_content(case, frozen, user),
            toolkit=toolkit,
            max_turns=max_requests,
        )
        reads = [row for row in toolkit.tool_audit if row["tool"] == "read_text_file"]
        intents = physical_intents() or toolkit.decisions
        diagnostic = diagnose(
            case, intents[0] if intents else None, registry, reads, result.error
        )
        diagnostic.update(
            status="ERROR" if result.error else "EVALUATED",
            seconds=time.monotonic() - started,
            stats=result.stats,
            tools=toolkit.tool_audit,
            memory_enabled=True,
            history_sha256=canonical_hash(
                {
                    key: case[key]
                    for key in ("history", "expert_segments", "current")
                    if key in case
                }
            ),
            required_memory_files=[project_path(path) for path in paths.required_reads],
            memory_manifest_sha256=file_sha256(memory_root / "release_manifest.json"),
        )
        successful_paths = {row.get("path") for row in reads if not row.get("error")}
        diagnostic["missing_memory_reads"] = sorted(
            set(diagnostic["required_memory_files"]) - successful_paths
        )
        _write(output / "conversation.json", _safe(result.messages))
        _write(output / "prompt.json", prompt_audit)
        _write(output / "provider_audit.json", getattr(model, "context_audits", []))
        (output / "native_messages.json").write_bytes(
            ModelMessagesTypeAdapter.dump_json(
                loop.native_message_history or [], indent=2
            )
        )
        _write(output / "diagnosis.json", diagnostic)
        return diagnostic
    finally:
        loop.close()


def _worker(payload: dict) -> dict:
    case = payload["case"]
    output = Path(payload["output"])
    try:
        config = ApiPlannerConfig.from_yaml(payload["planner_config"])
        if payload.get("planner_model"):
            config = replace(config, model=payload["planner_model"])
        config.install_credentials()
        model = NativeAuditedApiModel.from_config(config, benchmark="robodojo")
        return evaluate_case(
            case,
            Path(payload["frozen"]),
            Path(payload["memory"]),
            output,
            model,
            max_requests=payload["max_requests"],
            timeout=payload["timeout"],
        )
    except Exception as exc:
        output.mkdir(parents=True, exist_ok=True)
        # Never persist provider exception bodies, which can contain headers or credentials.
        record = {
            "case_id": case["case_id"],
            "task": case["task"],
            "episode": case["episode"],
            "frame": case["frame"],
            "status": "ERROR",
            "error": type(exc).__name__,
            "classification": "INFRASTRUCTURE_OR_MODEL_ERROR",
            "reference": case["reference"],
            "decision": None,
            "reference_match": False,
            "registry_resolved": False,
            "manual_review_required": True,
            "memory_causality": "UNDETERMINED",
            "tools": [],
            "read_memory": [],
        }
        _write(output / "diagnosis.json", record)
        return record


def run(
    frozen: Path,
    memory: Path,
    planner_config: Path,
    output: Path,
    *,
    workers: int = 4,
    limit: int | None = None,
    max_requests: int = 12,
    timeout: float = 180,
    resume: bool = False,
    planner_model: str | None = None,
    case_selection: Path | None = None,
) -> dict:
    frozen, memory, planner_config, output = (
        path.resolve() for path in (frozen, memory, planner_config, output)
    )
    manifest, cases = load_frozen(frozen)
    corpus = LayeredPlannerMemory(memory, benchmark="robodojo")
    corpus.verify_integrity()
    if (
        corpus.manifest.get("source_release_manifest_sha256")
        != manifest["dataset_manifest_sha256"]
    ):
        raise ValueError("frozen cases and Memory use different datasets")
    if (
        workers < 1
        or max_requests < 1
        or timeout <= 0
        or (limit is not None and limit < 1)
    ):
        raise ValueError("invalid evaluation limits")
    if case_selection is not None:
        cases = select_cases(
            cases, file_sha256(frozen / "manifest.json"), case_selection
        )
    cases = cases if limit is None else cases[:limit]
    config = ApiPlannerConfig.from_yaml(planner_config)
    identity = {
        "schema": "awam-memory-offline-run/v1",
        "frozen": project_path(frozen),
        "cases_manifest_sha256": file_sha256(frozen / "manifest.json"),
        "memory": project_path(memory),
        "memory_manifest_sha256": file_sha256(memory / "release_manifest.json"),
        "planner_config_sha256": file_sha256(planner_config),
        "planner_model": planner_model or config.model,
        "source_sha256": {
            str(name): file_sha256(Path(__file__).resolve().parents[2] / name)
            for name in (
                "awam/evaluation/offline_decision.py",
                "awam/planner/toolkit.py",
                "awam/planner/primitives.py",
                "awam/planner/prompts.py",
                "awam/planner/models/api.py",
                "awam/memory/materialization.py",
            )
        },
        "case_ids": [case["case_id"] for case in cases],
        "max_requests": max_requests,
        "max_output_tokens": config.max_output_tokens,
        "timeout_seconds": timeout,
        "workers": workers,
        "robot_execution": False,
        "wam_loaded": False,
        "history": "fixed recorded expert past; independent one-decision cases; no predicted-history propagation",
        "memory_access": "RPent native read-only tools",
        "reference_grading": "exact annotation agreement is diagnostic, not unique action correctness",
    }
    if case_selection is not None:
        identity["case_selection"] = project_path(case_selection.resolve())
        identity["case_selection_sha256"] = file_sha256(case_selection)
    identity["memory_enabled"] = True
    path = output / "run_manifest.json"
    if path.exists():
        if not resume or json.loads(path.read_text()) != identity:
            raise ValueError(
                "existing run identity differs or --resume was not supplied"
            )
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    _write(path, identity)
    pending = []
    for case in cases:
        destination = output / "cases" / case["case_id"]
        if (destination / "diagnosis.json").exists():
            continue
        if destination.exists():
            raise ValueError(
                f"partial case requires explicit new run: {case['case_id']}"
            )
        pending.append(
            {
                "case": case,
                "frozen": str(frozen),
                "memory": str(memory),
                "planner_config": str(planner_config),
                "output": str(destination),
                "planner_model": planner_model,
                "max_requests": max_requests,
                "timeout": timeout,
            }
        )
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for future in as_completed([pool.submit(_worker, item) for item in pending]):
            record = future.result()
            print(
                json.dumps(
                    {
                        "case_id": record["case_id"],
                        "status": record["status"],
                        "classification": record["classification"],
                    }
                ),
                flush=True,
            )
    if (
        file_sha256(memory / "release_manifest.json")
        != identity["memory_manifest_sha256"]
    ):
        raise ValueError("formal Memory changed during the run")
    from awam.review.memory import report

    return report(frozen, output)


def select_cases(cases: list[dict], manifest_sha256: str, path: Path) -> list[dict]:
    """Apply an explicit, source-bound panel without changing frozen evidence."""
    selection = json.loads(path.read_text())
    if (
        selection.get("schema") != "awam-memory-offline-selection/v1"
        or selection.get("cases_manifest_sha256") != manifest_sha256
    ):
        raise ValueError("case selection schema/source mismatch")
    ids = selection.get("case_ids")
    if (
        not isinstance(ids, list)
        or not ids
        or not all(isinstance(item, str) for item in ids)
    ):
        raise ValueError("case selection requires non-empty string IDs")
    by_id = {case["case_id"]: case for case in cases}
    if len(set(ids)) != len(ids) or any(item not in by_id for item in ids):
        raise ValueError("case selection contains duplicate/unknown IDs")
    return [by_id[item] for item in ids]
