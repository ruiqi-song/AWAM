"""Run one AWAM episode through RPent's Agent/Toolkit lifecycle."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.api_loop import ApiAgentLoop
from rpent.utils.logging import init_output_dir

from awam.contracts.common import project_path
from awam.memory.layered import LayeredPlannerMemory
from awam.memory.materialization import MaterializedMemoryPaths
from awam.planner.models.terminal import EnvironmentTerminalModel
from awam.planner.prompts import AWAM_PROMPTS, evaluation_prompt_variables, render_evaluation_prompts
from awam.planner.toolkit import HarnessVLAToolkit


# One RPent turn emits ordinary prose plus one native tool call.
# User-specified per-response ceiling, independent of the physical step budget.
PLANNER_MAX_OUTPUT_TOKENS = 4096
DEFAULT_ROBOT_SYSTEM_PROMPT = AWAM_PROMPTS.render("system", variables={
    "task": "<task>",
    "memory_dir": "<memory_dir>",
    "task_audit": "<task_audit>",
    "task_recipe": "<task_recipe>",
    "primitive_memory": "<primitive_memory>",
})


@dataclass(frozen=True)
class ClosedLoopEvaluation:
    status: str
    success: bool
    error: str | None
    turns: int
    tool_calls: int
    output_dir: str
    stop_reason: str | None = None


def _task_text(value: Any, *, task_audit: Path | None = None) -> str:
    """Prefer a released semantic goal over an ID-only benchmark fallback."""
    if isinstance(value, str):
        text = value.strip()
    elif isinstance(value, (list, tuple)):
        text = "\n".join(item for item in value if isinstance(item, str)).strip()
    else:
        text = str(value).strip()
    if (text.startswith("Complete the benchmark task:")
            and task_audit is not None and task_audit.is_file()):
        payload = json.loads(task_audit.read_text())
        goal = payload.get("task_goal")
        if isinstance(goal, str) and goal.strip():
            return goal.strip()
    return text


def _prepare_memory(
    root: Path,
    *,
    task: str,
    layered_memory: LayeredPlannerMemory | None,
    enabled: bool,
) -> MaterializedMemoryPaths:
    """Publish the existing released recipe through RPent's read-only layout.

    This is a one-time format bridge at episode bootstrap, not online retrieval
    or policy projection. The Agent subsequently accesses it only through
    RPent's common file tools and MemoryManager authorization.
    """
    memory_root = root / "memory"
    if not enabled:
        memory_root.mkdir(parents=True, exist_ok=True)
        return MaterializedMemoryPaths(
            root=memory_root, reference_tag=None, task_audit=None,
            task_recipe=None, task_family=None,
            primitive_memory=None,
            memory_index=None, global_memory=(),
        )
    if layered_memory is not None and layered_memory.benchmark == 'real_robot':
        from awam.memory.materialization import materialize_real_memory
        return materialize_real_memory(layered_memory.root, memory_root, task)
    if layered_memory is not None:
        return layered_memory.materialize_for_rpent(
            memory_root, task=task)
    raise ValueError("enabled Memory requires a current native RPent release")


def evaluate_episode(
    *,
    model: Any,
    steps: Sequence[Any],
    execute_primitive: Callable[[Any], Any],
    task_success: Callable[[], bool],
    evaluation_stopped: Callable[[], bool] | None = None,
    recover_arms: Callable[[], Any] | None = None,
    reset_arms: Callable[[], Any] | None = None,
    observe_scene: Callable[[], Any] | None = None,
    output_dir: str | Path,
    task_instruction: Any,
    capture_state: Callable[[], Mapping[str, Any]] | None = None,
    max_turns: int | None = None,
    early_end_continuations: int = 0,
    system_prompt: str | None = None,
    task: str = "",
    benchmark: str = "bicoord",
    layered_memory: LayeredPlannerMemory | None = None,
    memory_enabled: bool = False,
    toolkit_factory: Callable[..., HarnessVLAToolkit] = HarnessVLAToolkit,
    execution_steps: int = 28,
    execution_frequency_hz: int | None = None,
    runtime_capabilities: str | None = None,
    timeout_seconds: float | None = None,
    seed: int = 0,
    task_config: str = "demo_clean",
    checkpoint_identity: str = "PrimitiveWAM",
    capture_primitive_facts: Callable[[Any], Any] | None = None,
    evaluate_primitive_completion: Callable[[Any, Any, Any], Mapping[str, Any]] | None = None,
    post_episode_memory: Callable[[ApiAgentLoop, Any, Path, ClosedLoopEvaluation], None]
    | None = None,
) -> ClosedLoopEvaluation:
    """Evaluate with RPent ApiAgentLoop, Toolkit, Memory, and compaction."""
    if benchmark in {"robodojo", "real_robot"} and (not memory_enabled or layered_memory is None):
        raise ValueError(f"{benchmark} requires the complete released Memory")
    if layered_memory is not None and benchmark in {"bicoord", "robodojo", "real_robot"}:
        layered_memory.require_benchmark(benchmark)
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    init_output_dir(root)
    memory_paths = _prepare_memory(
        root, task=task or "task",
        layered_memory=layered_memory,
        enabled=memory_enabled,
    )
    variables = evaluation_prompt_variables(
        benchmark=benchmark,
        task=task or "task", task_language=_task_text(
            task_instruction, task_audit=memory_paths.task_audit),
        seed=seed,
        task_config=task_config,
        checkpoint=checkpoint_identity,
        memory_dir=memory_paths.root,
        task_specific=(", ".join(str(p) for p in memory_paths.task_experiences
                                  if p.suffix == ".json")
                       or memory_paths.task_audit or "none available"),
        task_recipe=(", ".join(str(p) for p in memory_paths.task_experiences
                                if p.suffix == ".jsonl")
                     or memory_paths.task_recipe or "none available"),
        task_family=memory_paths.task_family or "disabled",
        primitive_memory=memory_paths.primitive_memory or "disabled",
        memory_index=memory_paths.memory_index or "disabled",
        global_memory=", ".join(map(str, memory_paths.global_memory)) or "disabled",
    )
    variables["execution_steps"] = execution_steps
    variables["execution_frequency_hz"] = execution_frequency_hz
    rendered_system, rendered_user, prompt_audit = render_evaluation_prompts(
        variables, system_override=system_prompt)
    if runtime_capabilities:
        import hashlib
        rendered_user += "\n\nCURRENT EPISODE CAPABILITIES\n" + runtime_capabilities
        prompt_audit["initial_user_sha256"] = hashlib.sha256(rendered_user.encode()).hexdigest()
        prompt_audit["initial_user_input"] = rendered_user
        (root / "runtime_capabilities.txt").write_text(runtime_capabilities)
    (root / 'prompt_audit.json').write_text(json.dumps(prompt_audit, ensure_ascii=False, indent=2))
    if hasattr(model, 'context_audits'):
        model.live_audit_path = root / 'planner_context_audits.json'
    record_requests = getattr(model, 'record_requests', None)
    if benchmark == 'robodojo' and callable(record_requests):
        record_requests(root / 'planner_requests')
    events = NullDashboardEventSink()
    toolkit = toolkit_factory(
        steps=steps,
        execute_primitive=execute_primitive,
        output_dir=root / "states",
        capture_state=capture_state,
        task_success=task_success,
        recover_arms=recover_arms,
        reset_arms=reset_arms,
        observe_scene=observe_scene,
        task_language=variables["task_language"],
        capture_primitive_facts=capture_primitive_facts,
        evaluate_primitive_completion=evaluate_primitive_completion,
        memory_root=memory_paths.root,
        dashboard_events=events,
        **({"execution_steps": execution_steps} if execution_steps != 28 else {}),
    )
    configure_backend = getattr(toolkit, 'configure_backend', None)
    if callable(configure_backend):
        configure_backend(benchmark)
    if benchmark == 'real_robot':
        from deploy.AWAM.AWAM.assets import write_planner_context
        from deploy.AWAM.AWAM.memory_store import RealMemory
        write_planner_context(
            root, system=rendered_system, user=rendered_user,
            memory=RealMemory(layered_memory.root),
            memory_paths=[p for p in [memory_paths.task_family, memory_paths.task_audit,
                          memory_paths.task_recipe, memory_paths.memory_index,
                          *memory_paths.global_memory] if p is not None],
            task=task, instruction=variables['task_language'],
            execution_steps=execution_steps, frequency_hz=execution_frequency_hz, tools=toolkit.list_tools())
    pin_memory = getattr(model, 'pin_enabled_memory', None)
    if callable(pin_memory):
        pin_memory(memory_paths.required_reads if memory_enabled else [])
    tools = {row.name for row in toolkit.list_tools()}
    if "judge_primitive_boundary" in tools:
        raise RuntimeError("RPent-native attention mode leaked a separate J tool")
    native_stopped = evaluation_stopped
    def evaluation_stopped():
        return bool(toolkit.fatal_execution_error) or bool(
            native_stopped and native_stopped())
    terminal_model = EnvironmentTerminalModel(
        model, toolkit.solved, evaluation_stopped,
        allow_blocked=benchmark != "real_robot")
    loop = ApiAgentLoop(
        model=terminal_model,
        output_validator=terminal_model.validate_output,
        max_tokens=getattr(model, "max_output_tokens", PLANNER_MAX_OUTPUT_TOKENS),
        timeout_s=timeout_seconds,
        dashboard_events=events,
    )
    result = loop.solve(
        system_prompt=rendered_system,
        user_message=rendered_user,
        toolkit=toolkit,
        max_turns=max_turns,
    )
    continuations = []
    total_turns = int(result.stats.get('turns_used', 0))
    total_calls = int(result.stats.get('tool_calls', 0))
    for attempt in range(early_end_continuations):
        if (result.error or toolkit.solved() or terminal_model.blocked_report
                or (evaluation_stopped and evaluation_stopped())):
            break
        # Continue the same RPent conversation; do not restart the episode or
        # reconstruct tool history. This opt-in is used by full-task RL only.
        continuations.append(dict(attempt=attempt+1, reason='assistant ended before environment boundary'))
        result = loop.continue_solve(system_prompt=rendered_system,
            user_message='The environment is still active. Continue the task using the current observations and supported tools until the environment stops.',
            toolkit=toolkit, max_turns=max_turns or 128)
        total_turns += int(result.stats.get('turns_used', 0))
        total_calls += int(result.stats.get('tool_calls', 0))
    if continuations:
        (root/'early_end_continuations.json').write_text(json.dumps(continuations, indent=2)+'\n')
    success = bool(toolkit.solved())
    error = toolkit.fatal_execution_error or result.error
    stop_reason = "execution_error" if toolkit.fatal_execution_error else None
    if not success and error is None:
        if terminal_model.blocked_report:
            stop_reason = "planner_reported_blocked"
            (root / "blocked_report.json").write_text(
                json.dumps(terminal_model.blocked_report, ensure_ascii=False, indent=2) + "\n")
        elif evaluation_stopped is not None and evaluation_stopped():
            stop_reason = "environment_or_action_budget_boundary"
        else:
            error = "planner ended before the environment terminal boundary"
    status = "success" if success else "error" if error else "failure"
    summary = ClosedLoopEvaluation(
        status=status,
        success=success,
        error=error,
        turns=total_turns,
        tool_calls=total_calls,
        output_dir=project_path(root),
        stop_reason=stop_reason,
    )
    (root / "evaluation.json").write_text(
        json.dumps({
            **asdict(summary),
            "architecture": "rpent-native-awam/v1",
            "benchmark": benchmark,
            "decision_protocol": "rpent_native_attention",
            "prompt_audit": prompt_audit,
            "planner": {
                "messages": result.messages,
                "stats": result.stats,
            },
            "memory": {
                "scope": "full",
                "root": project_path(memory_paths.root),
                "reference_tag": memory_paths.reference_tag,
                "task_audit": (project_path(memory_paths.task_audit)
                               if memory_paths.task_audit else None),
                "task_recipe": (project_path(memory_paths.task_recipe)
                                if memory_paths.task_recipe else None),
                "task_family": (project_path(memory_paths.task_family)
                                if memory_paths.task_family else None),
                "primitive_memory": (
                    project_path(memory_paths.primitive_memory)
                    if memory_paths.primitive_memory else None),
                "memory_index": (project_path(memory_paths.memory_index)
                                 if memory_paths.memory_index else None),
                "task_experiences": [project_path(path) for path in memory_paths.task_experiences],
                "task_specific_status": "loaded" if memory_paths.task_audit else "none_available",
                "global_memory": [project_path(path)
                                  for path in memory_paths.global_memory],
                "access": "rpent-common-file-tools-read-only",
            },
        }, indent=2, default=str) + "\n"
    )
    # The hook runs only after benchmark-native termination and persistence.
    # It receives this exact RPent loop so Memory construction can continue its
    # SDK-native history without changing the inference Prompt or robot Toolkit.
    try:
        if post_episode_memory is not None:
            # Preserve the native artifact store for RPent read_image during
            # the post-run continuation. It exposes saved evidence, no actions.
            loop.execution_state = toolkit.state
            post_episode_memory(loop, model, root, summary)
    finally:
        # ApiAgentLoop retains one sync event loop so an API provider/client can
        # continue the exact conversation after inference. Close it only after
        # the optional Memory-production continuation has finished.
        loop.close()
    return summary
