"""Thin RPent Planner toolkit adapter for PrimitiveWAM.

RPent owns tool registration, argument validation, state capture, common file
tools, Memory access, and the agent lifecycle. This module owns only the AWAM
boundary: resolve one structured task-local Primitive condition to its canonical
PrimitiveWAM instruction, execute one 28-row call, and expose the observation.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, is_dataclass, replace
import io
import json
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence, TypedDict

from typing_extensions import NotRequired

from PIL import Image

from awam.contracts.common import require
from awam.execution.primitive_budget import PrimitiveCallBudget
from awam.planner.primitives import ControllerLaneCall, split_reset_lanes, controller_command
from awam.execution.tcp_trace import TcpMotionTrace
from awam.planner.primitives import (
    expand_shared_primitive,
    PrimitiveConditionRegistry,
    PrimitiveLaneCall,
    ResolvedCondition,
)
from rpent.dashboard.events import DashboardEventSink, NullDashboardEventSink
from rpent.memory.manager import MemoryManager
from rpent.session import EnvState
from rpent.tools import ToolResult, tool
from rpent.tools.toolkit import Toolkit


_CAMERAS = (
    ("head", "_image_bytes"),
    ("left_wrist", "_image_cam_bytes"),
    ("right_wrist", "_image_wrist_bytes"),
)

PRIMITIVE_EXECUTION_AUDIT_SCHEMA = "awam-primitive-execution-audit-v1"


class PrimitiveExecutionAudit(TypedDict):
    """Evaluator-private action record persisted in RPent StepRecord.result."""

    schema: str
    requested_primitive: dict[str, dict[str, Any] | None]
    resolved_primitive: dict[str, dict[str, Any] | None]
    canonical_instruction: str
    executed_rows: int
    dispatch_completed: bool
    primitive_completion: str
    completion_evidence: Any
    failure_reason: Any
    robot_motion_summary: Any
    operation_budget: NotRequired[dict]


class HarnessVLAToolkit(Toolkit):
    """PrimitiveWAM integration using RPent's unmodified Toolkit lifecycle."""

    def __init__(
        self,
        *,
        steps: Sequence[Any],
        execute_primitive: Callable[[Any], Any],
        output_dir: str | Path,
        capture_state: Callable[[], Mapping[str, Any]] | None = None,
        task_success: Callable[[], bool] | None = None,
        recover_arms: Callable[[], Any] | None = None,
        reset_arms: Callable[[], Any] | None = None,
        observe_scene: Callable[[], Any] | None = None,
        task_language: str | None = None,
        unresolved_action_resolver: Callable[
            [PrimitiveLaneCall | None, PrimitiveLaneCall | None],
            ResolvedCondition,
        ] | None = None,
        capture_primitive_facts: Callable[[ResolvedCondition], Any] | None = None,
        evaluate_primitive_completion: Callable[
            [ResolvedCondition, Any, Any], Mapping[str, Any]
        ] | None = None,
        memory_root: str | Path | None = None,
        execution_steps: int = 28,
        dashboard_events: DashboardEventSink | None = None,
    ) -> None:
        root = Path(output_dir).resolve()
        super().__init__(
            dashboard_events=dashboard_events or NullDashboardEventSink(),
            state=EnvState(root),
            memory=MemoryManager(Path(memory_root or root / "memory")),
        )
        # Success and physical budget boundaries belong to the environment.
        # Do not expose RPent's generic finish as a Planner-selected exit.
        self._tools.pop("finish", None)
        require(bool(steps), "HarnessVLA toolkit requires Primitive instructions")
        self._condition_registry = PrimitiveConditionRegistry(steps)
        require(execution_steps in {24, 25, 28}, "Unsupported execution prefix")
        self._execution_steps = execution_steps
        self._operation_budget = PrimitiveCallBudget(steps, execution_steps=execution_steps)
        self._tcp_trace = TcpMotionTrace()
        self._execute_primitive = execute_primitive
        self._capture_state = capture_state
        self._task_success = task_success or (lambda: False)
        self._unresolved_action_resolver = unresolved_action_resolver
        if (capture_primitive_facts is None) != (evaluate_primitive_completion is None):
            raise ValueError(
                "Primitive fact capture and completion evaluator must be configured together")
        self._capture_primitive_facts = capture_primitive_facts
        self._evaluate_primitive_completion = evaluate_primitive_completion
        self.fatal_execution_error: str | None = None
        self._action_phase = False
        self._observe_scene = observe_scene
        self._head_samples = []
        self._observation_directory = root
        self._recover_arms = recover_arms
        self._reset_arms = reset_arms
        self._task_language = task_language
        self._last_resolved: ResolvedCondition | None = None
        self._recovery_composition: dict[str, Any] | None = None
        self._last_public_robot_observables: dict[str, Any] | None = None
        self._execution_audit_path = root / "execution_audits.jsonl"
        self._posture_audit_path = root / "posture_audits.jsonl"

        declaration = self.execute_primitive
        schema = execute_primitive_input_schema()
        self.add_tool(replace(declaration, _input_schema=schema,
                              description=HarnessVLAToolkit.execute_primitive.description.replace("28-row", f"{execution_steps}-row")))
        self.add_tool(self.recover)
        self.add_tool(self.reset)
        self.add_tool(replace(self.observe, description=self.observe.description.replace("28 native rows", f"{execution_steps} native rows")))
        self.add_tool(self.view_env_state)
        self._capture_observation(
            command={"action": "initial_observation"},
            result={"success": True},
            elapsed_s=0.0,
        )

    def configure_backend(self, benchmark: str) -> None:
        """Expose only backend-supported controller fields to the Agent."""
        self._benchmark = benchmark
        if benchmark != 'bicoord':
            return
        from pydantic import create_model
        from awam.planner.primitives import BiCoordControllerLaneCall
        current = self._tools['execute_primitive']
        schema = create_model('BiCoordExecutePrimitiveArgs', __base__=current.args_schema,
            left=(PrimitiveLaneCall | BiCoordControllerLaneCall | None, None),
            right=(PrimitiveLaneCall | BiCoordControllerLaneCall | None, None))
        self._tools['execute_primitive'] = replace(current, args_schema=schema, description=execute_primitive_input_schema(benchmark='bicoord')['description'].replace('28-row', f'{self._execution_steps}-row'), _input_schema=execute_primitive_input_schema(benchmark='bicoord'))

    def tool_argument_retry(self, name: str, arguments: Mapping[str, Any], error: Any) -> str | None:
        """Explain structural reason placement only; never rewrite the action."""
        if name != "execute_primitive":
            return None
        nested = [f"{side}.reason" for side in ("left", "right", "dual_arm")
                  if isinstance(arguments.get(side), Mapping) and "reason" in arguments[side]]
        if nested:
            return ("Invalid argument location: " + ", ".join(nested) +
                    ". Move reason to the TOP LEVEL, beside left/right/dual_arm; "
                    "remove reason from the arm object and preserve the intended action fields.")
        if not isinstance(arguments.get("reason"), str) or not arguments["reason"].strip():
            return ("Missing or empty TOP-LEVEL reason. Add a nonempty reason beside "
                    "left/right/dual_arm and preserve the intended action fields.")
        return None

    def model_tool_result(self, name: str, result: ToolResult) -> ToolResult:
        """Compact action feedback only; recorded EnvState retains the complete log."""
        if name != "execute_primitive":
            return result
        observation_keys = {
            "step", "terminated", "truncated", "state", "artifacts",
            "image_order", "observation_frames", "image_samples",
        }
        data = {key: value for key, value in result.data.items()
                if key in observation_keys}
        feedback_log = result.data.get('log')
        feedback_record = feedback_log.get('result') if isinstance(feedback_log, Mapping) else None
        for key in ('physical_feedback', 'memory_feedback'):
            value = result.data.get(key)
            if value is None and isinstance(feedback_record, Mapping):
                value = feedback_record.get(key)
            if value is not None:
                from awam.execution.physical_review import public_physical_feedback, public_memory_feedback
                project = public_physical_feedback if key == 'physical_feedback' else public_memory_feedback
                data[key] = project(value)
        # Press motion evidence is collected from observed TCP samples, not action targets.
        trace = result.data.get('tcp_height_trace')
        if trace is None:
            log = result.data.get('log')
            recorded = log.get('result') if isinstance(log, Mapping) else None
            trace = recorded.get('tcp_height_trace') if isinstance(recorded, Mapping) else None
        if isinstance(trace, Mapping):
            data['tcp_height_trace'] = trace
        # This execution-owned control signal is required by Primitive Memory.
        # Preserve False as well as True; absence remains unknown. Full
        # execution diagnostics remain private.
        schedule = result.data.get("operation_schedule_complete")
        if not isinstance(schedule, bool):
            log = result.data.get("log")
            recorded = log.get("result") if isinstance(log, Mapping) else None
            schedule = recorded.get("operation_schedule_complete") if isinstance(recorded, Mapping) else None
        if isinstance(schedule, bool):
            data["operation_schedule_complete"] = schedule
        # Only explicit zero-row failures are declared unexecuted. Partial or
        # unknown execution must never be represented as a zero-motion rejection.
        recorded = result.data.get("log")
        recorded = recorded.get("result") if isinstance(recorded, Mapping) else None
        for feedback in (result.data, recorded):
            if not isinstance(feedback, Mapping):
                continue
            rows = feedback.get("executed_rows", feedback.get("executed_action_steps"))
            error = feedback.get("error")
            if type(rows) is int and rows == 0 and isinstance(error, str) and error.strip():
                data["execution_status"] = "not_executed"
                data["error"] = error.strip()[:500]
                break
        return ToolResult(data=data, images=result.images)

    @staticmethod
    def _native_dict(value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        if isinstance(value, Mapping):
            return dict(value)
        if is_dataclass(value):
            return asdict(value)
        return {"value": str(value)}

    @staticmethod
    def _with_visible_no_execution_error(payload: dict[str, Any]) -> dict[str, Any]:
        """Tell RPent when a requested physical tool performed no action."""
        failure = payload.get("failure_reason")
        executed_rows = int(
            payload.get("executed_rows")
            or payload.get("executed_action_steps")
            or 0
        )
        if failure and executed_rows == 0:
            payload["error"] = (
                f"{failure}; no robot action was executed, so this result "
                "provides no new action-effect evidence"
            )
        return payload

    @tool
    def execute_primitive(
        self,
        reason: str,
        left: PrimitiveLaneCall | ControllerLaneCall | None = None,
        right: PrimitiveLaneCall | ControllerLaneCall | None = None,
        dual_arm: PrimitiveLaneCall | None = None,
    ) -> ToolResult:
        """Execute one complete current arm composition. Manipulation lanes use one complete 28-row PrimitiveWAM chunk; object-free Reset, Recover and Observe lanes use controllers. Observe first returns both arms home with open grippers, then watches the external event. Recover returns both arms to the current complete Primitive first-chunk joint/gripper targets. Inspect the actual returned observations before choosing another action. Observe returns chronological Head samples without fresh Wrist views; manipulation and posture returns supply synchronized Head, Left Wrist and Right Wrist views when available. Unavailable post-action evidence does not establish a new physical relation. Each call specifies its complete current composition; omitted lanes do not inherit an earlier Primitive. A supported maintaining operation is active even without visible motion. Use the complete capability listed in Family; a lane inside a paired capability cannot be called alone unless standalone support is also listed. Use left and right entries for operations on different physical objects. Use dual_arm for one supported operation shared on the same object. Handover retains its own Primitive and giver/receiver roles. Use dual_arm only for an explicitly supported single shared operation; it cannot encode Hold by one arm plus Grasp by the other in extra fields.

        Args:
            reason: Required concise relevant-progress and current-observed-state summary; not part of the WAM instruction.
            left: Optional left-arm operation or object-free Reset/Recover/Observe controller lane. Recover/Observe require the matching right lane.
            right: Optional right-arm operation or object-free Reset/Recover/Observe controller lane. Recover/Observe require the matching left lane.
            dual_arm: One supported cooperative action shared by both arms; omit left/right.

        """
        if getattr(self, '_benchmark', None) == 'bicoord' and any(lane is not None and lane.primitive == 'Observe' for lane in (left, right, dual_arm)):
            return ToolResult(data={'executed_rows': 0, 'error': 'Observe is unavailable on BiCoord; no action executed.'})
        if not reason.strip():
            return ToolResult(data={"executed_rows": 0, "error": "reason must be nonempty; briefly summarize relevant progress and current observed state in reason."})
        try:
            command = controller_command(left,right,dual_arm)
            if command == 'Recover':
                return self.recover()
            if command == 'Observe':
                return self.observe()
            lift_arms = tuple(side for side, lane in (('left', left), ('right', right))
                              if lane is not None and lane.primitive == 'Reset' and lane.lift)
            left, right, resets = split_reset_lanes(left, right, dual_arm)
        except ValueError as exc:
            return ToolResult(data={"error": str(exc), "executed_rows": 0})
        if resets and left is None and right is None:
            return self.reset(arm='both' if len(resets) == 2 else resets[0], lift_arms=lift_arms)
        reset_arm = resets[0] if resets else None
        try:
            requested_left, requested_right = left, right
            left, right = expand_shared_primitive(left=left, right=right, dual_arm=dual_arm)
        except ValueError as exc:
            return ToolResult(data={"error": str(exc), "executed_rows": 0})
        try:
            resolved = self._condition_registry.resolve(left=requested_left, right=requested_right, dual_arm=dual_arm, reset_arms=tuple(resets))
        except ValueError as exc:
            if self._unresolved_action_resolver is not None:
                resolved = self._unresolved_action_resolver(left, right)
            else:
                # Online execution still requires a concrete PrimitiveWAM
                # binding.  The offline teacher-forced evaluator supplies an
                # explicit capture resolver so an incorrect Planner action is
                # scored rather than rejected before the next frozen frame.
                return ToolResult(data={"error": str(exc), "executed_rows": 0})
        return self._execute_resolved(resolved, left=left, right=right, reset_arm=reset_arm, reset_lift=bool(lift_arms))

    def _execute_resolved(
        self, resolved: ResolvedCondition, *,
        left: PrimitiveLaneCall | None, right: PrimitiveLaneCall | None,
        reset_arm: str | None = None, reset_lift: bool = False,
    ) -> ToolResult:
        self.raise_if_cancelled()
        blocked = self._operation_budget.before(resolved.condition_id, planned=resolved.planned)
        if blocked:
            return ToolResult(data={"executed_rows": 0, "error": blocked["error"],
                                    "operation_schedule_complete": True})
        before_facts = (self._capture_primitive_facts(resolved)
                        if self._capture_primitive_facts else None)
        native = self._call_backend(
            self._execute_primitive, resolved.planned,
            **({"reset_arm": reset_arm, **({"reset_lift": True} if reset_lift else {})}
               if reset_arm is not None else {}))
        after_facts = (self._capture_primitive_facts(resolved)
                       if self._capture_primitive_facts else None)
        payload = self._native_dict(native)
        failure = payload.get("failure_reason") or payload.get("error") or getattr(
            native, "failure_reason", None
        )
        executed_rows = int(
            payload.get("executed_rows")
            or payload.get("executed_action_steps")
            or getattr(native, "executed_rows", 0)
            or getattr(native, "executed_action_steps", 0)
        )
        if executed_rows and executed_rows != self._execution_steps:
            failure = failure or f"invalid PrimitiveWAM prefix length: {executed_rows}"
        dispatch_completed = (
            not failure and executed_rows == self._execution_steps
            and bool(payload.get("dispatch_completed", True)))
        primitive_completion = str(
            payload.get("primitive_completion")
            or getattr(native, "primitive_completion", None)
            or ("unverified" if dispatch_completed else "failed"))
        completion_evidence = payload.get("completion_evidence")
        if dispatch_completed and self._evaluate_primitive_completion is not None:
            verified = dict(self._evaluate_primitive_completion(
                resolved, before_facts, after_facts))
            candidate = str(verified.get("primitive_completion") or "unverified")
            if candidate not in {"completed", "incomplete", "failed", "unverified"}:
                raise ValueError(
                    f"invalid simulator Primitive completion label: {candidate}")
            primitive_completion = candidate
            completion_evidence = verified
        if executed_rows > 0:
            self._last_resolved = resolved
            self._recovery_composition = (
                {"dual_arm": resolved.dual_arm.model_dump(exclude_none=True)}
                if resolved.dual_arm else {
                    side: lane.model_dump(exclude_none=True)
                    for side, lane in (("left", resolved.left), ("right", resolved.right))
                    if lane is not None})
        if executed_rows > 0 and reset_arm is not None:
            self._recovery_composition[reset_arm] = {"primitive": "Reset", **({"lift": True} if reset_lift else {})}
        motion = self._tcp_trace.summarize(payload.get('tcp_trajectory') or [])
        execution_audit: PrimitiveExecutionAudit = {
            "schema": PRIMITIVE_EXECUTION_AUDIT_SCHEMA,
            "requested_primitive": ({"dual_arm": left.model_dump(exclude_none=True)}
                if resolved.dual_arm else {"left": left.model_dump() if left else None,
                                      "right": right.model_dump() if right else None}),
            "resolved_primitive": ({"dual_arm": resolved.dual_arm.model_dump(exclude_none=True)}
                if resolved.dual_arm else {"left": resolved.left.model_dump() if resolved.left else None,
                                      "right": resolved.right.model_dump() if resolved.right else None}),
            "canonical_instruction": resolved.instruction,
            "executed_rows": executed_rows,
            # These fields are evaluator-private learning evidence. They are
            # deliberately absent from the model-visible ToolResult: dispatch
            # is not physical Primitive completion, and neither is task truth.
            "dispatch_completed": dispatch_completed,
            "primitive_completion": primitive_completion,
            "completion_evidence": completion_evidence,
            "failure_reason": failure,
            "robot_motion_summary": payload.get("robot_motion_summary") or motion,
        }
        if reset_arm is not None:
            execution_audit["requested_primitive"][reset_arm] = {"primitive": "Reset", **({"lift": True} if reset_lift else {})}
            execution_audit["resolved_primitive"][reset_arm] = {"primitive": "Reset", **({"lift": True} if reset_lift else {})}
            execution_audit["reset_lanes"] = {reset_arm: {"primitive": "Reset", **({"lift": True} if reset_lift else {})}}
            execution_audit["reset_execution"] = "controller_home_trajectory; not WAM"
        if failure or executed_rows != self._execution_steps:
            if executed_rows == 0:
                execution_audit["error"] = (  # type: ignore[typeddict-unknown-key]
                    f"{failure or 'PrimitiveWAM chunk was not executed'}; "
                    "no robot action was executed, so this result provides "
                    "no new action-effect evidence"
                )
            else:
                execution_audit["error"] = (  # type: ignore[typeddict-unknown-key]
                    f"{failure or 'invalid PrimitiveWAM prefix length'}; "
                    f"only {executed_rows} of {self._execution_steps} rows were executed"
                )
        budget = self._operation_budget.record(
            resolved.condition_id, planned=resolved.planned, rows=executed_rows,
            succeeded=dispatch_completed and not failure and primitive_completion != "failed")
        if budget:
            execution_audit["operation_budget"] = budget["operation_budget"]
        if 'physical_feedback' in payload:
            from awam.execution.physical_review import public_physical_feedback
            execution_audit['physical_feedback'] = public_physical_feedback(payload['physical_feedback'])
        if 'memory_feedback' in payload:
            from awam.execution.physical_review import public_memory_feedback
            execution_audit['memory_feedback'] = public_memory_feedback(payload['memory_feedback'])
        if 'memory_update_error' in payload:
            execution_audit['memory_update_error'] = payload['memory_update_error']
        with self._execution_audit_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(execution_audit, default=str) + "\n")
        public_result: dict[str, Any] = {"executed_rows": executed_rows}
        if 'physical_feedback' in payload:
            from awam.execution.physical_review import public_physical_feedback
            public_result['physical_feedback'] = public_physical_feedback(payload['physical_feedback'])
        if 'memory_feedback' in payload:
            from awam.execution.physical_review import public_memory_feedback
            public_result['memory_feedback'] = public_memory_feedback(payload['memory_feedback'])
        press_arms = [side for side, lane in (('left', left), ('right', right))
                      if lane is not None and lane.primitive == 'Press']
        if executed_rows > 0 and press_arms:
            from awam.execution.tcp_trace import tcp_height_trace
            heights = tcp_height_trace(payload.get('tcp_trajectory') or [], press_arms,
                                       max_steps=self._execution_steps)
            if heights is not None:
                public_result['tcp_height_trace'] = heights
        if reset_arm is not None:
            public_result.update(reset_lanes={reset_arm: {"primitive": "Reset", **({"lift": True} if reset_lift else {})}}, reset_execution="controller_home_trajectory; not WAM")
        if budget:
            public_result["operation_schedule_complete"] = budget["operation_budget"]["reached"]
        if "error" in execution_audit:
            public_result["error"] = execution_audit["error"]
        return ToolResult(data=public_result)

    def _posture_result(self, payload: dict[str, Any], *, reset: bool) -> ToolResult:
        """Use the same public posture contract for both benchmark backends."""
        with self._posture_audit_path.open("a") as stream:
            stream.write(json.dumps({"operation": "reset" if reset else "recover",
                                     "native_result": payload}, default=str) + "\n")
        rows = int(payload.get("executed_rows") or payload.get("executed_action_steps") or 0)
        result = {"schema": "awam-arm-reset/v2" if reset else "awam-current-primitive-recover/v2",
                  "success": bool(payload.get("success", rows == self._execution_steps)) and not payload.get("failure_reason") and not payload.get("error"),
                  "executed_action_steps": rows, "scene_reset": False,
                  "target": "episode_start_joint_posture" if reset else "current_primitive_initial_joint_posture"}
        if payload.get('already_at_target'):
            result['already_at_target'] = True
        if not reset and result['success'] and self._recovery_composition is not None:
            result["recovery_composition"] = deepcopy(self._recovery_composition)
        for key in ("failure_reason", "error"):
            if payload.get(key):
                result[key] = payload[key]
        if not result['success'] and not result.get('error'):
            result['error'] = 'arm posture return was not confirmed'
        return ToolResult(data=self._with_visible_no_execution_error(result))

    @tool
    def recover(self) -> ToolResult:
        """Return BOTH arms to the joint posture, including gripper targets, before the first chunk of the current unchanged COMPLETE Primitive composition. Repeats retain that anchor. recovery_composition identifies the full command, including all active lanes and shared-action roles. Success reports posture execution only: this does not restore object positions, possession or support. Reassess the returned observations; restore any lost object relation before resuming the same complete command. This tool does not re-execute the Primitive."""
        if self._last_resolved is None:
            return ToolResult(data={
                "executed_rows": 0, "error": "recover requires a previously resolved Primitive; no robot action was executed"
            })
        if self._recover_arms is None:
            return ToolResult(data={
                "executed_rows": 0, "error": "Primitive-start recovery is unavailable; no robot action was executed"
            })
        self.raise_if_cancelled()
        return self._posture_result(self._native_dict(self._call_backend(self._recover_arms)), reset=False)

    def planner_tool_available(self, name: str) -> bool:
        """Expose bootstrap reads until actions start, then action feedback only."""
        from awam.planner.protocol import public_tool_available
        return public_tool_available(name, self._action_phase)

    def list_tools(self):
        return tuple(tool for tool in super().list_tools()
                     if self.planner_tool_available(tool.name))

    def _call_backend(self, callback, *args, **kwargs):
        """Latch execution faults before RPent converts exceptions to ToolResults."""
        if self.fatal_execution_error is not None:
            return {"executed_rows": 0, "error": self.fatal_execution_error,
                    "error_kind": "execution"}
        try:
            result = callback(*args, **kwargs)
        except Exception as error:
            self.fatal_execution_error = f"{type(error).__name__}: {error}"
            raise
        payload = self._native_dict(result)
        if payload.get("error_kind") in {"execution", "infrastructure"}:
            self.fatal_execution_error = str(
                payload.get("error") or payload.get("failure_reason") or "backend execution fault")
        return result

    def execute_tool(self, name: str, input_dict: dict) -> ToolResult:
        if self.fatal_execution_error is not None and name in {"execute_primitive", "reset", "recover", "observe"}:
            return ToolResult(data={"executed_rows": 0, "error": self.fatal_execution_error,
                                    "error_kind": "execution"})
        if not self.planner_tool_available(name):
            return ToolResult(data={'executed_rows': 0, 'error': (
                f'{name} is unavailable in this evaluation phase; no robot action '
                'was executed. Use returned action observations and the loaded Memory.')})
        result = super().execute_tool(name, input_dict)
        if name in {"execute_primitive", "reset", "recover", "observe"} and (
                result.data.get("state_capture_error") or result.data.get("traceback")):
            self.fatal_execution_error = self.fatal_execution_error or str(
                result.data.get("error") or "execution state capture failed")
        return result

    @tool
    def reset(self, arm: Literal['left', 'right', 'both'] = 'both', lift_arms: tuple[str, ...] = ()) -> ToolResult:
        """Return the selected left, right, or both arms to episode-start posture and open only the selected grippers. Other arm targets stay unchanged. Strategy selects the affected arms and concrete retry or clearance purpose; a failure alone does not require either or both arms to return. Does not reset objects, the task or episode."""
        if self._reset_arms is None:
            return ToolResult(data={'executed_rows': 0, 'error': 'arm reset is unavailable; no robot action was executed'})
        self.raise_if_cancelled()
        payload = self._native_dict(self._call_backend(self._reset_arms, arm=arm, **({"lift_arms": lift_arms} if lift_arms else {})))
        result = self._posture_result(payload, reset=True)
        result.data['arm'] = arm
        if result.data.get('success') or int(payload.get('executed_rows') or payload.get('executed_action_steps') or 0) > 0:
            self._last_resolved = None
            self._recovery_composition = None
        return result

    @tool
    def observe(self) -> ToolResult:
        """Return both arms home and open grippers, then watch external events while holding home targets. Return chronological Head samples. This controller operation does not execute WAM or certify completion of a manipulation."""
        self.raise_if_cancelled()
        self._head_samples = []
        if self._observe_scene is None:
            return ToolResult(data={"error":"passive observation backend unavailable; no action executed", "observed_steps":0, "executed_rows":0})
        if self._reset_arms is None:
            return ToolResult(data={'error':'Observe requires home-posture execution; backend unavailable; no action executed', 'observed_steps':0, 'executed_rows':0})
        home = self._posture_result(self._native_dict(self._call_backend(self._reset_arms, arm='both')), reset=True)
        if not home.data.get('success'):
            return home
        self._last_resolved = self._recovery_composition = None
        result = dict(self._call_backend(self._observe_scene))
        result['observation_posture'] = 'episode_start_joint_posture'
        result['home_executed_action_steps'] = home.data.get('executed_action_steps',0)
        self._head_samples = result.pop('samples', [])
        if not self._head_samples:
            result['error'] = result.get('error') or 'Observe returned no Head evidence'
        return ToolResult(data=result)

    @tool(readonly=True)
    def view_env_state(self, step: int = -1) -> ToolResult:
        """Read one recorded RPent EnvState. Step -1 selects the latest.

        Images are always the current synchronized Head, Left Wrist, and Right
        Wrist. Earlier observations remain available in RPent's conversation.

        Args:
            step: Recorded state index; -1 selects the latest.
        """
        images: list[bytes] = []
        try:
            record = self.state.get(step)
        except Exception as exc:
            return ToolResult(data={"error": f"state step not available: {exc}"})
        result: dict[str, Any] = {
            "step": record.step_idx,
            "terminated": record.terminated,
            "truncated": record.truncated,
            "state": record.state,
            "artifacts": sorted(record.artifacts),
            "task_language": record.extras.get("task_language"),
            "log": {
                "command": record.command,
                "result": record.result,
                "elapsed_s": record.elapsed_s,
            },
        }
        for name, _ in _CAMERAS:
            artifact = f"{name}_rgb.png"
            if artifact in record.artifacts:
                try:
                    images.append(self.state.load_bytes(
                        artifact, step=record.step_idx))
                except FileNotFoundError:
                    pass
        return ToolResult(data=result, images=images)

    def _capture_observation(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        snapshot = dict(self._capture_state() if self._capture_state else {})
        # Temporal anchors remain evaluator-private provenance. Native RPent
        # receives only the current synchronized triplet on each tool turn and
        # compares it with ordinary prior ToolResults in its conversation.
        snapshot.pop("_primitive_start_head_bytes", None)
        snapshot.pop("_primitive_start_image_bytes", None)
        snapshot.pop("_local_start_image_bytes", None)
        encoded = {name: snapshot.pop(key, None) for name, key in _CAMERAS}
        # Match native RPent robot integrations: the public robot state is the
        # EnvState `state`; command/result/timing live in the sibling `log`.
        # Temporal anchors and evaluator-only success never cross this boundary.
        for private_key in (
            "primitive_start_anchor", "local_start_anchor", "native_success",
            "execution_audit", "planner_judgment_card",
            "planner_camera_contract", "planner_visual_evidence_policy",
            "planner_image_order", "planner_memory_version",
            "teacher_forced_offline_replay", "previous_robot_observables",
        ):
            snapshot.pop(private_key, None)
        current_robot = self._compact_robot_observables(
            snapshot.get("robot_observables"),
            previous=self._last_public_robot_observables,
        )
        self._last_public_robot_observables = current_robot
        state = {
            key: value for key, value in snapshot.items()
            if key not in {"robot_observables"}
        }
        state["robot_observables"] = current_robot
        terminated = bool(self._task_success())
        with self.state.record_step(
            state=state,
            terminated=terminated,
            command=command,
            result=result,
            elapsed_s=elapsed_s,
            extras={"task_language": self._task_language},
        ) as step:
            for name, payload in encoded.items():
                if payload is None:
                    raise ValueError(f"missing synchronized {name} camera image")
                image = Image.open(io.BytesIO(payload)).convert("RGB")
                image.load()
                if self.state.save(f"{name}_rgb.png", image, step=step) is None:
                    raise RuntimeError(f"failed to save {name} camera image")
        return self.view_env_state(step=self.state.latest_step or 0)

    @staticmethod
    def _compact_robot_observables(
        value: Any, *, previous: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Expose only task-useful Cartesian and measured gripper facts."""
        if not isinstance(value, Mapping):
            return {"arms": {}}
        source_arms = value.get("arms")
        compact_arms: dict[str, dict[str, Any]] = {}
        endpose = value.get("endpose")
        for index, side in enumerate(("left", "right")):
            source = (source_arms.get(side)
                      if isinstance(source_arms, Mapping) else None)
            source = source if isinstance(source, Mapping) else {}
            xyz = source.get("tcp_xyz_m", source.get("eef_xyz_m"))
            if xyz is None and isinstance(endpose, (list, tuple)):
                start = index * 7
                if len(endpose) >= start + 3:
                    xyz = endpose[start:start + 3]
            xyz_value = ([round(float(item), 6) for item in xyz]
                         if isinstance(xyz, (list, tuple)) and len(xyz) >= 3
                         else None)
            previous_arm = ((previous or {}).get("arms", {}).get(side, {})
                            if isinstance((previous or {}).get("arms"), Mapping)
                            else {})
            previous_xyz = (previous_arm.get("tcp_xyz_m")
                            if isinstance(previous_arm, Mapping) else None)
            delta = ([round(float(now) - float(before), 6)
                      for now, before in zip(xyz_value, previous_xyz)]
                     if xyz_value is not None
                     and isinstance(previous_xyz, (list, tuple))
                     and len(previous_xyz) >= 3 else [0.0, 0.0, 0.0])
            arm: dict[str, Any] = {
                "tcp_xyz_m": xyz_value,
                "tcp_delta_xyz_m": delta,
            }
            opening = source.get(
                "measured_physical_opening", source.get("gripper_opening"))
            if opening is not None:
                arm["gripper_norm"] = round(
                    float(opening), 6)
            compact_arms[side] = arm
        return {"arms": compact_arms}

    def get_env_state(self, *, command, result, elapsed_s):
        # Admission/validation is not execution. Close bootstrap only on actual
        # executed rows or observed simulator-time advancement, including a
        # partial execution whose final result reports an error.
        action = command.get('action') in {'execute_primitive', 'recover', 'reset', 'observe'}
        if action and any(int(result.get(key) or 0) > 0 for key in
                          ('executed_rows', 'executed_action_steps', 'observed_steps','home_executed_action_steps')):
            self._action_phase = True
        previous = self.state.latest_record().state.get('action_step', 0)
        observed = self._capture_observation(command=command, result=result, elapsed_s=elapsed_s)
        if action and observed.data['state'].get('action_step', 0) > previous:
            self._action_phase = True
        if command.get('action') != 'observe' and not (command.get('action')=='execute_primitive' and any(isinstance(command.get(side),dict) and command[side].get('primitive')=='Observe' for side in ('left','right'))):
            return observed
        if not self._head_samples:
            return observed
        frames, images = [], []
        directory = self._observation_directory / 'observe_head' / f'{self.state.latest_step:02d}'
        directory.mkdir(parents=True, exist_ok=True)
        for sample in self._head_samples:
            frame = int(sample['step'])
            (directory / f'{frame:06d}.png').write_bytes(sample['png'])
            frames.append(frame)
            images.append(sample['png'])
        self._head_samples = []
        data = dict(observed.data)
        data.update(artifacts=[], image_order='Head only, chronological simulator steps',
                    observation_frames=frames,
                    image_samples=[{'image_index':i+1, 'camera':'Head', 'simulator_step':frame}
                                   for i,frame in enumerate(frames)])
        return ToolResult(data=data, images=images)

    def solved(self) -> bool:
        return bool(self._task_success())


def execute_primitive_input_schema(*, benchmark=None) -> dict[str, Any]:
    """Return RPent's structural left/right Primitive action schema."""
    schema = deepcopy(HarnessVLAToolkit.execute_primitive.input_schema)
    schema["additionalProperties"] = False
    schema["properties"]["reason"] = {"type": "string", "minLength": 1, "pattern": r"\S", "description": "Required TOP-LEVEL field beside left/right/dual_arm, never inside an arm. One or two short sentences: confirmed progress, current evidence and intended action. Not a WAM instruction."}
    schema["required"] = list(dict.fromkeys([*schema.get("required", []), "reason"]))
    schema["description"] = (
        "Provide required top-level reason beside the active left/right or dual_arm field; reason never belongs inside a lane. "
        "Describe the next robot action with the active left and/or right arm. "
        "Each manipulation lane uses the exact advertised Primitive and object values from the selected complete capability, and its applicable "
        "reference and operation-specific fields at that same level inside the lane. These include direction, tool, effect, goal, device_goal_state, giver_arm and receiver_arm when present in that binding. There is no parameters wrapper. Omit inactive arms; at least one arm must be active. A stationary arm that must maintain object control is not inactive. Include its supported maintaining lane when required by the chosen composition; omitted lanes do not inherit earlier operations."
    )
    schema["$defs"]["PrimitiveLaneCall"]["additionalProperties"] = False
    schema["$defs"]["ControllerLaneCall"]["additionalProperties"] = False
    # Pydantic models both lanes as optional, but a robot action with neither
    # lane is semantically empty and must be rejected before tool execution.
    schema["anyOf"] = [
        {"required": ["left"], "properties": {"left": {"type": "object"}}},
        {"required": ["right"], "properties": {"right": {"type": "object"}}},
    ]
    schema["description"] += (
        " Use dual_arm once for a supported cooperative action. left/right name separate arm operations, not permission to split a paired capability. A Family two-arm capability requires both lanes; call a lane alone only with standalone support."
    )
    schema["properties"]["dual_arm"] = {"anyOf": [
        {"$ref": "#/$defs/PrimitiveLaneCall"}, {"type": "null"}]}
    schema["allOf"] = [{"if": {"required": ["dual_arm"], "properties": {
        "dual_arm": {"type": "object"}}}, "then": {"properties": {
            "left": {"type": "null"}, "right": {"type": "null"}}}}]
    schema["anyOf"].append({"required": ["dual_arm"], "properties": {
        "dual_arm": {"type": "object"}}})
    for side in ('left', 'right'):
        choices = [{"$ref": "#/$defs/PrimitiveLaneCall"}, {"type": "null"}]
        choices.insert(1, {"$ref": "#/$defs/ControllerLaneCall"})
        schema['properties'][side] = {"anyOf": choices}
    # Reserve Reset for its object-free controller lane, never an ordinary WAM lane.
    schema['$defs']['PrimitiveLaneCall']['properties']['primitive']['not'] = {'enum': ['Reset','Recover','Observe']}
    schema['description'] += ' left/right may use {"primitive":"Reset"} without object for direct controller return. Recover and Observe require matching object-free controller lanes in both arms; Observe returns home before watching external events. Only operation lanes go to WAM.'
    for control in (('Recover',) if benchmark == 'bicoord' else ('Recover','Observe')):
        for side,peer in (('left','right'),('right','left')):
            schema['allOf'].append({'if':{'required':[side], 'properties':{side:{'type':'object','required':['primitive'],'properties':{'primitive':{'const':control}}}}},
                                   'then':{'required':[peer], 'properties':{peer:{'type':'object','required':['primitive'],'properties':{'primitive':{'const':control}}}, 'dual_arm':{'type':'null'}}}})
    if benchmark == 'bicoord':
        controller = schema['$defs']['ControllerLaneCall']
        controller['properties']['primitive']['enum'] = ['Reset', 'Recover']
        schema['description'] = 'BiCoord execute_primitive executes one complete 28-row WAM prefix for the current supported composition. Dispatch does not establish physical completion. Use only complete published arm/object/reference bindings; omitted lanes do not inherit operations. Preserve paired support responsibilities. Reset returns selected arms home and opens grippers, optionally beside a peer operation. Recover requires both arms and returns to the unchanged complete composition first-chunk joint/gripper anchor. Neither restores objects or support; inspect returned synchronized views before deciding again. Controllers accept only primitive. Only operation lanes go to WAM.'
        controller['properties'].pop('lift', None)
        controller['required'] = [name for name in controller.get('required', []) if name != 'lift']
        controller['description'] = 'BiCoord controller lane; only primitive is accepted. No lift field.'
    return schema


def align_rpent_tools(toolkit, *, benchmark=None):
    """Use shared RPent declarations with backend-owned execution handlers."""
    if benchmark == 'real_robot':
        from deploy.AWAM.AWAM.runtime.toolkit import align_rpent_tools as align_real
        align_real(toolkit)
        return
    for name in ('execute_primitive', 'recover', 'reset', 'observe', 'view_env_state'):
        template = getattr(HarnessVLAToolkit, name)
        native = getattr(toolkit, name)
        schema = execute_primitive_input_schema(benchmark=benchmark) if name == 'execute_primitive' else template.input_schema
        steps = getattr(toolkit,"replan_steps",getattr(toolkit,"_execution_steps",28))
        description = template.description.replace("28-row",f"{steps}-row").replace("28 native rows",f"{steps} native rows")
        if benchmark == 'bicoord' and name == 'execute_primitive':
            description = schema['description'].replace('28-row', f'{steps}-row')
        toolkit.add_tool(replace(native, description=description,
                                 _input_schema=schema), replace=True)
