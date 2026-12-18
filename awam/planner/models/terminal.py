"""Provider-neutral environment terminal boundary for the RPent Agent.

RPent owns the transcript and tool lifecycle.  AWAM owns benchmark termination.
After RPent has recorded the final action ToolResult, this wrapper closes the
Agent on the next request boundary without sending another provider request or
adding a model-visible success field to the ToolResult.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any
import json
import re

from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.test import TestStreamedResponse
from pydantic_ai.settings import ModelSettings


class EnvironmentTerminalModel(Model):
    """Stop provider generation after the benchmark reports task success."""

    def __init__(self, delegate: Model, solved: Callable[[], bool],
                 stopped: Callable[[], bool] | None = None,
                 *, allow_blocked: bool = False) -> None:
        super().__init__()
        self.delegate = delegate
        self._solved = solved
        self._stopped = stopped or (lambda: False)
        self._allow_blocked = allow_blocked
        self.blocked_report: dict[str, str] | None = None
        self._last_finish_reason: str | None = None
        self._last_had_tool_calls = False

    def validate_output(self, output: str) -> str:
        """Let RPent retry premature final text in its existing transcript."""
        if not (self._solved() or self._stopped()):
            audits = getattr(self.delegate, 'context_audits', [])
            finish_reason = (audits[-1].get('provider_finish_reason')
                             if audits else self._last_finish_reason)
            had_tool_calls = (bool(audits[-1].get('accepted_tool_calls'))
                              if audits else self._last_had_tool_calls)
            if finish_reason == 'length' and not had_tool_calls:
                blocked_hint = (
                    " If execution is genuinely blocked, return only the compact "
                    "blocked JSON required by the contract." if self._allow_blocked else "")
                raise ModelRetry(
                    "The previous response reached the API output-token limit and was "
                    "truncated before a complete decision was accepted. This response "
                    "executed no robot action; keep the latest observed state unchanged. "
                    "Keep this retry response brief, shorten reasoning and explanation, "
                    "and prioritize one complete applicable tool call." + blocked_hint +
                    " Do not repeat completed actions merely because the response "
                    "was truncated.")
            if self._allow_blocked:
                try:
                    report = json.loads(output)
                except (ValueError, TypeError):
                    report = None
                fields = {"status", "unmet_goal", "missing_prerequisite",
                          "evidence", "posture_obstruction"}
                if (isinstance(report, dict) and set(report) == fields
                        and report["status"] == "blocked"
                        and all(isinstance(report[key], str) and report[key].strip()
                                for key in fields)):
                    # This is the planner's explanation, not verified scene truth.
                    self.blocked_report = report
                    return output
                if ((isinstance(report, dict) and
                     (report.get('status') == 'blocked' or
                      any(key in report for key in fields - {'status'})))
                        or re.search(r'\bblocked\b', output, re.IGNORECASE)):
                    issues = []
                    if not isinstance(report, dict):
                        issues.append('the whole response must be a single JSON object')
                    else:
                        missing = sorted(fields - set(report))
                        extra = sorted(set(report) - fields)
                        if missing:
                            issues.append('missing fields: ' + ', '.join(missing))
                        if extra:
                            issues.append('unexpected fields: ' + ', '.join(extra))
                        if report.get('status') != 'blocked':
                            issues.append('status must be "blocked"')
                        invalid = sorted(key for key in fields & set(report)
                                         if not isinstance(report[key], str) or not report[key].strip())
                        if invalid:
                            issues.append('fields must be nonempty strings: ' + ', '.join(invalid))
                    raise ModelRetry(
                        "Blocked report rejected: " + '; '.join(issues) + '. '
                        'Return only one JSON object with exactly status="blocked", '
                        'unmet_goal, missing_prerequisite, evidence and posture_obstruction; '
                        'all values must be nonempty strings. No Markdown fences or '
                        'surrounding prose. Keep this retry response brief. Correct the '
                        'report format using the existing evidence; a valid blocked '
                        'report does not require another robot action and does not '
                        'mean task success.')
            blocked_hint = (
                ' If no supported action remains, return only the blocked JSON with '
                'status, unmet_goal, missing_prerequisite, evidence and posture_obstruction.'
                if self._allow_blocked else '')
            raise ModelRetry(
                "The previous reply contained prose but no executable tool call. "
                "No robot action ran and no new observation was obtained. "
                "Keep this retry response brief: issue the intended action as an actual "
                "function tool call, rather than another description or JSON in prose. "
                "Use the latest existing observation without assuming that the stated "
                "action already happened." + blocked_hint)
        return output

    @property
    def model_name(self) -> str:
        return self.delegate.model_name

    @property
    def system(self) -> str:
        return self.delegate.system

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        solved = self._solved()
        stopped = self._stopped()
        if solved or stopped:
            return ModelResponse(
                [TextPart("Environment terminal boundary reached." if solved else
                          "Evaluation stopped.")],
                model_name=self.model_name,
                provider_name=self.system,
                provider_details={"environment_terminal": solved,
                                  "evaluation_stopped": stopped},
            )
        response = await self.delegate.request(
            messages, model_settings, model_request_parameters)
        self._last_finish_reason = response.finish_reason
        self._last_had_tool_calls = any(isinstance(part, ToolCallPart) for part in response.parts)
        if response.finish_reason == 'length' and not self._last_had_tool_calls:
            # PydanticAI raises on a length-finished thinking-only response
            # before output validators run. Surface an explicitly labelled
            # no-action validation notice so its native ModelRetry path runs.
            # The provider adapter has already audited the original response.
            return replace(response,
                parts=[TextPart('RPent validation: provider output was truncated; no robot action was accepted.')],
                finish_reason='stop', provider_details={**(response.provider_details or {}),
                    'original_finish_reason': 'length', 'rpent_validation_notice': True})
        return response

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncIterator[TestStreamedResponse]:
        # Apply the same terminal and truncation handling in both SDK modes.
        from awam.planner.models.api import NativeResponseStream
        response = await self.request(messages, model_settings, model_request_parameters)
        stream = NativeResponseStream(
            model_request_parameters=model_request_parameters,
            _model_name=self.model_name, _structured_response=response,
            _messages=messages, _provider_name=self.system)
        stream._native_response = response
        yield stream


__all__ = ["EnvironmentTerminalModel"]
