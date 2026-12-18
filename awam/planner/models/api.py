"""Provider-neutral audit adapter around RPent's native API model factory.

This adapter changes only the provider boundary.  RPent remains the owner of
conversation history, tools, retries and compaction, while the shared AWAM
Prompt, Memory bundle and evaluation scorer remain unchanged.
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import asyncio
from dataclasses import replace
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping

from pydantic_ai import RunContext
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.test import TestStreamedResponse
from pydantic_ai.settings import ModelSettings



def _is_retryable_transport_error(exc: Exception) -> bool:
    """Recognize pre-response transport failures without retrying contracts/auth."""
    current: BaseException | None = exc
    while current is not None:
        status = getattr(current, "status_code", None)
        if status in {400, 408, 409, 429} or (
                isinstance(status, int) and status >= 500):
            return True
        name = type(current).__name__.lower()
        message = str(current).strip().lower()
        if ("connection" in name or "timeout" in name
                or message == "connection error."
                or message.startswith("connection error:")):
            return True
        current = current.__cause__ or current.__context__
    return False


def _provider_settings_with_thinking(
    model_name: str, model_settings: ModelSettings | None,
    *, enable_thinking: bool = True, reasoning_effort: str = "low",
) -> ModelSettings | None:
    """Configure thinking explicitly on DeepSeek's OpenAI-compatible API."""
    if not model_name.rsplit(":", 1)[-1].startswith("deepseek-"):
        return model_settings
    settings: ModelSettings = dict(model_settings or {})
    settings["openai_reasoning_effort"] = reasoning_effort if enable_thinking else "none"
    settings["extra_body"] = {
        **settings.get("extra_body", {}), "enable_thinking": enable_thinking,
        "thinking": {"type": "enabled" if enable_thinking else "disabled"},
    }
    return settings


def _qwen_object_lane_parameters(model_name: str, parameters: ModelRequestParameters):
    """Advertise optional object lanes to Qwen's type-based tool parser.

    Its parser treats an anyOf-only field as text and cannot serialize null
    object parameters. Omission already means an inactive lane in the public
    protocol. Keep all operation constraints and validate raw responses normally.
    """
    if not model_name.rsplit(":", 1)[-1].lower().startswith("qwen"):
        return parameters, False
    tools, changed = [], False
    for tool in parameters.function_tools:
        if tool.name != "execute_primitive":
            tools.append(tool)
            continue
        schema = json.loads(json.dumps(tool.parameters_json_schema))
        for lane in ("left", "right", "dual_arm"):
            if lane in schema.get("properties", {}) and lane not in schema.get("required", []):
                field = schema["properties"][lane]
                field["type"] = "object"
                field["description"] = (field.get("description", "") +
                    " Omit this optional field when inactive; never send null or a JSON string.").strip()
                changed = True
        tools.append(replace(tool, parameters_json_schema=schema))
    return (replace(parameters, function_tools=tools), True) if changed else (parameters, False)


@dataclass(frozen=True)
class ApiPlannerConfig:
    """Non-secret RPent API-Planner configuration loaded from YAML."""

    model: str
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    legacy_max_tokens: bool = False
    request_retries: int = 0
    request_interval_seconds: float = 0.0
    omit_parallel_tool_calls: bool = False
    enable_thinking: bool = True
    reasoning_effort: str = "low"
    max_output_tokens: int = 4096
    retain_history_reason: bool = False
    retain_route_evidence: bool = False

    def validate(self) -> "ApiPlannerConfig":
        if not self.model.strip():
            raise ValueError("RPent API model ID must be non-empty")
        if self.api_key is not None and not self.api_key.strip():
            raise ValueError("api_key must be non-empty when provided")
        if self.request_retries < 0:
            raise ValueError("request_retries must be non-negative")
        if self.request_interval_seconds < 0:
            raise ValueError("request_interval_seconds must be non-negative")
        if type(self.max_output_tokens) is not int or self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        if self.reasoning_effort not in {"low", "high", "max"}:
            raise ValueError("reasoning_effort must be low, high or max")
        if type(self.retain_history_reason) is not bool:
            raise ValueError("retain_history_reason must be a boolean")
        if type(self.retain_route_evidence) is not bool:
            raise ValueError("retain_route_evidence must be a boolean")
        return self

    @property
    def provider_name(self) -> str:
        """Return the provider prefix used by RPent/PydanticAI."""
        return self.model.split(":", 1)[0].strip()

    def install_credentials(self) -> str | None:
        """Expose an inline key through the provider env consumed by RPent.

        The value is never returned, logged, or included in evaluation manifests.
        """
        if self.api_key is None:
            return None
        env_names = {
            "openai": "OPENAI_API_KEY",
            "openai-chat": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
        }
        env_name = env_names.get(self.provider_name)
        if env_name is None:
            raise ValueError(
                f"inline api_key is unsupported for provider {self.provider_name!r}; "
                "set that provider's environment variable instead")
        os.environ[env_name] = self.api_key
        return env_name

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ApiPlannerConfig":
        import yaml

        payload = yaml.safe_load(Path(path).read_text())
        if not isinstance(payload, Mapping):
            raise ValueError("API Planner config must be a YAML mapping")
        planner = payload.get("planner", payload)
        if not isinstance(planner, Mapping):
            raise ValueError("API Planner config planner field must be a mapping")
        model = planner.get("model")
        if isinstance(model, Mapping):
            model = model.get("path") or model.get("name")
        return cls(
            model=str(model or ""),
            base_url=(str(planner["base_url"]) if planner.get("base_url") else None),
            api_key=(str(planner["api_key"]) if planner.get("api_key") else None),
            enable_thinking=bool(planner.get("enable_thinking", True)),
            retain_history_reason=planner.get("retain_history_reason", False),
            retain_route_evidence=planner.get("retain_route_evidence", False),
            reasoning_effort=str(planner.get("reasoning_effort", "low")),
            max_output_tokens=int(planner.get("max_output_tokens", 4096)),
            legacy_max_tokens=bool(planner.get("legacy_max_tokens", False)),
            request_retries=int(planner.get("request_retries", 0)),
            request_interval_seconds=float(
                planner.get("request_interval_seconds", 0.0)),
            omit_parallel_tool_calls=bool(
                planner.get("omit_parallel_tool_calls", False)),
        ).validate()


class NativeResponseStream(TestStreamedResponse):
    """Keep the provider response including private ThinkingParts after streaming."""
    def __post_init__(self, _messages):
        # Both the API adapter and the terminal wrapper construct this stream.
        # The SDK test-stream bridge cannot emit provider ThinkingParts; retain
        # them in the original response while streaming text/tool events only.
        self._native_response = self._structured_response
        self._structured_response = replace(
            self._structured_response,
            parts=[part for part in self._structured_response.parts
                   if not isinstance(part, ThinkingPart)],
        )
        super().__post_init__(_messages)

    def get(self):
        return getattr(self, "_native_response", self._structured_response)


class NativeAuditedApiModel(Model):
    """RPent-native API model with provider-neutral request auditing.

    RPent owns conversation and tool execution. This path retains native tool
    validation and multimodal returns. Qwen's provider-facing schema advertises
    optional object lanes explicitly; inactive lanes use the existing omission
    convention, and returned arguments are never repaired. RoboDojo retains the latest public reason as
    a provisional summary and omits older completed robot reasons from provider
    input only; tool calls, observations and stored history remain unchanged.
    Opt-in retain_route_evidence restores bounded original native evidence
    pairs after compaction; it does not create task completion labels and is
    disabled by default. Local SDK-input snapshots can preserve exact replay inputs. RPent owns image
    and text history, including observation tasks. Enabled Memory retention
    can separately preserve
    exact successful read contents after compaction, without re-reading files or
    adding fake tool returns. Agent-level capabilities own any
    structured decision validation, retry and projection for every backend.
    """

    def _configure_api(
        self,
        model_name: str,
        *,
        base_url: str | None = None,
        delegate: Model | None = None,
        legacy_max_tokens: bool = False,
        request_retries: int = 0,
        request_interval_seconds: float = 0.0,
        omit_parallel_tool_calls: bool = False,
        enable_thinking: bool = True,
        reasoning_effort: str = "low",
        max_output_tokens: int = 4096,
    ) -> None:
        super().__init__()
        if reasoning_effort not in {"low", "high", "max"}:
            raise ValueError("Invalid reasoning effort")
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        self.max_output_tokens = max_output_tokens
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        if not model_name.strip():
            raise ValueError("RPent API model ID must be non-empty")
        if delegate is None:
            from rpent.planner.base import build_api_model

            delegate = build_api_model(model_name, base_url)
        self._delegate = delegate
        if legacy_max_tokens:
            delegate.profile["openai_chat_supports_max_completion_tokens"] = False
        # Let PydanticAI prepare multimodal/tool requests with the exact profile
        # and provider lifecycle of the model resolved by RPent.
        self._profile = delegate.profile
        self._settings = delegate.settings
        if delegate.provider is not None:
            self._provider = delegate.provider
        self._model_name = model_name
        self.request_retries = request_retries
        self.request_interval_seconds = request_interval_seconds
        self.omit_parallel_tool_calls = omit_parallel_tool_calls
        self.context_audits: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def set_model_input_capture(self, directory: Any | None) -> None:
        # Provider request bodies remain owned by the provider SDK. RPent still
        # persists its exact provider-neutral message and tool transcript.
        if directory is not None:
            raise ValueError(
                "API-provider wire capture is unavailable; use RPent transcript evidence")

    @staticmethod
    def _request_shape(
        messages: list[ModelMessage],
        parameters: ModelRequestParameters,
    ) -> dict[str, Any]:
        """Return a content-free digest for diagnosing provider rejection."""
        part_counts: dict[str, int] = {}
        text_chars = 0
        image_count = 0
        image_bytes = 0
        for message in messages:
            for part in message.parts:
                name = type(part).__name__
                part_counts[name] = part_counts.get(name, 0) + 1
                content = getattr(part, "content", None)
                def count_text(value: Any) -> int:
                    if isinstance(value, str):
                        return len(value)
                    if isinstance(value, (list, tuple)):
                        return sum(count_text(item) for item in value)
                    return 0

                text_chars += count_text(content)

                def count_images(value: Any) -> int:
                    if isinstance(value, BinaryContent) and value.is_image:
                        return 1
                    if isinstance(value, (list, tuple)):
                        return sum(count_images(item) for item in value)
                    return 0

                image_count += count_images(content)

                def count_image_bytes(value: Any) -> int:
                    if isinstance(value, BinaryContent) and value.is_image:
                        return len(value.data)
                    if isinstance(value, (list, tuple)):
                        return sum(count_image_bytes(item) for item in value)
                    return 0

                image_bytes += count_image_bytes(content)
        tool_shapes = []
        for tool in parameters.function_tools:
            schema = json.dumps(
                tool.parameters_json_schema,
                sort_keys=True,
                separators=(",", ":"),
            )
            tool_shapes.append({
                "name": tool.name,
                "schema_chars": len(schema),
                "schema_sha256": hashlib.sha256(schema.encode()).hexdigest(),
                "schema": tool.parameters_json_schema,
            })
        return {
            "message_count": len(messages),
            "part_counts": part_counts,
            "text_chars": text_chars,
            "image_count": image_count,
            "image_bytes": image_bytes,
            "tools": tool_shapes,
        }

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncIterator[TestStreamedResponse]:
        del run_context
        response = await self.request(
            messages, model_settings, model_request_parameters)
        stream = NativeResponseStream(
            model_request_parameters=model_request_parameters,
            _model_name=self.model_name,
            _structured_response=response,
            _messages=messages,
            _provider_name=self.system,
        )
        stream._native_response = response
        yield stream

    def __init__(self, *args, benchmark: str | None = None, retain_history_reason: bool = False, retain_route_evidence: bool = False, **kwargs):
        if type(retain_route_evidence) is not bool:
            raise ValueError("retain_route_evidence must be a boolean")
        self._configure_api(*args, **kwargs)
        from awam.planner.models.history import BoundedEpisodeEvidence
        self._route_evidence = BoundedEpisodeEvidence() if retain_route_evidence else None
        self._benchmark = benchmark
        from awam.planner.models.history import KEEP_INITIAL_PLAN, KEEP_ROBOT_REASONS, KEEP_LATEST_REASON
        self.prior_reason_policy = (KEEP_ROBOT_REASONS if retain_history_reason else
                                    KEEP_LATEST_REASON if benchmark in {'robodojo', 'real_robot'} else KEEP_INITIAL_PLAN)

    @classmethod
    def from_config(cls, config: ApiPlannerConfig, *, benchmark: str | None = None):
        """Build online and recorded planners from the same provider settings."""
        return cls(config.model, benchmark=benchmark, retain_history_reason=config.retain_history_reason, retain_route_evidence=config.retain_route_evidence, base_url=config.base_url,
                   enable_thinking=config.enable_thinking,
                   reasoning_effort=config.reasoning_effort,
                   max_output_tokens=config.max_output_tokens,
                   request_retries=config.request_retries,
                   request_interval_seconds=config.request_interval_seconds,
                   legacy_max_tokens=config.legacy_max_tokens,
                   omit_parallel_tool_calls=config.omit_parallel_tool_calls)

    def pin_enabled_memory(self, paths) -> None:
        """Retain only exact, successfully read enabled Memory through compaction."""
        self._enabled_memory_hashes = {
            str(Path(path).resolve()): hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in paths if path is not None and str(path) != 'disabled'}
        self._read_memory = {}

    def record_requests(self, directory) -> None:
        """Persist exact SDK inputs locally for replay, without changing RPent."""
        from awam.planner.models.request_recording import RequestRecorder
        self._request_recorder = RequestRecorder(directory)

    def _retain_memory(self, messages):
        enabled = getattr(self, '_enabled_memory_hashes', {})
        if not enabled:
            return messages, []
        present = set()
        for message in messages:
            if not isinstance(message, ModelRequest):
                continue
            for part in message.parts:
                if not isinstance(part, ToolReturnPart) or part.tool_name != 'read_text_file':
                    continue
                payload = part.content
                if isinstance(payload, list) and payload:
                    payload = payload[0]
                if isinstance(payload, str):
                    try:
                        payload = json.loads(payload)
                    except ValueError:
                        continue
                if not isinstance(payload, dict) or payload.get('error'):
                    continue
                path = str(Path(payload.get('path', '')).resolve())
                content = payload.get('content')
                if (path in enabled and isinstance(content, str) and
                        hashlib.sha256(content.encode()).hexdigest() == enabled[path]):
                    self._read_memory[path] = content
                    present.add(path)
        missing = sorted(set(self._read_memory) - present)
        if not missing:
            return messages, []
        text = 'Enabled Memory retained after history compaction (unchanged source text):\n\n'
        text += '\n\n'.join(path + '\n' + self._read_memory[path] for path in missing)
        submitted = list(messages)
        for index, message in enumerate(submitted):
            if isinstance(message, ModelRequest):
                submitted[index] = replace(message, parts=[SystemPromptPart(text), *message.parts])
                break
        return submitted, missing

    @property
    def system(self) -> str:
        return "rpent-api-native-audit"

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        # RPent owns the complete request: history, settings and tool schemas
        # are forwarded unchanged by default. Explicit reason projection below
        # never changes stored history or physical tool evidence.
        # Private J output is diagnostic only.
        # Some OpenAI-compatible gateways surface transient routing/capacity
        # failures as HTTP 400 before reporting any usage. Retrying here changes
        # transport lifecycle only; retries replay the same provider projection.
        submitted, retained_memory = self._retain_memory(messages)
        from awam.planner.models.history import RobotReasonHistory
        if not hasattr(self, '_reason_history'):
            self._reason_history = RobotReasonHistory()
        submitted, prior_reason_audit = self._reason_history.project(submitted, policy=self.prior_reason_policy)
        route_audit = {'enabled': self._route_evidence is not None, 'restored_call_ids': [], 'sample_steps': []}
        if self._route_evidence is not None:
            self._route_evidence.observe(messages)
            submitted, restored = self._route_evidence.project(submitted)
            route_audit.update(restored_call_ids=restored,
                               sample_steps=[sample['step'] for sample in self._route_evidence.samples()],
                               max_pairs=7)
        model_request_parameters, qwen_object_lanes = _qwen_object_lane_parameters(
            self._model_name, model_request_parameters)
        if qwen_object_lanes:
            submitted = [ModelRequest(parts=[SystemPromptPart(
                "For execute_primitive tool calls, each active left/right/dual_arm field must be a JSON object. "
                "Omit inactive lanes entirely: do not emit null, empty strings, or JSON-encoded strings. "
                "This changes only argument serialization; follow the same action protocol and available bindings.")]), *submitted]
        thinking = self.enable_thinking
        started = time.monotonic()
        response = None
        transport_attempts = 0
        effective_settings = _provider_settings_with_thinking(
            self._model_name, model_settings, enable_thinking=thinking,
            reasoning_effort=self.reasoning_effort)
        if self.omit_parallel_tool_calls and effective_settings is not None:
            effective_settings = dict(effective_settings)
            effective_settings.pop("parallel_tool_calls", None)
        recorder = getattr(self, '_request_recorder', None)
        request_paths = []
        for attempt in range(self.request_retries + 1):
            transport_attempts = attempt + 1
            snapshot = None
            if recorder is not None:
                snapshot = recorder.capture(
                    submitted, effective_settings, model_request_parameters,
                    incoming=messages, metadata={
                        'model': self._model_name, 'transport_attempt': attempt + 1,
                        'reason_projection': prior_reason_audit,
                        'route_evidence_projection': route_audit,
                        'retained_memory_paths': retained_memory,
                        'incoming_scope': 'after RPent compaction, before AWAM projection',
                    })
                request_paths.append(str(snapshot))
            try:
                response = await self._delegate.request(
                    submitted,
                    effective_settings,
                    model_request_parameters)
                if snapshot is not None:
                    recorder.response(snapshot, response)
                break
            except Exception as exc:
                if snapshot is not None:
                    recorder.response(snapshot, error_type=type(exc).__name__)
                if (not _is_retryable_transport_error(exc)
                        or attempt >= self.request_retries):
                    raise
                await asyncio.sleep(max(
                    self.request_interval_seconds, min(2 ** attempt, 8)))
        assert response is not None

        attempted_calls = [
            {"name": call.tool_name, "arguments": call.args_as_dict()}
            for call in response.parts if isinstance(call, ToolCallPart)
        ]
        context = {
            "owner": "rpent-native-request+response-only-j-audit",
            "provider_tool_schema_projection": ("qwen_optional_object_lanes" if qwen_object_lanes else "unchanged"),
            "rpent_message_count": len(messages),
            "submitted_message_count": len(submitted),
            "camera_history_projection": "bounded_native_evidence" if route_audit["restored_call_ids"] else "unchanged",
            "route_evidence_projection": route_audit,
            "prior_reason_projection": prior_reason_audit,
            "turn_format_reminder": None,
            "submitted_image_count": (recorder.submitted_image_count if recorder is not None else None),
            "request_snapshots": request_paths,
            "removed_history_image_count": 0,
            "provider_tool_history_projection": "native",
            "memory_context_projection": "enabled_memory_retained" if getattr(self, '_enabled_memory_hashes', {}) else "rpent_native_history",
            "retained_memory_paths": retained_memory,
            "enabled_memory_read_count": len(getattr(self, '_read_memory', {})),
            "enabled_memory_sha256": {path:self._enabled_memory_hashes[path] for path in getattr(self, '_read_memory', {})},
            "assistant_reason": next((
                str(call["arguments"].get("reason") or "").strip()
                for call in attempted_calls if call["name"] == "execute_primitive"
                and str(call["arguments"].get("reason") or "").strip()), None) or next((
                part.content for part in response.parts
                if isinstance(part, TextPart) and part.content), None),
            "accepted_tool_calls": attempted_calls,
            "input_tokens": response.usage.input_tokens or 0,
            "output_tokens": response.usage.output_tokens or 0,
            "provider_finish_reason": (response.provider_details or {}).get("finish_reason"),
            "finish_reason": str(getattr(response, "finish_reason", None)),
            "response_without_tool_call": not bool(attempted_calls),
            "provider": self._delegate.system,
            "transport_attempts": transport_attempts,
            "request_elapsed_seconds": time.monotonic() - started,
            "response_part_types": [type(part).__name__ for part in response.parts],
            "empty_actionable_response": not attempted_calls and not any(
                isinstance(part, TextPart) and part.content.strip()
                for part in response.parts),
            "enable_thinking": thinking,
            "retry_thinking_fallback": False,
            "reasoning_effort": self.reasoning_effort if thinking else "none",
            "thinking_chars": sum(len(part.content) for part in response.parts
                                  if isinstance(part, ThinkingPart)
                                  and isinstance(part.content, str)),
            "usage_details": dict(response.usage.details or {}),
            "visible_text_chars": sum(len(part.content) for part in response.parts
                                      if isinstance(part, TextPart)),
        }
        if context["empty_actionable_response"]:
            # Content-free diagnostics survive native Agent output retries.
            # Do not fabricate an action or add another provider retry here.
            context["request_shape"] = self._request_shape(
                messages, model_request_parameters)
        self.context_audits.append(context)
        details = dict(response.provider_details or {})
        live_path = getattr(self, 'live_audit_path', None)
        if live_path is not None:
            import json
            temporary = live_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(self.context_audits, ensure_ascii=False, indent=2))
            temporary.replace(live_path)
        details["context"] = context
        return replace(response, provider_details=details)


__all__ = [
    "ApiPlannerConfig", "NativeAuditedApiModel",
]
