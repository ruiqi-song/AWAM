"""PydanticAI model adapter for the frozen local Qwen VLM.

Conversation ownership, retries, tool scheduling, and cancellation belong to
RPent/PydanticAI. This adapter translates the complete native RPent transcript
and does not implement an additional context policy or task state machine.
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import hashlib
import io
import json
from pathlib import Path
import re
import time
from typing import Any, Mapping

from PIL import Image
from pydantic_ai import RunContext
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.test import TestStreamedResponse
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage

from awam.contracts.common import ContractError
from awam.planner.models.qwen_backend import (
    InProcessQwenAgent,
    InProcessQwenConfig,
)


_JSON_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FUNCTION_TOOL_CALL = re.compile(
    r"<tool_call>\s*<function=([^>]+)>\s*(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_FUNCTION_PARAMETER = re.compile(
    r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", re.DOTALL
)

# RPent retains the authoritative text/tool conversation. Each action returns
# one synchronized Head/Left-Wrist/Right-Wrist triplet in its original history
# position; the bounded provider projection must not synthesize a nine-view J
# request or reorder images across turns.
PINNED_MEMORY_TOOLS = {"read_text_file"}
def _contains_image(value: Any) -> bool:
    """Recognize RPent image content even when wrapped by a result object."""
    if isinstance(value, BinaryContent):
        return value.is_image
    if isinstance(value, (list, tuple)):
        return any(_contains_image(item) for item in value)
    if hasattr(value, "content"):
        return _contains_image(value.content)
    return False


def _arguments_match_schema(arguments: Any, schema: Mapping[str, Any]) -> bool:
    if not isinstance(arguments, dict):
        return False
    try:
        from jsonschema import SchemaError, ValidationError, validate

        validate(arguments, dict(schema))
    except (ImportError, SchemaError, ValidationError):
        return False
    return True


def _native_function_arguments(
    body: str, schema: Mapping[str, Any]
) -> dict[str, Any]:
    """Decode Qwen native parameter text using the live RPent JSON schema.

    Qwen's ``<parameter=...>`` syntax has no independent type marker. Keep
    declared strings verbatim and JSON-decode non-string values so integer,
    number, boolean, array, object and null arguments reach PydanticAI with the
    same types as ordinary JSON tool calls.
    """
    properties = schema.get("properties") or {}
    arguments: dict[str, Any] = {}
    for raw_key, raw_value in _FUNCTION_PARAMETER.findall(body):
        key = raw_key.strip()
        value = raw_value.strip()
        declared = properties.get(key) if isinstance(properties, Mapping) else None
        declared_type = declared.get("type") if isinstance(declared, Mapping) else None
        if declared_type == "string" or (
            isinstance(declared_type, list) and "string" in declared_type
        ):
            arguments[key] = value
            continue
        try:
            arguments[key] = json.loads(value)
        except (TypeError, ValueError):
            arguments[key] = value
    return arguments


class Qwen35PydanticModel(Model):
    """Local Qwen backend implementing only PydanticAI's Model boundary."""

    def __init__(
        self,
        config: InProcessQwenConfig,
        *,
        backend: InProcessQwenAgent | None = None,
    ) -> None:
        super().__init__()
        self.config = config.validate()
        self.backend = backend or InProcessQwenAgent(config=self.config)
        self.context_audits: list[dict[str, Any]] = []
        self._last_wire_audit: dict[str, Any] = {}
        self._model_input_capture_dir: Path | None = None
        self._model_input_capture_index = 0

    def set_model_input_capture(self, directory: Path | None) -> None:
        """Persist exact provider inputs for an explicitly scoped audit run."""
        self._model_input_capture_dir = directory
        self._model_input_capture_index = 0
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)


    def _capture_model_input(
        self, *, wire: list[dict[str, Any]], images: list[Image.Image],
        prompt: str, tools: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        if self._model_input_capture_dir is None:
            return None
        turn = self._model_input_capture_index
        self._model_input_capture_index += 1
        target = self._model_input_capture_dir / f"call_{turn:03d}"
        target.mkdir(parents=True, exist_ok=False)
        image_index: dict[int, int] = {id(value): index for index, value in enumerate(images)}

        def serializable(value: Any) -> Any:
            if isinstance(value, Image.Image):
                return {"type": "captured_image", "image_index": image_index[id(value)]}
            if isinstance(value, Mapping):
                return {str(key): serializable(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [serializable(item) for item in value]
            return value

        prompt_path = target / "prompt.txt"
        messages_path = target / "messages.json"
        tools_path = target / "tools.json"
        prompt_path.write_text(prompt)
        messages_path.write_text(json.dumps(
            serializable(wire), indent=2, ensure_ascii=False) + "\n")
        tools_path.write_text(json.dumps(tools, indent=2, ensure_ascii=False) + "\n")
        captured_images = []
        for index, value in enumerate(images):
            path = target / f"image_{index:02d}.png"
            value.save(path, format="PNG")
            captured_images.append({
                "path": str(path.resolve()),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "mode": value.mode,
                "size": list(value.size),
            })
        return {
            "schema": "awam-qwen-model-input-capture-v1",
            "call_index": turn,
            "directory": str(target.resolve()),
            "prompt_path": str(prompt_path.resolve()),
            "prompt_sha256": hashlib.sha256(prompt_path.read_bytes()).hexdigest(),
            "messages_path": str(messages_path.resolve()),
            "messages_sha256": hashlib.sha256(messages_path.read_bytes()).hexdigest(),
            "tools_path": str(tools_path.resolve()),
            "tools_sha256": hashlib.sha256(tools_path.read_bytes()).hexdigest(),
            "images": captured_images,
        }

    @property
    def model_name(self) -> str:
        return Path(self.config.model_path).resolve().name

    @property
    def system(self) -> str:
        return "qwen-local"

    @staticmethod
    def _content(
        value: Any,
        images: list[Image.Image],
        *,
        include_images: bool = True,
        image_limit: int | None = None,
    ) -> list[dict[str, Any]]:
        values = value if isinstance(value, (list, tuple)) else [value]
        result: list[dict[str, Any]] = []
        for item in values:
            if isinstance(item, BinaryContent) and item.is_image:
                if not include_images:
                    continue
                if image_limit is not None and image_limit <= 0:
                    continue
                image = Image.open(io.BytesIO(item.data)).convert("RGB")
                image.load()
                images.append(image)
                result.append({"type": "image", "image": image})
                if image_limit is not None:
                    image_limit -= 1
            elif isinstance(item, str):
                result.append({"type": "text", "text": item})
            elif hasattr(item, "content"):
                result.extend(Qwen35PydanticModel._content(
                    item.content, images, include_images=include_images
                ))
            else:
                result.append({
                    "type": "text",
                    "text": json.dumps(item, ensure_ascii=False, default=str),
                })
        return result

    def _wire_messages(
        self, messages: list[ModelMessage]
    ) -> tuple[list[dict[str, Any]], list[Image.Image]]:
        """Translate the complete native RPent transcript without policy logic."""
        wire: list[dict[str, Any]] = []
        images: list[Image.Image] = []
        memory_hashes: list[str] = []
        dispatch_count = 0

        for message in messages:
            if not isinstance(message, ModelRequest):
                continue
            if message.instructions:
                wire.append({"role": "system", "content": message.instructions})
                break
            system_part = next((
                part for part in message.parts
                if isinstance(part, SystemPromptPart)
            ), None)
            if system_part is not None:
                wire.append({"role": "system", "content": system_part.content})
                break

        for message in messages:
            if isinstance(message, ModelRequest):
                for part in message.parts:
                    if isinstance(part, SystemPromptPart):
                        continue
                    if isinstance(part, UserPromptPart):
                        wire.append({
                            "role": "user",
                            "content": self._content(part.content, images),
                        })
                    elif isinstance(part, ToolReturnPart):
                        wire.append({
                            "role": "tool",
                            "name": part.tool_name,
                            "tool_call_id": part.tool_call_id,
                            "content": self._content(part.content, images),
                        })
                        if part.tool_name in PINNED_MEMORY_TOOLS:
                            rendered = json.dumps(
                                part.content, ensure_ascii=False, default=str,
                                sort_keys=True).encode()
                            memory_hashes.append(hashlib.sha256(rendered).hexdigest())
                    elif isinstance(part, RetryPromptPart):
                        wire.append({
                            "role": "user",
                            "content": self._content(part.content, images),
                        })
            elif isinstance(message, ModelResponse):
                text = "\n".join(
                    part.content for part in message.parts
                    if isinstance(part, TextPart)
                )
                calls = []
                for part in message.parts:
                    if not isinstance(part, ToolCallPart):
                        continue
                    if part.tool_name == "execute_primitive":
                        dispatch_count += 1
                    calls.append({
                        "id": part.tool_call_id,
                        "type": "function",
                        "function": {
                            "name": part.tool_name,
                            "arguments": part.args_as_dict(),
                        },
                    })
                row: dict[str, Any] = {"role": "assistant", "content": text}
                if calls:
                    row["tool_calls"] = calls
                wire.append(row)

        self._last_wire_audit = {
            "rpent_message_count": len(messages),
            "submitted_message_count": len(wire),
            "submitted_image_count": len(images),
            "dispatch_count": dispatch_count,
            "pinned_memory_tool_count": len(memory_hashes),
            "pinned_memory_sha256": memory_hashes,
            "memory_context_projection": "native_complete_history",
        }
        return wire, images

    @staticmethod
    def _tool_calls(
        text: str, available: Mapping[str, Mapping[str, Any]]
    ) -> tuple[list[ToolCallPart], list[str]]:
        accepted: list[ToolCallPart] = []
        rejected: list[str] = []
        for match in _JSON_TOOL_CALL.finditer(text):
            try:
                payload = json.loads(match.group(1))
                name = str(payload["name"])
                arguments = dict(payload.get("arguments", {}))
            except (KeyError, TypeError, ValueError) as exc:
                rejected.append(f"invalid JSON tool call: {exc}")
                continue
            # Forward calls to known tools unchanged. PydanticAI owns argument
            # validation and its retry lifecycle; pre-filtering here discards
            # the precise schema error that the model needs to self-correct.
            if name in available:
                accepted.append(ToolCallPart(name, arguments, tool_call_id="qwen-0"))
            else:
                rejected.append(name)
        for match in _FUNCTION_TOOL_CALL.finditer(text):
            name = match.group(1).strip()
            arguments = _native_function_arguments(
                match.group(2), available.get(name, {})
            )
            if name in available:
                accepted.append(ToolCallPart(name, arguments, tool_call_id="qwen-0"))
            else:
                rejected.append(name)
        return accepted[:1], rejected

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        import torch

        self.backend.load()
        from awam.planner.models.history import RobotReasonHistory
        if not hasattr(self, '_reason_history'):
            self._reason_history = RobotReasonHistory()
        submitted, reason_projection = self._reason_history.project(messages)
        wire, images = self._wire_messages(submitted)
        declarations = [
            *model_request_parameters.function_tools,
            *model_request_parameters.output_tools,
        ]
        available = {
            declaration.name: declaration.parameters_json_schema
            for declaration in declarations
        }
        # RPent owns the complete callable surface. The Qwen adapter translates
        # the declarations byte-for-byte into the provider format; it does not
        # hide tools, impose bootstrap stages, or add private schema fields.
        tools = [{
            "type": "function",
            "function": {
                "name": declaration.name,
                "description": declaration.description or "",
                "parameters": declaration.parameters_json_schema,
            },
        } for declaration in declarations]
        prompt = self.backend.processor.apply_chat_template(
            wire,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.config.enable_thinking,
            tools=tools or None,
        )
        input_capture = self._capture_model_input(
            wire=wire, images=images, prompt=prompt, tools=tools)
        inputs = self.backend.processor(
            text=[prompt], images=images or None, padding=True, return_tensors="pt"
        )
        if hasattr(inputs, "to"):
            inputs = inputs.to(self.backend.model.device)
        input_tokens = int(inputs["input_ids"].shape[1])
        audit = {
            "owner": "rpent-native-request+qwen-translation",
            "prior_reason_projection":reason_projection,
            "rpent_message_count": self._last_wire_audit.get(
                "rpent_message_count", len(messages)),
            "submitted_message_count": len(wire),
            "submitted_image_count": len(images),
            "visual_observation_limit": None,
            "dispatch_count": self._last_wire_audit.get("dispatch_count", 0),
            "pinned_memory_tool_count": self._last_wire_audit.get(
                "pinned_memory_tool_count", 0),
            "pinned_memory_sha256": self._last_wire_audit.get(
                "pinned_memory_sha256", []),
            "memory_context_projection": self._last_wire_audit.get(
                "memory_context_projection", "none"),
            "input_tokens": input_tokens,
            "model_input_capture": input_capture,
            # Preserve the exact model-visible text and callable surface for
            # post-run Judgment-tool review. Images remain losslessly stored
            # as episode artifacts and are aligned by request index.
            "submitted_prompt": prompt,
            "submitted_tools": tools,
        }
        self.context_audits.append(audit)
        limit = int((model_settings or {}).get("max_tokens") or self.config.max_new_tokens)
        started = time.perf_counter()
        generated = None
        try:
            with torch.inference_mode():
                generated = self.backend.model.generate(
                    **inputs, max_new_tokens=limit, do_sample=False,
                )
            output_tokens = int(generated.shape[1] - input_tokens)
            text = self.backend.processor.batch_decode(
                generated[:, input_tokens:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()
            audit["raw_model_output"] = text
            audit["output_tokens"] = output_tokens
        except Exception as exc:
            raise ContractError(
                f"Qwen PydanticAI inference failed: {type(exc).__name__}: {exc}"
            ) from exc
        finally:
            generated = None
            inputs = None
            torch.cuda.empty_cache()

        calls, rejected = self._tool_calls(text, available)
        reached_output_limit = output_tokens >= limit
        incomplete_native_tool = bool(
            "<tool_call>" in text
            and ("</tool_call>" not in text or "</function>" not in text)
        )
        audit["generation_stop"] = (
            "token_limit" if reached_output_limit else "model_stop")
        audit["tool_call_parse_status"] = (
            "accepted" if calls else
            "truncated_native_tool_call" if reached_output_limit and incomplete_native_tool else
            "rejected_or_missing")
        generated_plain = _FUNCTION_TOOL_CALL.sub(
            "", _JSON_TOOL_CALL.sub("", text)).strip()
        plain = generated_plain
        audit["assistant_reason"] = plain or None
        audit["accepted_tool_calls"] = [{
            "name": call.tool_name, "arguments": call.args_as_dict()
        } for call in calls]
        parts: list[Any] = []
        if plain and not (self.config.require_tool_call and not calls):
            parts.append(TextPart(plain))
        parts.extend(calls)
        if self.config.require_tool_call and not calls:
            # Let PydanticAI return an unknown-tool retry to the same Agent
            # conversation.  Never synthesize a robot action from model prose.
            parts.append(ToolCallPart(
                "__valid_tool_call_required__", {}, tool_call_id="qwen-retry"))
        if rejected:
            if not self.config.require_tool_call or calls:
                parts.append(TextPart(
                    "Rejected tool call not present in the current RPent schema: "
                    + ", ".join(rejected)
                ))
        if not parts:
            raise ContractError("Qwen returned neither text nor a valid tool call")
        return ModelResponse(
            parts,
            model_name=self.model_name,
            provider_name=self.system,
            usage=RequestUsage(
                input_tokens=input_tokens, output_tokens=output_tokens
            ),
            provider_details={
                "inference_seconds": time.perf_counter() - started,
                "context": audit,
            },
        )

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
            messages, model_settings, model_request_parameters
        )
        yield TestStreamedResponse(
            model_request_parameters=model_request_parameters,
            _model_name=self.model_name,
            _structured_response=response,
            _messages=messages,
            _provider_name=self.system,
        )


__all__ = [
    "Qwen35PydanticModel", "_arguments_match_schema",
    "_native_function_arguments",
]
