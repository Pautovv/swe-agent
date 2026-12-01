"""Native AsyncOpenAI client over OpenRouter with provider pinning and tool validation."""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Mapping, Sequence
from contextlib import suppress
from typing import Any, Literal

from openai import (
    APIConnectionError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from swe_agent.config import Settings


class LLMResponseError(RuntimeError):
    """Raised when the upstream LLM response is structurally empty."""


class UsageStats(BaseModel):
    """Token accounting parsed safely from OpenAI / OpenRouter responses."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cache_hit_rate(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return min(self.cached_tokens / self.prompt_tokens, 1.0)

    def __add__(self, other: UsageStats) -> UsageStats:
        return UsageStats(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
        )


def _get_field(obj: Any, key: str) -> Any:
    """Read an attribute or mapping/model_extra entry without raising."""
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(key)
    value = getattr(obj, key, None)
    if value is not None:
        return value
    model_extra = getattr(obj, "model_extra", None)
    if isinstance(model_extra, Mapping):
        return model_extra.get(key)
    return None


def _as_non_negative_int(value: Any) -> int | None:
    """Return value if it is an int >= 0 (excluding bool and mocks), else None."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def parse_usage(usage: Any) -> UsageStats:
    """Extract prompt, completion, and cached tokens from an OpenAI/OpenRouter usage object."""
    if usage is None:
        return UsageStats()

    prompt_tokens = _as_non_negative_int(_get_field(usage, "prompt_tokens")) or 0
    completion_tokens = _as_non_negative_int(_get_field(usage, "completion_tokens")) or 0

    details = _get_field(usage, "prompt_tokens_details")
    candidate_values = (
        _get_field(details, "cached_tokens"),
        _get_field(details, "cache_read_tokens"),
        _get_field(usage, "cached_tokens"),
        _get_field(usage, "prompt_cache_hit_tokens"),
        _get_field(usage, "cache_read_input_tokens"),
    )

    cached_tokens = 0
    for candidate in candidate_values:
        parsed = _as_non_negative_int(candidate)
        if parsed is not None and parsed > 0:
            cached_tokens = parsed
            break

    return UsageStats(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
    )


def _make_strict_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively enforce strict OpenAI JSON schema rules on object nodes."""
    strict_schema = copy.deepcopy(schema)

    def _visit(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                _visit(item)
            return

        if not isinstance(node, dict):
            return

        is_object = node.get("type") == "object" or "properties" in node
        if is_object:
            node["additionalProperties"] = False
            properties = node.get("properties")
            if isinstance(properties, dict):
                node["required"] = list(properties.keys())

        for key in ("$defs", "definitions", "properties"):
            child = node.get(key)
            if isinstance(child, dict):
                for subnode in child.values():
                    _visit(subnode)

        for key in ("items", "additionalProperties"):
            child = node.get(key)
            if isinstance(child, (dict, list)):
                _visit(child)

        for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
            child = node.get(key)
            if isinstance(child, list):
                _visit(child)

    _visit(strict_schema)
    return strict_schema


class ToolDefinition(BaseModel):
    """Schema definition for an agent tool backed by a Pydantic args model."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    args_model: type[BaseModel]
    strict: bool = False

    def to_openai_tool(self, *, strict_override: bool | None = None) -> dict[str, Any]:
        """Serialize to OpenAI Chat Completions tool specification."""
        use_strict = self.strict if strict_override is None else strict_override
        parameters = self.args_model.model_json_schema()
        if use_strict:
            parameters = _make_strict_json_schema(parameters)

        function_spec: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "parameters": parameters,
        }
        if use_strict:
            function_spec["strict"] = True

        return {
            "type": "function",
            "function": function_spec,
        }


class ValidatedToolCall(BaseModel):
    """A tool call whose JSON payload and Pydantic schema both validated."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str
    name: str
    raw_arguments: str
    arguments: dict[str, Any]
    parsed_model: BaseModel
    extra_content: dict[str, Any] | None = None


class ToolCallValidationError(BaseModel):
    """Structured tool-call validation failure suitable for LLM self-correction."""

    tool_call_id: str
    tool_name: str
    raw_arguments: str
    error_type: Literal["unknown_tool", "invalid_json", "schema_validation"]
    message: str
    details: list[dict[str, Any]] = Field(default_factory=list)
    extra_content: dict[str, Any] | None = None

    def to_tool_message(self) -> dict[str, Any]:
        """Format this validation error as an OpenAI tool-role feedback message."""
        payload = {
            "error": {
                "type": self.error_type,
                "tool": self.tool_name,
                "message": self.message,
                "details": self.details,
                "instruction": (
                    "Fix the tool call arguments to match the declared schema and try again."
                ),
            }
        }
        return {
            "role": "tool",
            "tool_call_id": self.tool_call_id,
            "name": self.tool_name,
            "content": json.dumps(payload, ensure_ascii=False),
        }


class LLMResponse(BaseModel):
    """Normalized LLM completion output with validated tool calls and usage."""

    content: str | None = None
    tool_calls: list[ValidatedToolCall] = Field(default_factory=list)
    validation_errors: list[ToolCallValidationError] = Field(default_factory=list)
    usage: UsageStats = Field(default_factory=UsageStats)
    model: str = ""
    finish_reason: str | None = None
    retries_used: int = 0


def _extract_extra_content(call: Any) -> dict[str, Any] | None:
    extra = _get_field(call, "extra_content")
    if isinstance(extra, Mapping):
        return dict(extra)
    return None


def _serialize_raw_tool_calls(raw_tool_calls: Sequence[Any]) -> list[dict[str, Any]]:
    """Convert SDK tool call objects into plain Chat Completions assistant dicts."""
    serialized: list[dict[str, Any]] = []
    for call in raw_tool_calls:
        call_id = _get_field(call, "id") or ""
        function = _get_field(call, "function")
        name = _get_field(function, "name") or ""
        arguments = _get_field(function, "arguments")
        if arguments is None:
            arguments = ""
        item: dict[str, Any] = {
            "id": call_id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": arguments,
            },
        }
        extra_content = _extract_extra_content(call)
        if extra_content is not None:
            item["extra_content"] = extra_content
        serialized.append(item)
    return serialized


class LLMClient:
    """AsyncOpenAI wrapper configured for OpenRouter pinning and tool validation."""

    def __init__(
        self,
        settings: Settings,
        client: AsyncOpenAI | None = None,
        *,
        tracer: Any | None = None,
        rate_limit_max_retries: int = 5,
        rate_limit_base_delay: float = 2.0,
    ) -> None:
        self._settings = settings
        self._owns_client = client is None
        self._tracer = tracer
        self._rate_limit_max_retries = rate_limit_max_retries
        self._rate_limit_base_delay = rate_limit_base_delay

        if client is not None:
            self._client = client
            return

        default_headers: dict[str, str] = {}
        is_openrouter = "openrouter.ai" in settings.openrouter_base_url.lower()
        if is_openrouter:
            if settings.openrouter_site_url:
                default_headers["HTTP-Referer"] = settings.openrouter_site_url
            if settings.openrouter_app_name:
                default_headers["X-Title"] = settings.openrouter_app_name

        self._client = AsyncOpenAI(
            api_key=settings.openrouter_api_key.get_secret_value(),
            base_url=settings.openrouter_base_url,
            timeout=settings.llm_timeout_seconds,
            default_headers=default_headers or None,
        )

    async def close(self) -> None:
        """Close the underlying AsyncOpenAI client if owned by this instance."""
        if self._owns_client:
            await self._client.close()

    async def __aenter__(self) -> LLMClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    def _build_extra_body(
        self, extra_body: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        merged = copy.deepcopy(extra_body) if extra_body is not None else {}
        if self._settings.provider_order:
            merged["provider"] = {
                "order": list(self._settings.provider_order),
                "allow_fallbacks": self._settings.allow_fallbacks,
            }
        return merged or None

    def validate_tool_call(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        raw_arguments: str,
        tool_map: Mapping[str, ToolDefinition],
        extra_content: dict[str, Any] | None = None,
    ) -> ValidatedToolCall | ToolCallValidationError:
        """Validate raw JSON arguments from a model tool call against its Pydantic model."""
        tool_def = tool_map.get(tool_name)
        if tool_def is None:
            available = sorted(tool_map.keys())
            return ToolCallValidationError(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                raw_arguments=raw_arguments,
                error_type="unknown_tool",
                message=f"Unknown tool '{tool_name}'. Available tools: {available}",
                details=[{"available_tools": available}],
                extra_content=extra_content,
            )

        try:
            parsed = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            return ToolCallValidationError(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                raw_arguments=raw_arguments,
                error_type="invalid_json",
                message=f"Invalid JSON arguments for tool '{tool_name}': {exc.msg}",
                details=[{"pos": exc.pos, "lineno": exc.lineno, "colno": exc.colno}],
                extra_content=extra_content,
            )

        if not isinstance(parsed, dict):
            return ToolCallValidationError(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                raw_arguments=raw_arguments,
                error_type="invalid_json",
                message=(
                    f"Tool '{tool_name}' arguments must decode to a JSON object, "
                    f"got {type(parsed).__name__}."
                ),
                extra_content=extra_content,
            )

        try:
            validated_model = tool_def.args_model.model_validate(parsed)
        except ValidationError as exc:
            details = [
                {
                    "loc": ".".join(str(part) for part in err.get("loc", ())) or "<root>",
                    "msg": err.get("msg", "validation error"),
                    "type": err.get("type", "value_error"),
                }
                for err in exc.errors(include_url=False)
            ]
            summary = "; ".join(f"{item['loc']}: {item['msg']}" for item in details)
            return ToolCallValidationError(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                raw_arguments=raw_arguments,
                error_type="schema_validation",
                message=f"Schema validation failed for tool '{tool_name}': {summary}",
                details=details,
                extra_content=extra_content,
            )

        return ValidatedToolCall(
            id=tool_call_id,
            name=tool_name,
            raw_arguments=raw_arguments,
            arguments=validated_model.model_dump(),
            parsed_model=validated_model,
            extra_content=extra_content,
        )

    async def _create_completion_with_backoff(
        self,
        request_kwargs: dict[str, Any],
        *,
        fallback_non_strict_tools: list[dict[str, Any]] | None = None,
    ) -> Any:
        """Execute chat.completions.create with 429/5xx backoff and strict->non-strict fallback."""
        current_kwargs = dict(request_kwargs)
        used_strict_fallback = False

        for retry_idx in range(self._rate_limit_max_retries + 1):
            try:
                return await self._client.chat.completions.create(**current_kwargs)
            except BadRequestError:
                has_strict = any(
                    isinstance(t, Mapping)
                    and isinstance(t.get("function"), Mapping)
                    and t["function"].get("strict") is True
                    for t in (current_kwargs.get("tools") or ())
                )
                if (
                    has_strict
                    and not used_strict_fallback
                    and fallback_non_strict_tools is not None
                ):
                    used_strict_fallback = True
                    current_kwargs["tools"] = fallback_non_strict_tools
                    continue
                raise
            except (RateLimitError, InternalServerError, APIConnectionError) as exc:
                if retry_idx >= self._rate_limit_max_retries:
                    raise
                delay = min(self._rate_limit_base_delay * (2**retry_idx), 35.0)
                response = getattr(exc, "response", None)
                retry_after = (
                    response.headers.get("retry-after")
                    if response is not None and hasattr(response, "headers")
                    else None
                )
                if retry_after is not None:
                    with suppress(ValueError):
                        delay = max(delay, min(float(retry_after), 60.0))
                await asyncio.sleep(delay)

        raise LLMResponseError("Exhausted transport retries.")

    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        model: str | None = None,
        tools: Sequence[ToolDefinition] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        strict_tools: bool | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_retries: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Send a chat completion request with automatic tool-call validation retries."""
        target_model = model or self._settings.orchestrator_model
        retries = (
            self._settings.tool_validation_max_retries
            if max_retries is None
            else max_retries
        )
        if retries < 0:
            raise ValueError("max_retries must be >= 0")

        tool_map: dict[str, ToolDefinition] = {tool.name: tool for tool in (tools or ())}
        serialized_tools = (
            [tool.to_openai_tool(strict_override=strict_tools) for tool in tools]
            if tools
            else None
        )
        fallback_non_strict_tools = (
            [tool.to_openai_tool(strict_override=False) for tool in tools]
            if tools
            else None
        )
        merged_extra_body = self._build_extra_body(extra_body)

        working_messages = [dict(msg) for msg in messages]
        total_usage = UsageStats()

        if self._tracer is not None:
            gen_cm = self._tracer.generation(
                "llm_completion",
                model=target_model,
                input_data={"message_count": len(messages), "tool_count": len(tool_map)},
            )
        else:
            gen_cm = None

        gen_handle = gen_cm.__enter__() if gen_cm is not None else None
        try:
            for attempt in range(retries + 1):
                request_kwargs: dict[str, Any] = {
                    "model": target_model,
                    "messages": working_messages,
                }
                if serialized_tools is not None:
                    request_kwargs["tools"] = serialized_tools
                if tool_choice is not None:
                    request_kwargs["tool_choice"] = tool_choice
                if temperature is not None:
                    request_kwargs["temperature"] = temperature
                if max_tokens is not None:
                    request_kwargs["max_tokens"] = max_tokens
                if merged_extra_body is not None:
                    request_kwargs["extra_body"] = merged_extra_body

                raw_response = await self._create_completion_with_backoff(
                    request_kwargs,
                    fallback_non_strict_tools=fallback_non_strict_tools,
                )
                total_usage = total_usage + parse_usage(_get_field(raw_response, "usage"))

                choices = _get_field(raw_response, "choices")
                if not choices:
                    raise LLMResponseError("LLM response contained no choices.")

                choice = choices[0]
                message = _get_field(choice, "message")
                content = _get_field(message, "content")
                raw_tool_calls = _get_field(message, "tool_calls") or []
                finish_reason = _get_field(choice, "finish_reason")
                response_model = _get_field(raw_response, "model") or target_model

                validated_calls: list[ValidatedToolCall] = []
                validation_errors: list[ToolCallValidationError] = []
                results_in_order: list[ValidatedToolCall | ToolCallValidationError] = []

                for raw_call in raw_tool_calls:
                    call_id = _get_field(raw_call, "id") or ""
                    function = _get_field(raw_call, "function")
                    tool_name = _get_field(function, "name") or ""
                    raw_args = _get_field(function, "arguments")
                    if raw_args is None:
                        raw_args = ""
                    extra_content = _extract_extra_content(raw_call)

                    result = self.validate_tool_call(
                        tool_call_id=call_id,
                        tool_name=tool_name,
                        raw_arguments=raw_args,
                        tool_map=tool_map,
                        extra_content=extra_content,
                    )
                    results_in_order.append(result)
                    if isinstance(result, ToolCallValidationError):
                        validation_errors.append(result)
                    else:
                        validated_calls.append(result)

                if not validation_errors or attempt >= retries:
                    llm_response = LLMResponse(
                        content=content,
                        tool_calls=validated_calls,
                        validation_errors=validation_errors,
                        usage=total_usage,
                        model=response_model,
                        finish_reason=finish_reason,
                        retries_used=attempt,
                    )
                    if gen_handle is not None:
                        gen_handle.record_usage(
                            total_usage,
                            model=response_model,
                            output={
                                "content_preview": (content or "")[:300],
                                "tool_calls": [tc.name for tc in validated_calls],
                                "validation_errors": len(validation_errors),
                            },
                            metadata={"retries_used": attempt, "finish_reason": finish_reason},
                        )
                    return llm_response

                working_messages.append(
                    {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": _serialize_raw_tool_calls(raw_tool_calls),
                    }
                )
                for result in results_in_order:
                    if isinstance(result, ToolCallValidationError):
                        working_messages.append(result.to_tool_message())
                    else:
                        working_messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": result.id,
                                "name": result.name,
                                "content": json.dumps(
                                    {
                                        "status": "deferred",
                                        "message": (
                                            "Execution deferred because sibling tool calls in this "
                                            "turn had validation errors. Resubmit corrected calls."
                                        ),
                                    }
                                ),
                            }
                        )
        finally:
            if gen_cm is not None:
                gen_cm.__exit__(None, None, None)

        raise LLMResponseError("Unexpected exit from completion retry loop.")
