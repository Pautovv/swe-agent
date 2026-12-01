"""Unit tests for Settings and LLMClient."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from openai import BadRequestError, RateLimitError
from pydantic import BaseModel, Field

from swe_agent.config import Settings
from swe_agent.llm.client import (
    LLMClient,
    LLMResponse,
    LLMResponseError,
    ToolDefinition,
    parse_usage,
)


class NestedFilter(BaseModel):
    glob: str
    ignore_case: bool = False


class ReadFileArgs(BaseModel):
    path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    filter_opts: NestedFilter | None = None


class GrepArgs(BaseModel):
    pattern: str


def _make_mock_openai(responses: list[Any]) -> MagicMock:
    client = MagicMock()
    client.chat = MagicMock()
    client.chat.completions = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=responses)
    client.close = AsyncMock()
    return client


def _make_chat_response(
    *,
    content: str | None = None,
    tool_calls: list[tuple[str, str, str]] | None = None,
    usage: Any = None,
    model: str = "anthropic/claude-sonnet-4",
    finish_reason: str = "stop",
) -> SimpleNamespace:
    sdk_tool_calls = None
    if tool_calls is not None:
        sdk_tool_calls = [
            SimpleNamespace(
                id=call_id,
                type="function",
                function=SimpleNamespace(name=name, arguments=args),
            )
            for call_id, name, args in tool_calls
        ]

    message = SimpleNamespace(content=content, tool_calls=sdk_tool_calls)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage, model=model)


def test_settings_defaults_and_provider_order_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = Settings(_env_file=None)
    assert defaults.orchestrator_model == "anthropic/claude-sonnet-4"
    assert defaults.fast_model == "google/gemini-2.5-flash"
    assert defaults.allow_fallbacks is False
    assert defaults.provider_order == []
    assert defaults.compaction_token_threshold == 40_000
    assert defaults.offload_char_limit == 2_000
    assert defaults.max_steps == 40
    assert defaults.hitl_enabled is True

    monkeypatch.setenv("PROVIDER_ORDER", "Anthropic, Amazon Bedrock ")
    csv_settings = Settings(_env_file=None)
    assert csv_settings.provider_order == ["Anthropic", "Amazon Bedrock"]

    monkeypatch.setenv("PROVIDER_ORDER", '["DeepInfra", "Together"]')
    json_settings = Settings(_env_file=None)
    assert json_settings.provider_order == ["DeepInfra", "Together"]


async def test_provider_pinning_extra_body() -> None:
    settings = Settings(
        _env_file=None,
        provider_order=["Anthropic", "Amazon Bedrock"],
        allow_fallbacks=False,
    )
    mock_openai = _make_mock_openai(
        [
            _make_chat_response(
                content="ok",
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )
        ]
    )
    llm = LLMClient(settings, client=mock_openai)

    caller_extra = {"transforms": ["middle-out"]}
    await llm.complete(
        [{"role": "user", "content": "hi"}],
        extra_body=caller_extra,
    )

    assert caller_extra == {"transforms": ["middle-out"]}
    kwargs = mock_openai.chat.completions.create.call_args.kwargs
    assert kwargs["extra_body"] == {
        "transforms": ["middle-out"],
        "provider": {
            "order": ["Anthropic", "Amazon Bedrock"],
            "allow_fallbacks": False,
        },
    }


async def test_omits_provider_when_provider_order_empty() -> None:
    settings = Settings(_env_file=None, provider_order=[])
    mock_openai = _make_mock_openai([_make_chat_response(content="ok")])
    llm = LLMClient(settings, client=mock_openai)

    await llm.complete([{"role": "user", "content": "hi"}])

    kwargs = mock_openai.chat.completions.create.call_args.kwargs
    assert "extra_body" not in kwargs


def test_tool_definition_strict_schema_generation() -> None:
    tool_non_strict = ToolDefinition(
        name="read_file",
        description="Read file lines",
        args_model=ReadFileArgs,
        strict=False,
    )
    non_strict_payload = tool_non_strict.to_openai_tool()
    assert "strict" not in non_strict_payload["function"]
    assert non_strict_payload["function"]["parameters"].get("additionalProperties") is None

    strict_payload = tool_non_strict.to_openai_tool(strict_override=True)
    fn = strict_payload["function"]
    assert fn["strict"] is True
    params = fn["parameters"]
    assert params["additionalProperties"] is False
    assert set(params["required"]) == {"path", "start_line", "end_line", "filter_opts"}
    nested_def = params["$defs"]["NestedFilter"]
    assert nested_def["additionalProperties"] is False
    assert set(nested_def["required"]) == {"glob", "ignore_case"}


async def test_valid_tool_call_succeeds_without_retries() -> None:
    settings = Settings(_env_file=None)
    tool = ToolDefinition(
        name="read_file",
        description="Read lines from a file",
        args_model=ReadFileArgs,
        strict=True,
    )
    mock_openai = _make_mock_openai(
        [
            _make_chat_response(
                tool_calls=[
                    (
                        "call_1",
                        "read_file",
                        json.dumps({"path": "src/app.py", "start_line": 1, "end_line": 20}),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
                finish_reason="tool_calls",
            )
        ]
    )
    llm = LLMClient(settings, client=mock_openai)

    result = await llm.complete(
        [{"role": "user", "content": "Read src/app.py"}],
        tools=[tool],
    )

    assert isinstance(result, LLMResponse)
    assert result.retries_used == 0
    assert result.validation_errors == []
    assert len(result.tool_calls) == 1
    assert isinstance(result.tool_calls[0].parsed_model, ReadFileArgs)
    assert result.tool_calls[0].parsed_model.path == "src/app.py"
    assert result.usage.total_tokens == 120


async def test_invalid_json_triggers_retry_and_recovers() -> None:
    settings = Settings(_env_file=None, tool_validation_max_retries=2)
    tool = ToolDefinition(
        name="read_file",
        description="Read lines from a file",
        args_model=ReadFileArgs,
    )
    mock_openai = _make_mock_openai(
        [
            _make_chat_response(
                tool_calls=[("call_bad", "read_file", '{"path": "a.py", "start_line": ')],
                usage=SimpleNamespace(prompt_tokens=50, completion_tokens=10),
                finish_reason="tool_calls",
            ),
            _make_chat_response(
                tool_calls=[
                    (
                        "call_good",
                        "read_file",
                        json.dumps({"path": "a.py", "start_line": 1, "end_line": 10}),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=80, completion_tokens=15),
                finish_reason="tool_calls",
            ),
        ]
    )
    llm = LLMClient(settings, client=mock_openai)
    original_messages = [{"role": "user", "content": "Read a.py"}]

    result = await llm.complete(original_messages, tools=[tool])

    assert len(original_messages) == 1
    assert mock_openai.chat.completions.create.await_count == 2
    assert result.retries_used == 1
    assert result.validation_errors == []
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "call_good"
    assert result.usage.prompt_tokens == 130
    assert result.usage.completion_tokens == 25

    second_call_messages = mock_openai.chat.completions.create.call_args_list[1].kwargs["messages"]
    assert second_call_messages[1]["role"] == "assistant"
    assert second_call_messages[2]["role"] == "tool"
    assert second_call_messages[2]["tool_call_id"] == "call_bad"
    error_payload = json.loads(second_call_messages[2]["content"])
    assert error_payload["error"]["type"] == "invalid_json"


async def test_schema_validation_exhausts_max_retries_without_crashing() -> None:
    settings = Settings(_env_file=None, tool_validation_max_retries=2)
    tool = ToolDefinition(
        name="read_file",
        description="Read lines from a file",
        args_model=ReadFileArgs,
    )
    bad_args = json.dumps({"path": "a.py", "start_line": 0, "end_line": "oops"})
    mock_openai = _make_mock_openai(
        [
            _make_chat_response(
                tool_calls=[("c1", "read_file", bad_args)],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            ),
            _make_chat_response(
                tool_calls=[("c2", "read_file", bad_args)],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5),
            ),
            _make_chat_response(
                tool_calls=[("c3", "read_file", bad_args)],
                usage=SimpleNamespace(prompt_tokens=30, completion_tokens=5),
            ),
        ]
    )
    llm = LLMClient(settings, client=mock_openai)

    result = await llm.complete([{"role": "user", "content": "Read a.py"}], tools=[tool])

    assert mock_openai.chat.completions.create.await_count == 3
    assert result.retries_used == 2
    assert result.tool_calls == []
    assert len(result.validation_errors) == 1
    err = result.validation_errors[0]
    assert err.error_type == "schema_validation"
    assert {d["loc"] for d in err.details} == {"start_line", "end_line"}
    assert result.usage.prompt_tokens == 60


async def test_unknown_tool_returns_structured_error() -> None:
    settings = Settings(_env_file=None, tool_validation_max_retries=0)
    tool = ToolDefinition(name="grep", description="Search", args_model=GrepArgs)
    mock_openai = _make_mock_openai(
        [
            _make_chat_response(
                tool_calls=[("call_u", "nonexistent_tool", '{"pattern": "x"}')],
            )
        ]
    )
    llm = LLMClient(settings, client=mock_openai)

    result = await llm.complete([{"role": "user", "content": "search"}], tools=[tool])

    assert len(result.validation_errors) == 1
    assert result.validation_errors[0].error_type == "unknown_tool"
    assert "grep" in result.validation_errors[0].message


async def test_mixed_batch_sends_tool_messages_for_all_calls_on_retry() -> None:
    settings = Settings(_env_file=None, tool_validation_max_retries=1)
    grep_tool = ToolDefinition(name="grep", description="Search", args_model=GrepArgs)
    read_tool = ToolDefinition(name="read_file", description="Read", args_model=ReadFileArgs)

    mock_openai = _make_mock_openai(
        [
            _make_chat_response(
                tool_calls=[
                    ("call_valid", "grep", '{"pattern": "TODO"}'),
                    ("call_invalid", "read_file", '{"path": "x.py"}'),
                ]
            ),
            _make_chat_response(
                tool_calls=[
                    ("call_valid_2", "grep", '{"pattern": "TODO"}'),
                    (
                        "call_fixed",
                        "read_file",
                        '{"path": "x.py", "start_line": 1, "end_line": 5}',
                    ),
                ]
            ),
        ]
    )
    llm = LLMClient(settings, client=mock_openai)

    result = await llm.complete(
        [{"role": "user", "content": "Inspect"}],
        tools=[grep_tool, read_tool],
    )

    assert result.retries_used == 1
    assert result.validation_errors == []
    assert [tc.name for tc in result.tool_calls] == ["grep", "read_file"]

    retry_messages = mock_openai.chat.completions.create.call_args_list[1].kwargs["messages"]
    tool_msgs = [m for m in retry_messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_valid", "call_invalid"]
    assert json.loads(tool_msgs[0]["content"])["status"] == "deferred"
    assert json.loads(tool_msgs[1]["content"])["error"]["type"] == "schema_validation"


async def test_empty_choices_raises_llm_response_error() -> None:
    settings = Settings(_env_file=None)
    mock_openai = _make_mock_openai([SimpleNamespace(choices=[], usage=None)])
    llm = LLMClient(settings, client=mock_openai)

    with pytest.raises(LLMResponseError):
        await llm.complete([{"role": "user", "content": "hi"}])


def test_parse_usage_variants() -> None:
    # OpenAI standard prompt_tokens_details object
    stats_obj = parse_usage(
        SimpleNamespace(
            prompt_tokens=1000,
            completion_tokens=200,
            prompt_tokens_details=SimpleNamespace(cached_tokens=800),
        )
    )
    assert stats_obj.prompt_tokens == 1000
    assert stats_obj.completion_tokens == 200
    assert stats_obj.cached_tokens == 800
    assert stats_obj.cache_hit_rate == pytest.approx(0.8)

    # Dict format with prompt_tokens_details
    stats_dict = parse_usage(
        {
            "prompt_tokens": 500,
            "completion_tokens": 50,
            "prompt_tokens_details": {"cached_tokens": 250},
        }
    )
    assert stats_dict.cached_tokens == 250

    # OpenRouter / DeepSeek prompt_cache_hit_tokens
    stats_deepseek = parse_usage(
        SimpleNamespace(
            prompt_tokens=400,
            completion_tokens=40,
            prompt_tokens_details=SimpleNamespace(cached_tokens=0),
            model_extra={"prompt_cache_hit_tokens": 300},
        )
    )
    assert stats_deepseek.cached_tokens == 300

    # OpenRouter / Anthropic cache_read_input_tokens
    stats_anthropic = parse_usage(
        {
            "prompt_tokens": 600,
            "completion_tokens": 60,
            "cache_read_input_tokens": 450,
        }
    )
    assert stats_anthropic.cached_tokens == 450

    # Missing details or None usage
    assert parse_usage(SimpleNamespace(prompt_tokens=10, completion_tokens=5)).cached_tokens == 0
    empty = parse_usage(None)
    assert empty.prompt_tokens == 0
    assert empty.completion_tokens == 0
    assert empty.cached_tokens == 0
    assert empty.cache_hit_rate == 0.0


async def test_rate_limit_backoff_and_strict_fallback() -> None:
    settings = Settings(_env_file=None)
    tool = ToolDefinition(name="grep", description="Search", args_model=GrepArgs, strict=True)

    dummy_req = httpx.Request("POST", "https://example.com/v1/chat/completions")
    bad_req = BadRequestError(
        "strict not supported",
        response=httpx.Response(400, request=dummy_req),
        body=None,
    )
    rate_lim = RateLimitError(
        "rate limit",
        response=httpx.Response(429, request=dummy_req),
        body=None,
    )
    ok_resp = _make_chat_response(
        tool_calls=[("c_ok", "grep", '{"pattern": "hello"}')],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5),
    )

    mock_openai = _make_mock_openai([bad_req, rate_lim, ok_resp])
    llm = LLMClient(
        settings,
        client=mock_openai,
        rate_limit_max_retries=2,
        rate_limit_base_delay=0.001,
    )

    result = await llm.complete([{"role": "user", "content": "search"}], tools=[tool])
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].arguments == {"pattern": "hello"}
    assert mock_openai.chat.completions.create.await_count == 3

    first_tools = mock_openai.chat.completions.create.call_args_list[0].kwargs["tools"]
    second_tools = mock_openai.chat.completions.create.call_args_list[1].kwargs["tools"]
    assert first_tools[0]["function"].get("strict") is True
    assert "strict" not in second_tools[0]["function"]
