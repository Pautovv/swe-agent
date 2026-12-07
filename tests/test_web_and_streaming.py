"""Tests for token-by-token LLMClient streaming, SessionStore, and FastAPI SSE API."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
from pydantic import BaseModel

from swe_agent.config import Settings
from swe_agent.llm.client import (
    LLMClient,
    LLMResponse,
    ToolDefinition,
    UsageStats,
    ValidatedToolCall,
)
from swe_agent.sandbox.docker_env import CommandResult
from swe_agent.web.server import SessionStore, create_app


class _EchoArgs(BaseModel):
    text: str


async def _async_chunk_stream(chunks: list[Any]) -> AsyncIterator[Any]:
    for chunk in chunks:
        yield chunk


def _make_streaming_openai(streams: list[Any]) -> MagicMock:
    client = MagicMock()
    client.chat = MagicMock()
    client.chat.completions = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=streams)
    client.close = AsyncMock()
    return client


def _chunk(
    *,
    content: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str | None = None,
    usage: Any = None,
    model: str | None = "anthropic/claude-sonnet-4",
    empty_choices: bool = False,
) -> SimpleNamespace:
    if empty_choices:
        return SimpleNamespace(choices=[], usage=usage, model=model)
    delta = SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
        tool_calls=tool_calls,
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage, model=model)


def _tc_delta(
    index: int,
    *,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
    extra_content: dict[str, Any] | None = None,
    thought_signature: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        index=index,
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
        extra_content=extra_content,
        thought_signature=thought_signature,
    )


async def test_llm_client_streaming_tokens_tool_reassembly_and_usage() -> None:
    settings = Settings(_env_file=None)
    tool = ToolDefinition(name="echo", description="Echo text", args_model=_EchoArgs)

    chunks = [
        _chunk(reasoning_content="Let me "),
        _chunk(reasoning_content="inspect."),
        _chunk(content="Hello "),
        _chunk(content="world"),
        _chunk(
            tool_calls=[
                _tc_delta(
                    0,
                    call_id="call_1",
                    name="echo",
                    arguments='{"te',
                    extra_content={"google": {"thought_signature": "sig_part"}},
                )
            ]
        ),
        _chunk(
            tool_calls=[
                _tc_delta(
                    0,
                    arguments='xt": "ok"}',
                    thought_signature="direct_sig",
                )
            ],
            finish_reason="tool_calls",
        ),
        _chunk(
            empty_choices=True,
            usage=SimpleNamespace(
                prompt_tokens=120,
                completion_tokens=30,
                prompt_tokens_details=SimpleNamespace(cached_tokens=80),
            ),
        ),
    ]

    mock_openai = _make_streaming_openai([_async_chunk_stream(chunks)])
    llm = LLMClient(settings, client=mock_openai)

    events: list[tuple[str, str]] = []

    async def on_token(kind: str, text: str) -> None:
        events.append((kind, text))

    resp = await llm.complete(
        [{"role": "user", "content": "hi"}],
        tools=[tool],
        on_token=on_token,
    )

    assert events == [
        ("thinking", "Let me "),
        ("thinking", "inspect."),
        ("content", "Hello "),
        ("content", "world"),
    ]
    assert resp.content == "Hello world"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "call_1"
    assert resp.tool_calls[0].arguments == {"text": "ok"}
    assert resp.tool_calls[0].extra_content == {
        "google": {"thought_signature": "sig_part"},
        "thought_signature": "direct_sig",
    }
    assert resp.usage.prompt_tokens == 120
    assert resp.usage.completion_tokens == 30
    assert resp.usage.cached_tokens == 80
    assert resp.finish_reason == "tool_calls"

    create_kwargs = mock_openai.chat.completions.create.call_args.kwargs
    assert create_kwargs["stream"] is True
    assert create_kwargs["stream_options"] == {"include_usage": True}


async def test_llm_client_streaming_fallback_and_validation_retry() -> None:
    settings = Settings(_env_file=None, tool_validation_max_retries=1)
    tool = ToolDefinition(name="echo", description="Echo text", args_model=_EchoArgs)

    dummy_req = httpx.Request("POST", "https://example.com/v1/chat/completions")
    bad_stream_opts = httpx.Response(400, request=dummy_req)
    from openai import BadRequestError

    bad_req_exc = BadRequestError(
        "stream_options is not supported",
        response=bad_stream_opts,
        body=None,
    )

    invalid_stream = _async_chunk_stream(
        [
            _chunk(
                tool_calls=[
                    _tc_delta(0, call_id="c1", name="echo", arguments="{broken json")
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    repaired_stream = _async_chunk_stream(
        [
            _chunk(
                tool_calls=[
                    _tc_delta(0, call_id="c2", name="echo", arguments='{"text": "fixed"}')
                ],
                finish_reason="tool_calls",
            )
        ]
    )

    mock_openai = _make_streaming_openai([bad_req_exc, invalid_stream, repaired_stream])
    llm = LLMClient(settings, client=mock_openai)

    tokens: list[str] = []
    resp = await llm.complete(
        [{"role": "user", "content": "hi"}],
        tools=[tool],
        on_token=lambda _kind, txt: tokens.append(txt),
    )

    assert resp.retries_used == 1
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].arguments == {"text": "fixed"}
    second_call_kwargs = mock_openai.chat.completions.create.call_args_list[1].kwargs
    assert "stream_options" not in second_call_kwargs


def test_session_store_persistence_roundtrip(tmp_path: Path) -> None:
    sessions_file = tmp_path / ".swe_ui_sessions.json"
    store = SessionStore(sessions_file)
    created = store.create(repo_path=str(tmp_path), preset="context_eng", hitl_enabled=False)

    assert created.title == "New chat"
    assert created.preset == "context_eng"
    assert created.hitl_enabled is False

    # Reload from disk into a fresh SessionStore instance
    reloaded_store = SessionStore(sessions_file)
    summaries = reloaded_store.list_summaries()
    assert len(summaries) == 1
    assert summaries[0].id == created.id

    loaded = reloaded_store.get(created.id)
    assert loaded is not None
    assert loaded.repo_path == str(tmp_path)
    assert reloaded_store.delete(created.id) is True
    assert SessionStore(sessions_file).list_summaries() == []


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.split("\n\n"):
        lines = [line for line in block.splitlines() if line and not line.startswith(":")]
        if not lines:
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in lines:
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


class _FakeSandbox:
    def __init__(self, repo_path: Path, _image: str) -> None:
        self.repo_path = repo_path
        self.started = False
        self.stopped = False

    def start(self) -> _FakeSandbox:
        self.started = True
        return self

    def stop(self) -> None:
        self.stopped = True

    def exec_command(self, cmd: str, timeout: int = 60) -> CommandResult:
        return CommandResult(exit_code=0, stdout=f"ran: {cmd}")


class _FakeStreamingLLMClient:
    def __init__(self) -> None:
        self.call_count = 0

    async def close(self) -> None:
        return None

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[ToolDefinition] | None = None,
        strict_tools: bool | None = None,
        on_token: Callable[[str, str], Awaitable[None] | None] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.call_count += 1
        by_name = {t.name: t for t in (tools or [])}

        if self.call_count == 1:
            if on_token is not None:
                res = on_token("thinking", "Need to run pytest.")
                if res is not None:
                    await res
            args = {"command": "pytest -q"}
            return LLMResponse(
                content=None,
                tool_calls=[
                    ValidatedToolCall(
                        id="tc_bash_1",
                        name="run_bash",
                        raw_arguments=json.dumps(args),
                        arguments=args,
                        parsed_model=by_name["run_bash"].args_model.model_validate(args),
                    )
                ],
                usage=UsageStats(prompt_tokens=100, completion_tokens=20, cached_tokens=50),
            )

        reply = "All checks passed cleanly."
        if on_token is not None:
            for chunk in ("All checks ", "passed cleanly."):
                res = on_token("content", chunk)
                if res is not None:
                    await res
        return LLMResponse(
            content=reply,
            tool_calls=[],
            usage=UsageStats(prompt_tokens=120, completion_tokens=10, cached_tokens=90),
        )


async def test_web_api_sse_hitl_interrupt_and_resume(tmp_path: Path) -> None:
    repo = tmp_path / "demo_repo"
    repo.mkdir()
    (repo / "app.py").write_text("def ok():\n    return True\n", encoding="utf-8")
    sessions_file = tmp_path / ".swe_ui_sessions.json"

    fake_sandbox = _FakeSandbox(repo, "swe-agent-sandbox:latest")
    fake_llm = _FakeStreamingLLMClient()

    app = create_app(
        sessions_path=sessions_file,
        sandbox_factory=lambda _r, _img: fake_sandbox,
        llm_client_factory=lambda _s, _t: fake_llm,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        create_resp = await client.post(
            "/api/sessions",
            json={"repo_path": str(repo), "preset": "full", "hitl_enabled": True},
        )
        assert create_resp.status_code == 201
        session_id = create_resp.json()["id"]

        run_resp = await client.post(
            f"/api/sessions/{session_id}/run",
            json={"task": "Run tests in the repository"},
        )
        assert run_resp.status_code == 200
        run_events = _parse_sse_events(run_resp.text)
        run_names = [name for name, _ in run_events]
        assert "thinking_delta" in run_names
        assert "hitl_interrupt" in run_names
        assert fake_sandbox.started is True
        assert fake_sandbox.stopped is False

        interrupt_data = next(data for name, data in run_events if name == "hitl_interrupt")
        assert interrupt_data["actions"][0]["tool"] == "run_bash"

        resume_resp = await client.post(
            f"/api/sessions/{session_id}/resume",
            json={"approved": True},
        )
        assert resume_resp.status_code == 200
        resume_events = _parse_sse_events(resume_resp.text)
        resume_names = [name for name, _ in resume_events]
        assert "tool_start" in resume_names
        assert "tool_end" in resume_names
        assert "token" in resume_names
        assert "final" in resume_names
        assert fake_sandbox.stopped is True

        final_data = next(data for name, data in resume_events if name == "final")
        assert final_data["content"] == "All checks passed cleanly."
        assert final_data["telemetry"]["steps"] == 2
        assert final_data["telemetry"]["total_tokens"] == 250

        persisted = await client.get(f"/api/sessions/{session_id}")
        assert persisted.status_code == 200
        msgs = persisted.json()["messages"]
        assert len(msgs) == 2
        assert msgs[1]["status"] == "done"
        assert msgs[1]["content"] == "All checks passed cleanly."


async def test_pick_folder_endpoint_selected_and_cancelled(
    tmp_path: Path, monkeypatch: Any
) -> None:
    app = create_app(sessions_path=tmp_path / ".swe_ui_sessions.json")
    transport = httpx.ASGITransport(app=app)

    class _FakeProc:
        def __init__(self, rc: int, out: bytes) -> None:
            self.returncode = rc
            self._out = out

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._out, b""

    async def _fake_exec_ok(*_args: Any, **_kwargs: Any) -> _FakeProc:
        return _FakeProc(0, b"/tmp/swe_demo_repo/\n")

    monkeypatch.setattr("swe_agent.web.server.asyncio.create_subprocess_exec", _fake_exec_ok)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ok_resp = await client.post("/api/pick-folder")
        assert ok_resp.status_code == 200
        assert ok_resp.json() == {"path": "/tmp/swe_demo_repo"}

        async def _fake_exec_cancel(*_args: Any, **_kwargs: Any) -> _FakeProc:
            return _FakeProc(1, b"")

        monkeypatch.setattr(
            "swe_agent.web.server.asyncio.create_subprocess_exec", _fake_exec_cancel
        )
        cancel_resp = await client.post("/api/pick-folder")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json() == {"cancelled": True}
