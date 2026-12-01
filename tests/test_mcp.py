"""Tests for MCP stdio servers, lazy MCPManager, and Cache-Safe Progressive Disclosure."""

from __future__ import annotations

import asyncio
import copy
import json
import subprocess
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from swe_agent.agent.graph import (
    STATIC_SYSTEM_PROMPT,
    AgentConfig,
    build_agent_graph,
    create_initial_state,
)
from swe_agent.config import Settings
from swe_agent.llm.client import LLMResponse, ToolDefinition, UsageStats, ValidatedToolCall
from swe_agent.mcp_integration.client import MCPManager
from swe_agent.tools.core import CoreToolkit


def _init_temp_git_repo(repo_dir: Path) -> None:
    def _git(*args: str) -> None:
        subprocess.run(
            ["git", *args],
            cwd=repo_dir,
            check=True,
            capture_output=True,
            text=True,
        )

    _git("init")
    _git("config", "user.name", "Test Bot")
    _git("config", "user.email", "test@example.com")

    sample = repo_dir / "sample.py"
    sample.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    _git("add", "sample.py")
    _git("commit", "-m", "Initial commit: add sample.py")

    # Introduce an uncommitted change so git_diff(ref="HEAD") has content
    sample.write_text(
        "def add(a: int, b: int) -> int:\n    return a + b + 0\n",
        encoding="utf-8",
    )


def _make_validated_call(
    call_id: str,
    name: str,
    arguments: dict[str, Any],
    tools: list[ToolDefinition],
) -> ValidatedToolCall:
    by_name = {t.name: t for t in tools}
    if name in by_name:
        parsed_model: BaseModel = by_name[name].args_model.model_validate(arguments)
    else:
        class _Fallback(BaseModel):
            pass

        parsed_model = _Fallback()
    return ValidatedToolCall(
        id=call_id,
        name=name,
        raw_arguments=json.dumps(arguments),
        arguments=arguments,
        parsed_model=parsed_model,
    )


class _RecordingFakeLLM:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[ToolDefinition] | None = None,
        strict_tools: bool | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        recorded = {
            "messages": copy.deepcopy(messages),
            "model": model,
            "tools": [t.to_openai_tool(strict_override=strict_tools) for t in (tools or [])],
            "tool_names": [t.name for t in (tools or [])],
        }
        self.calls.append(recorded)
        res = self._handler(len(self.calls), recorded, tools or [])
        if asyncio.iscoroutine(res):
            return await res
        return res


async def test_mcp_manager_git_server_stdio(tmp_path: Path) -> None:
    _init_temp_git_repo(tmp_path)

    async with MCPManager.for_repository(tmp_path) as manager:
        assert manager.available_servers == ["docs", "git"]
        assert manager.active_servers == []

        # Calling a tool before activation returns an explicit instruction
        not_active = await manager.call_tool("git", "git_log", {"max_count": 5})
        assert "not active" in not_active
        assert "activate_mcp_server" in not_active

        # Lazy activation discovers schemas
        catalog_raw = await manager.activate_server("git")
        assert manager.active_servers == ["git"]
        catalog = json.loads(catalog_raw)
        tool_names = {t["name"] for t in catalog["tools"]}
        assert tool_names == {"git_log", "git_diff", "git_blame"}

        # Real git_log call over stdio
        log_out = await manager.call_tool("git", "git_log", {"max_count": 5})
        assert "Initial commit: add sample.py" in log_out

        # Real git_diff call over stdio
        diff_out = await manager.call_tool("git", "git_diff", {"ref": "HEAD"})
        assert "return a + b + 0" in diff_out

        # Real git_blame call over stdio
        blame_out = await manager.call_tool(
            "git", "git_blame", {"path": "sample.py", "start_line": 1, "end_line": 2}
        )
        assert "Test Bot" in blame_out

        # Missing required arg is caught before proxying
        missing_arg = await manager.call_tool("git", "git_blame", {})
        assert "missing required argument" in missing_arg


async def test_mcp_manager_docs_server_stdio(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "architecture.md").write_text(
        "# Architecture\n\nPrompt Caching requires a strictly static prefix.\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=secret\n", encoding="utf-8")

    async with MCPManager.for_repository(tmp_path) as manager:
        catalog_raw = await manager.activate_server("docs")
        catalog = json.loads(catalog_raw)
        assert {t["name"] for t in catalog["tools"]} == {"search_docs", "read_doc"}

        search_out = await manager.call_tool("docs", "search_docs", {"query": "Prompt Caching"})
        assert "docs/architecture.md:3:" in search_out
        assert "Prompt Caching" in search_out

        doc_out = await manager.call_tool("docs", "read_doc", {"path": "docs/architecture.md"})
        assert "# Architecture" in doc_out

        blocked_env = await manager.call_tool("docs", "read_doc", {"path": ".env"})
        assert "Blocked" in blocked_env


async def test_mcp_progressive_disclosure_preserves_tools_prefix(tmp_path: Path) -> None:
    _init_temp_git_repo(tmp_path)
    settings = Settings(_env_file=None, hitl_enabled=False, compaction_token_threshold=100_000)
    toolkit = CoreToolkit(tmp_path)

    def handler(
        call_idx: int, recorded: dict[str, Any], tools: list[ToolDefinition]
    ) -> LLMResponse:
        if call_idx == 1:
            return LLMResponse(
                tool_calls=[
                    _make_validated_call(
                        "m1",
                        "activate_mcp_server",
                        {"server_name": "git"},
                        tools,
                    )
                ],
                usage=UsageStats(prompt_tokens=100, completion_tokens=15),
            )
        if call_idx == 2:
            return LLMResponse(
                tool_calls=[
                    _make_validated_call(
                        "m2",
                        "call_mcp_tool",
                        {
                            "server_name": "git",
                            "tool_name": "git_log",
                            "arguments": {"max_count": 5},
                        },
                        tools,
                    )
                ],
                usage=UsageStats(prompt_tokens=180, completion_tokens=20, cached_tokens=100),
            )
        return LLMResponse(
            tool_calls=[
                _make_validated_call(
                    "m3",
                    "finish_task",
                    {"summary": "Checked git history via MCP"},
                    tools,
                )
            ],
            usage=UsageStats(prompt_tokens=240, completion_tokens=15, cached_tokens=180),
        )

    fake_llm = _RecordingFakeLLM(handler)
    async with MCPManager.for_repository(tmp_path) as manager:
        graph = build_agent_graph(
            fake_llm,  # type: ignore[arg-type]
            settings,
            toolkit,
            mcp_manager=manager,
        )
        result = await graph.ainvoke(
            create_initial_state("Inspect recent git commits"),
            config={"configurable": {"thread_id": "mcp-progressive-disclosure"}},
        )

    assert result["finished"] is True
    assert len(fake_llm.calls) == 3

    # CRITICAL INVARIANT: tools[] is byte-for-byte identical before and after activate_mcp_server
    tools_before = fake_llm.calls[0]["tools"]
    tools_after_activate = fake_llm.calls[1]["tools"]
    tools_after_call = fake_llm.calls[2]["tools"]
    assert tools_before == tools_after_activate == tools_after_call

    # Only the 2 static MCP meta-tools exist in tools[]; discovered schemas never enter tools[]
    tool_names = fake_llm.calls[1]["tool_names"]
    assert "activate_mcp_server" in tool_names
    assert "call_mcp_tool" in tool_names
    assert "git_log" not in tool_names
    assert "git_diff" not in tool_names
    assert "git_blame" not in tool_names

    # System prompt remains byte-for-byte unchanged, schemas appear in tool_result at tail
    for call in fake_llm.calls:
        assert call["messages"][0] == {"role": "system", "content": STATIC_SYSTEM_PROMPT}

    assert "git_log" in fake_llm.calls[1]["messages"][-1]["content"]
    assert "Initial commit: add sample.py" in fake_llm.calls[2]["messages"][-1]["content"]


async def test_mcp_ablation_flags(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, hitl_enabled=False)
    toolkit = CoreToolkit(tmp_path)

    def handler(
        call_idx: int, recorded: dict[str, Any], tools: list[ToolDefinition]
    ) -> LLMResponse:
        return LLMResponse(content="done")

    async with MCPManager.for_repository(tmp_path) as manager:
        fake_no_mcp = _RecordingFakeLLM(handler)
        graph_no_mcp = build_agent_graph(
            fake_no_mcp,  # type: ignore[arg-type]
            settings,
            toolkit,
            config=AgentConfig(enable_mcp=False),
            mcp_manager=manager,
        )
        await graph_no_mcp.ainvoke(
            create_initial_state("No MCP"),
            config={"configurable": {"thread_id": "ablation-no-mcp"}},
        )
        assert "activate_mcp_server" not in fake_no_mcp.calls[0]["tool_names"]
        assert "call_mcp_tool" not in fake_no_mcp.calls[0]["tool_names"]

        fake_no_ce = _RecordingFakeLLM(handler)
        graph_no_ce = build_agent_graph(
            fake_no_ce,  # type: ignore[arg-type]
            settings,
            toolkit,
            config=AgentConfig(enable_context_engineering=False, enable_mcp=True),
            mcp_manager=manager,
        )
        await graph_no_ce.ainvoke(
            create_initial_state("No CE"),
            config={"configurable": {"thread_id": "ablation-no-ce"}},
        )
        assert "activate_mcp_server" not in fake_no_ce.calls[0]["tool_names"]
        assert "call_mcp_tool" not in fake_no_ce.calls[0]["tool_names"]
