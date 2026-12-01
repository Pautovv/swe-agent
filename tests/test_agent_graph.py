"""Unit tests for Procedural Memory, Subagents, Context Compaction, and LangGraph core."""

from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from langgraph.types import Command
from pydantic import BaseModel

from swe_agent.agent.graph import (
    STATIC_SYSTEM_PROMPT,
    AgentConfig,
    build_agent_graph,
    create_initial_state,
)
from swe_agent.config import Settings
from swe_agent.llm.client import (
    LLMClient,
    LLMResponse,
    ToolDefinition,
    UsageStats,
    ValidatedToolCall,
)
from swe_agent.memory.procedural import load_procedural_memory
from swe_agent.sandbox.docker_env import CommandResult, DockerSandbox
from swe_agent.tools.core import CoreToolkit


def _make_validated_call(
    call_id: str,
    name: str,
    arguments: dict[str, Any],
    tools: list[ToolDefinition] | None = None,
) -> ValidatedToolCall:
    parsed_model: BaseModel | None = None
    if tools:
        by_name = {t.name: t for t in tools}
        if name in by_name:
            parsed_model = by_name[name].args_model.model_validate(arguments)

    if parsed_model is None:
        class _FallbackArgs(BaseModel):
            pass

        parsed_model = _FallbackArgs()

    return ValidatedToolCall(
        id=call_id,
        name=name,
        raw_arguments=json.dumps(arguments),
        arguments=arguments,
        parsed_model=parsed_model,
    )


class RecordingFakeLLMClient:
    """Deterministic fake LLMClient recording exact messages and tools per call."""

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
        result = self._handler(len(self.calls), recorded, tools or [])
        if asyncio.iscoroutine(result):
            return await result
        return result


def test_procedural_memory_loads_agents_md_or_generates_summary(tmp_path: Path) -> None:
    # Auto-generated when AGENTS.md is absent
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nrequires-python = ">=3.12"\n'
        'dependencies = ["pytest", "ruff"]\n',
        encoding="utf-8",
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "uv.lock").write_text("", encoding="utf-8")

    auto_mem = load_procedural_memory(tmp_path)
    assert "Auto-generated" in auto_mem
    assert ">=3.12" in auto_mem
    assert "src/" in auto_mem
    assert "tests/" in auto_mem
    assert "uv run pytest" in auto_mem
    assert "uv run ruff check ." in auto_mem

    # AGENTS.md takes precedence when present
    (tmp_path / "AGENTS.md").write_text(
        "# Repo Rules\nAlways run `pytest -q` before finishing.\n",
        encoding="utf-8",
    )
    loaded = load_procedural_memory(tmp_path)
    assert "AGENTS.md" in loaded
    assert "Always run `pytest -q` before finishing." in loaded


async def test_prompt_caching_prefix_invariance(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
    settings = Settings(_env_file=None, hitl_enabled=False, compaction_token_threshold=100_000)
    toolkit = CoreToolkit(tmp_path)

    def handler(
        call_idx: int, recorded: dict[str, Any], tools: list[ToolDefinition]
    ) -> LLMResponse:
        if call_idx == 1:
            return LLMResponse(
                tool_calls=[
                    _make_validated_call(
                        "c1",
                        "manage_todo",
                        {
                            "items": [
                                {"content": "Map repo", "status": "in_progress"},
                                {"content": "Finish", "status": "pending"},
                            ]
                        },
                        tools,
                    )
                ],
                usage=UsageStats(prompt_tokens=100, completion_tokens=20),
            )
        if call_idx == 2:
            return LLMResponse(
                tool_calls=[
                    _make_validated_call("c2", "ast_repo_map", {"root_path": "."}, tools)
                ],
                usage=UsageStats(prompt_tokens=150, completion_tokens=15, cached_tokens=100),
            )
        return LLMResponse(
            tool_calls=[
                _make_validated_call("c3", "finish_task", {"summary": "Inspected mod.py"}, tools)
            ],
            usage=UsageStats(prompt_tokens=200, completion_tokens=10, cached_tokens=150),
        )

    fake_llm = RecordingFakeLLMClient(handler)
    graph = build_agent_graph(fake_llm, settings, toolkit)  # type: ignore[arg-type]

    result = await graph.ainvoke(
        create_initial_state("Inspect the module"),
        config={"configurable": {"thread_id": "prefix-test"}},
    )

    assert result["finished"] is True
    assert result["final_summary"] == "Inspected mod.py"
    assert len(fake_llm.calls) == 3

    # Strict byte-for-byte invariance of system prompt and tools across all 3 steps
    for call in fake_llm.calls:
        assert call["messages"][0] == {"role": "system", "content": STATIC_SYSTEM_PROMPT}
        assert call["tools"] == fake_llm.calls[0]["tools"]
        assert "Map repo" not in call["messages"][0]["content"]

    # Strict append-only prefix property across steps 1 -> 2 -> 3
    m1 = fake_llm.calls[0]["messages"]
    m2 = fake_llm.calls[1]["messages"]
    m3 = fake_llm.calls[2]["messages"]
    assert m2[: len(m1)] == m1
    assert m3[: len(m2)] == m2

    # Dynamic TODO is appended at the tail of messages[]
    assert "[Current Plan / TODO]" in m2[-1]["content"]
    assert "Map repo" in m2[-1]["content"]


async def test_evaluator_gate_blocks_finish_until_verification_passes(tmp_path: Path) -> None:
    target = tmp_path / "calc.py"
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    mock_sandbox = MagicMock(spec=DockerSandbox)
    mock_sandbox.exec_command.return_value = CommandResult(exit_code=0, stdout="1 passed")

    settings = Settings(_env_file=None, hitl_enabled=False, compaction_token_threshold=100_000)
    toolkit = CoreToolkit(tmp_path, sandbox=mock_sandbox)

    def handler(
        call_idx: int, recorded: dict[str, Any], tools: list[ToolDefinition]
    ) -> LLMResponse:
        if call_idx == 1:
            return LLMResponse(
                tool_calls=[
                    _make_validated_call(
                        "c1",
                        "apply_search_replace",
                        {
                            "path": "calc.py",
                            "search_block": "    return a - b",
                            "replace_block": "    return a + b",
                        },
                        tools,
                    )
                ]
            )
        if call_idx == 2:
            # Attempt premature finish_task without running pytest/ruff
            return LLMResponse(
                tool_calls=[
                    _make_validated_call(
                        "c2", "finish_task", {"summary": "Fixed add()"}, tools
                    )
                ]
            )
        if call_idx == 3:
            # Verify with pytest
            return LLMResponse(
                tool_calls=[
                    _make_validated_call("c3", "run_bash", {"command": "pytest -q"}, tools)
                ]
            )
        return LLMResponse(
            tool_calls=[
                _make_validated_call(
                    "c4", "finish_task", {"summary": "Fixed add() and verified pytest"}, tools
                )
            ]
        )

    fake_llm = RecordingFakeLLMClient(handler)
    graph = build_agent_graph(fake_llm, settings, toolkit)  # type: ignore[arg-type]

    result = await graph.ainvoke(
        create_initial_state("Fix add()"),
        config={"configurable": {"thread_id": "eval-gate"}},
    )

    assert result["finished"] is True
    assert result["last_verification_passed"] is True
    assert result["files_modified_since_last_verification"] is False
    assert len(fake_llm.calls) == 4
    # Call 3 must see the explicit evaluator block message in the last tool response
    assert "Blocked finish_task" in fake_llm.calls[2]["messages"][-1]["content"]

    # When enable_evaluator_loop=False, finish_task succeeds immediately after edit
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    def handler_no_eval(
        call_idx: int, recorded: dict[str, Any], tools: list[ToolDefinition]
    ) -> LLMResponse:
        if call_idx == 1:
            return LLMResponse(
                tool_calls=[
                    _make_validated_call(
                        "c1",
                        "apply_search_replace",
                        {
                            "path": "calc.py",
                            "search_block": "    return a - b",
                            "replace_block": "    return a + b",
                        },
                        tools,
                    )
                ]
            )
        return LLMResponse(
            tool_calls=[
                _make_validated_call("c2", "finish_task", {"summary": "Done without eval"}, tools)
            ]
        )

    fake_llm_no_eval = RecordingFakeLLMClient(handler_no_eval)
    graph_no_eval = build_agent_graph(
        fake_llm_no_eval,  # type: ignore[arg-type]
        settings,
        toolkit,
        config=AgentConfig(enable_evaluator_loop=False),
    )
    res_no_eval = await graph_no_eval.ainvoke(
        create_initial_state("Fix add()"),
        config={"configurable": {"thread_id": "no-eval-gate"}},
    )
    assert res_no_eval["finished"] is True
    assert len(fake_llm_no_eval.calls) == 2


async def test_context_compaction_triggers_at_threshold(tmp_path: Path) -> None:
    big_file = tmp_path / "big.py"
    big_file.write_text("\n".join(f"x_{i} = {i} * 12345" for i in range(1, 120)), encoding="utf-8")

    # Low threshold so reading big.py triggers compaction before step 3
    settings = Settings(_env_file=None, hitl_enabled=False, compaction_token_threshold=350)
    toolkit = CoreToolkit(tmp_path)

    def handler(
        call_idx: int, recorded: dict[str, Any], tools: list[ToolDefinition]
    ) -> LLMResponse:
        if recorded["model"] == settings.fast_model:
            return LLMResponse(
                content=(
                    "## Goal\nInspect big.py\n\n"
                    "## Explored Files\nbig.py\n\n"
                    "## Applied Edits\nNone\n\n"
                    "## Current Errors\nNone\n\n"
                    "## Remaining Steps\nFinish task"
                ),
                usage=UsageStats(prompt_tokens=90, completion_tokens=30),
            )

        orchestrator_calls = sum(
            1 for c in fake_llm.calls if c["model"] == settings.orchestrator_model
        )
        if orchestrator_calls == 1:
            return LLMResponse(
                tool_calls=[
                    _make_validated_call(
                        "c_todo",
                        "manage_todo",
                        {"items": [{"content": "Read big.py", "status": "in_progress"}]},
                        tools,
                    )
                ]
            )
        if orchestrator_calls == 2:
            return LLMResponse(
                tool_calls=[
                    _make_validated_call(
                        "c_read",
                        "smart_read_file",
                        {"path": "big.py", "start_line": 1, "end_line": 110},
                        tools,
                    )
                ]
            )
        return LLMResponse(
            tool_calls=[
                _make_validated_call(
                    "c_done", "finish_task", {"summary": "Compacted and finished"}, tools
                )
            ]
        )

    fake_llm = RecordingFakeLLMClient(handler)
    graph = build_agent_graph(fake_llm, settings, toolkit)  # type: ignore[arg-type]

    result = await graph.ainvoke(
        create_initial_state("Read big.py"),
        config={"configurable": {"thread_id": "compaction-test"}},
    )

    assert result["finished"] is True
    assert result["compaction_count"] >= 1

    compaction_calls = [c for c in fake_llm.calls if c["model"] == settings.fast_model]
    assert len(compaction_calls) >= 1

    orch_calls = [c for c in fake_llm.calls if c["model"] == settings.orchestrator_model]
    last_orch_msgs = orch_calls[-1]["messages"]
    assert last_orch_msgs[0] == {"role": "system", "content": STATIC_SYSTEM_PROMPT}
    assert "[Compacted Context Snapshot]" in last_orch_msgs[1]["content"]
    assert "[Current Plan / TODO]" in last_orch_msgs[1]["content"]
    assert "Read big.py" in last_orch_msgs[1]["content"]


async def test_parallel_subagents_and_explorer_isolation(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

    mock_sandbox = MagicMock(spec=DockerSandbox)
    mock_sandbox.exec_command.return_value = CommandResult(exit_code=0, stdout="2 passed")

    settings = Settings(_env_file=None, hitl_enabled=False, compaction_token_threshold=100_000)
    toolkit = CoreToolkit(tmp_path, sandbox=mock_sandbox)

    active_subagents = 0
    max_concurrent = 0
    explorer_tool_names: list[str] = []
    verifier_tool_names: list[str] = []

    async def handler(
        call_idx: int, recorded: dict[str, Any], tools: list[ToolDefinition]
    ) -> LLMResponse:
        nonlocal active_subagents, max_concurrent
        if recorded["model"] == settings.fast_model:
            active_subagents += 1
            max_concurrent = max(max_concurrent, active_subagents)
            try:
                await asyncio.sleep(0.03)
                sys_msg = recorded["messages"][0]["content"]
                if "Explorer" in sys_msg:
                    explorer_tool_names[:] = recorded["tool_names"]
                    if len(recorded["messages"]) == 2:
                        return LLMResponse(
                            tool_calls=[
                                _make_validated_call(
                                    "sub_exp_1",
                                    "ast_repo_map",
                                    {"root_path": "."},
                                    tools,
                                )
                            ]
                        )
                    return LLMResponse(content="Found app.py:greet at L1-L2.")

                verifier_tool_names[:] = recorded["tool_names"]
                if len(recorded["messages"]) == 2:
                    return LLMResponse(
                        tool_calls=[
                            _make_validated_call(
                                "sub_ver_1",
                                "run_bash",
                                {"command": "pytest -q"},
                                tools,
                            )
                        ]
                    )
                return LLMResponse(content="pytest passed (2 passed).")
            finally:
                active_subagents -= 1

        if call_idx == 1:
            return LLMResponse(
                tool_calls=[
                    _make_validated_call(
                        "p1",
                        "spawn_subagent",
                        {"role": "explorer", "task_description": "Map app.py"},
                        tools,
                    ),
                    _make_validated_call(
                        "p2",
                        "spawn_subagent",
                        {"role": "verifier", "task_description": "Run pytest"},
                        tools,
                    ),
                ]
            )
        return LLMResponse(
            tool_calls=[
                _make_validated_call("p3", "finish_task", {"summary": "Subagents completed"}, tools)
            ]
        )

    fake_llm = RecordingFakeLLMClient(handler)
    graph = build_agent_graph(fake_llm, settings, toolkit)  # type: ignore[arg-type]

    result = await graph.ainvoke(
        create_initial_state("Explore and verify"),
        config={"configurable": {"thread_id": "parallel-subagents"}},
    )

    assert result["finished"] is True
    assert max_concurrent == 2
    assert set(explorer_tool_names) == {
        "ast_repo_map",
        "smart_read_file",
        "grep_search",
        "git_read_only",
    }
    assert "apply_search_replace" not in explorer_tool_names
    assert "run_bash" not in explorer_tool_names
    assert set(verifier_tool_names) == {"run_bash", "smart_read_file"}
    assert result["last_verification_passed"] is True


async def test_hitl_interrupt_and_resume(tmp_path: Path) -> None:
    target = tmp_path / "code.py"
    target.write_text("VALUE = 1\n", encoding="utf-8")

    settings = Settings(_env_file=None, hitl_enabled=True, compaction_token_threshold=100_000)
    toolkit = CoreToolkit(tmp_path)

    def handler(
        call_idx: int, recorded: dict[str, Any], tools: list[ToolDefinition]
    ) -> LLMResponse:
        if call_idx == 1:
            return LLMResponse(
                tool_calls=[
                    _make_validated_call(
                        "edit_1",
                        "apply_search_replace",
                        {
                            "path": "code.py",
                            "search_block": "VALUE = 1",
                            "replace_block": "VALUE = 2",
                        },
                        tools,
                    )
                ]
            )
        return LLMResponse(
            tool_calls=[
                _make_validated_call("fin_1", "finish_task", {"summary": "Updated VALUE"}, tools)
            ]
        )

    fake_llm = RecordingFakeLLMClient(handler)
    graph = build_agent_graph(
        fake_llm,  # type: ignore[arg-type]
        settings,
        toolkit,
        config=AgentConfig(enable_evaluator_loop=False),
    )
    thread_cfg = {"configurable": {"thread_id": "hitl-approve"}}

    paused = await graph.ainvoke(create_initial_state("Update VALUE"), config=thread_cfg)
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["actions"][0]["tool"] == "apply_search_replace"
    # File MUST remain untouched before user approves
    assert target.read_text(encoding="utf-8") == "VALUE = 1\n"

    resumed = await graph.ainvoke(Command(resume={"approved": True}), config=thread_cfg)
    assert resumed["finished"] is True
    assert target.read_text(encoding="utf-8") == "VALUE = 2\n"

    # Rejection path keeps file untouched and informs the model
    target.write_text("VALUE = 1\n", encoding="utf-8")
    fake_llm_reject = RecordingFakeLLMClient(handler)
    graph_reject = build_agent_graph(
        fake_llm_reject,  # type: ignore[arg-type]
        settings,
        toolkit,
        config=AgentConfig(enable_evaluator_loop=False),
    )
    reject_cfg = {"configurable": {"thread_id": "hitl-reject"}}
    paused_2 = await graph_reject.ainvoke(create_initial_state("Update VALUE"), config=reject_cfg)
    assert "__interrupt__" in paused_2

    resumed_reject = await graph_reject.ainvoke(
        Command(resume={"approved": False, "reason": "Do not touch code.py"}),
        config=reject_cfg,
    )
    assert resumed_reject["finished"] is True
    assert target.read_text(encoding="utf-8") == "VALUE = 1\n"
    assert "rejected by user" in fake_llm_reject.calls[1]["messages"][-1]["content"]


async def test_ablation_flags_control_tools(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, hitl_enabled=False)
    toolkit = CoreToolkit(tmp_path)

    def handler(
        call_idx: int, recorded: dict[str, Any], tools: list[ToolDefinition]
    ) -> LLMResponse:
        return LLMResponse(content="done")

    fake_llm = RecordingFakeLLMClient(handler)
    graph = build_agent_graph(
        fake_llm,  # type: ignore[arg-type]
        settings,
        toolkit,
        config=AgentConfig(
            enable_context_engineering=False,
            enable_subagents=False,
            enable_evaluator_loop=False,
        ),
    )
    await graph.ainvoke(
        create_initial_state("No CE or subagents"),
        config={"configurable": {"thread_id": "ablation-test"}},
    )

    tool_names = fake_llm.calls[0]["tool_names"]
    assert "ast_repo_map" not in tool_names
    assert "spawn_subagent" not in tool_names
    assert "smart_read_file" in tool_names
    assert "apply_search_replace" in tool_names
    assert "run_bash" in tool_names
    assert "manage_todo" in tool_names
    assert "finish_task" in tool_names


# Ensure LLMClient import is explicitly referenced cleanly if needed for typing
_LLM_CLIENT_TYPE = LLMClient
