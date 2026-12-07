"""LangGraph StateGraph agent core with Prompt Caching invariance and HITL gates."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from swe_agent.agent.compaction import (
    compact_messages,
    format_todo_block,
    should_compact,
)
from swe_agent.agent.subagents import (
    SpawnSubagentArgs,
    SubagentResult,
    SubagentRunner,
    is_verification_command,
)
from swe_agent.config import Settings
from swe_agent.llm.client import LLMClient, ToolDefinition, UsageStats
from swe_agent.mcp_integration.client import MCPManager
from swe_agent.memory.procedural import load_procedural_memory
from swe_agent.observability.tracing import AgentTracer
from swe_agent.tools.core import (
    ApplySearchReplaceArgs,
    AstRepoMapArgs,
    CoreToolkit,
    RunBashArgs,
    SmartReadFileArgs,
)
from swe_agent.tools.guardrails import is_read_only_tool, requires_confirmation

# Strictly static prefix prompt — never inject timestamps, session IDs, or mutable state here.
STATIC_SYSTEM_PROMPT = (
    "You are an autonomous Software Engineering (SWE) agent working on a Python repository.\n\n"
    "Operating rules:\n"
    "1. On your very first step, create a concise 3-5 item execution plan using `manage_todo`. "
    "Update `manage_todo` as you progress.\n"
    "2. Explore efficiently: inspect structure with `ast_repo_map` or delegate read-only "
    'exploration to `spawn_subagent(role="explorer", ...)`, and read exact ranges via '
    "`smart_read_file`.\n"
    "3. Make minimal, targeted edits with `apply_search_replace` (unique search blocks only).\n"
    "4. Before calling `finish_task`, you MUST verify your changes with `pytest` and/or `ruff` "
    '(either via `run_bash` or `spawn_subagent(role="verifier", ...)`), and ensure all checks '
    "pass with exit code 0.\n"
    "5. If MCP tools are available, call `activate_mcp_server` first to discover tool schemas, "
    "then invoke them via `call_mcp_tool`.\n"
    "6. Never attempt to bypass sandbox or guardrail restrictions."
)


class AgentConfig(BaseModel):
    """Ablation-ready feature toggles for the SWE-agent graph."""

    enable_context_engineering: bool = True
    enable_subagents: bool = True
    enable_evaluator_loop: bool = True
    enable_mcp: bool = True
    hitl_enabled: bool | None = None
    max_steps: int | None = None
    strict_tools: bool = False


class TodoItem(BaseModel):
    """Single item in the agent's working-memory plan."""

    content: str = Field(min_length=1)
    status: Literal["pending", "in_progress", "done"] = "pending"


class ManageTodoArgs(BaseModel):
    """Arguments for manage_todo."""

    items: list[TodoItem] = Field(min_length=1, max_length=8)


class FinishTaskArgs(BaseModel):
    """Arguments for finish_task."""

    summary: str = Field(min_length=1, description="Concise summary of changes and verification.")


class ActivateMCPServerArgs(BaseModel):
    """Arguments for activate_mcp_server."""

    server_name: str = Field(
        min_length=1,
        description="MCP server name to activate (e.g. 'git', 'docs').",
    )


class CallMCPToolArgs(BaseModel):
    """Arguments for call_mcp_tool."""

    server_name: str = Field(min_length=1, description="Name of an active MCP server.")
    tool_name: str = Field(min_length=1, description="Name of the tool on that MCP server.")
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON object of arguments matching the tool's discovered input_schema.",
    )


class AgentState(TypedDict):
    """JSON/msgpack-serializable LangGraph state."""

    task: str
    messages: list[dict[str, Any]]
    todo: list[dict[str, str]]
    step_count: int
    max_steps: int
    files_modified_since_last_verification: bool
    last_verification_passed: bool
    pending_tool_calls: list[dict[str, Any]]
    hitl_decision: dict[str, Any]
    compaction_count: int
    total_usage: dict[str, int]
    finished: bool
    final_summary: str


def create_initial_state(task: str, *, max_steps: int = 40) -> AgentState:
    """Create a fresh initial AgentState for a task."""
    return AgentState(
        task=task,
        messages=[],
        todo=[],
        step_count=0,
        max_steps=max_steps,
        files_modified_since_last_verification=False,
        last_verification_passed=False,
        pending_tool_calls=[],
        hitl_decision={"approved": True, "reason": None},
        compaction_count=0,
        total_usage={"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0},
        finished=False,
        final_summary="",
    )


def _merge_usage(existing: Mapping[str, int], delta: UsageStats) -> dict[str, int]:
    return {
        "prompt_tokens": existing.get("prompt_tokens", 0) + delta.prompt_tokens,
        "completion_tokens": existing.get("completion_tokens", 0) + delta.completion_tokens,
        "cached_tokens": existing.get("cached_tokens", 0) + delta.cached_tokens,
    }


def _normalize_hitl_decision(raw: Any) -> dict[str, Any]:
    if isinstance(raw, bool):
        return {"approved": raw, "reason": None if raw else "Rejected by user."}
    if isinstance(raw, str):
        approved = raw.strip().lower() in ("y", "yes", "approve", "approved", "ok", "true")
        return {
            "approved": approved,
            "reason": None if approved else (raw.strip() or "Rejected by user."),
        }
    if isinstance(raw, Mapping):
        approved = bool(raw.get("approved", False))
        reason = raw.get("reason")
        return {
            "approved": approved,
            "reason": str(reason) if reason is not None else None,
        }
    return {"approved": False, "reason": "Invalid HITL confirmation payload."}


EventCallback = Callable[[str, dict[str, Any]], Awaitable[None] | None]


async def _emit_event(
    on_event: EventCallback | None,
    event_type: str,
    data: dict[str, Any],
) -> None:
    if on_event is None:
        return
    maybe_coro = on_event(event_type, data)
    if inspect.isawaitable(maybe_coro):
        await maybe_coro


def build_agent_graph(
    llm_client: LLMClient,
    settings: Settings,
    toolkit: CoreToolkit,
    *,
    config: AgentConfig | None = None,
    checkpointer: MemorySaver | None = None,
    mcp_manager: MCPManager | None = None,
    tracer: AgentTracer | None = None,
    on_event: EventCallback | None = None,
) -> Any:
    """Build and compile the LangGraph StateGraph for the SWE-agent."""
    cfg = config or AgentConfig()
    active_tracer = tracer or AgentTracer(None)
    effective_hitl = settings.hitl_enabled if cfg.hitl_enabled is None else cfg.hitl_enabled
    configured_max_steps = cfg.max_steps if cfg.max_steps is not None else settings.max_steps

    effective_toolkit = toolkit
    if not cfg.enable_context_engineering:
        effective_toolkit = CoreToolkit(
            toolkit.repo_root,
            sandbox=toolkit.sandbox,
            offload_char_limit=10_000_000,
            max_read_lines=toolkit.max_read_lines,
        )

    subagent_runner = SubagentRunner(
        llm_client,
        settings,
        effective_toolkit,
        strict_tools=cfg.strict_tools,
        tracer=active_tracer,
        on_event=on_event,
    )

    # Static tools list constructed once and reused verbatim on every LLM call (Prompt Caching).
    static_tools: list[ToolDefinition] = []
    for tool_def in effective_toolkit.get_tool_definitions(strict=cfg.strict_tools):
        if tool_def.name == "ast_repo_map" and not cfg.enable_context_engineering:
            continue
        static_tools.append(tool_def)

    static_tools.extend(
        [
            ToolDefinition(
                name="manage_todo",
                description="Create or update the 3-5 item execution plan.",
                args_model=ManageTodoArgs,
                strict=cfg.strict_tools,
            ),
            ToolDefinition(
                name="finish_task",
                description="Complete the task with a final summary after verification passes.",
                args_model=FinishTaskArgs,
                strict=cfg.strict_tools,
            ),
        ]
    )
    if cfg.enable_subagents:
        static_tools.append(
            ToolDefinition(
                name="spawn_subagent",
                description=(
                    "Delegate an isolated sub-task to a fast sub-agent ('explorer' is strictly "
                    "read-only; 'verifier' runs pytest/ruff inside the sandbox)."
                ),
                args_model=SpawnSubagentArgs,
                strict=cfg.strict_tools,
            )
        )

    mcp_enabled = cfg.enable_context_engineering and cfg.enable_mcp and mcp_manager is not None
    if mcp_enabled:
        static_tools.extend(
            [
                ToolDefinition(
                    name="activate_mcp_server",
                    description=(
                        "Lazily connect to a configured MCP server (e.g. 'git', 'docs') and "
                        "return its tool descriptions and JSON schemas as a tool result."
                    ),
                    args_model=ActivateMCPServerArgs,
                    strict=cfg.strict_tools,
                ),
                ToolDefinition(
                    name="call_mcp_tool",
                    description=(
                        "Invoke a tool on an already activated MCP server using its discovered "
                        "JSON schema."
                    ),
                    args_model=CallMCPToolArgs,
                    strict=False,
                ),
            ]
        )

    async def init_context(state: AgentState) -> dict[str, Any]:
        if state["messages"]:
            return {}
        procedural = load_procedural_memory(effective_toolkit.repo_root)
        initial_messages = [
            {"role": "system", "content": STATIC_SYSTEM_PROMPT},
            {"role": "user", "content": f"{procedural}\n\n## Task\n{state['task']}"},
        ]
        return {
            "messages": initial_messages,
            "max_steps": state["max_steps"] or configured_max_steps,
        }

    async def compact_context(state: AgentState) -> dict[str, Any]:
        if not cfg.enable_context_engineering:
            return {}
        if not should_compact(state["messages"], settings.compaction_token_threshold):
            return {}

        with active_tracer.span(
            "graph:compact_context",
            metadata={"step_count": state["step_count"]},
        ) as span:
            compacted, delta_usage = await compact_messages(
                state["messages"],
                llm_client=llm_client,
                settings=settings,
                todo_items=state["todo"],
            )
            span.update(output={"compacted_messages": len(compacted)})
        new_compaction_count = state["compaction_count"] + 1
        await _emit_event(
            on_event,
            "compaction",
            {
                "compaction_count": new_compaction_count,
                "before_messages": len(state["messages"]),
                "after_messages": len(compacted),
                "step": state["step_count"],
            },
        )
        return {
            "messages": compacted,
            "compaction_count": new_compaction_count,
            "total_usage": _merge_usage(state["total_usage"], delta_usage),
        }

    async def agent_step(state: AgentState) -> dict[str, Any]:
        max_steps = state["max_steps"] or configured_max_steps
        if state["step_count"] >= max_steps:
            return {
                "pending_tool_calls": [],
                "finished": True,
                "final_summary": state["final_summary"] or f"Stopped at max_steps={max_steps}.",
            }

        step_num = state["step_count"] + 1
        await _emit_event(on_event, "step", {"step": step_num, "status": "started"})

        async def _on_token(kind: str, text: str) -> None:
            if kind == "thinking":
                await _emit_event(on_event, "thinking_delta", {"text": text, "step": step_num})
            else:
                await _emit_event(on_event, "token", {"text": text, "step": step_num})

        with active_tracer.span(
            f"graph:agent_step:{step_num}",
            metadata={"model": settings.orchestrator_model},
        ) as span:
            if on_event is not None:
                response = await llm_client.complete(
                    state["messages"],
                    model=settings.orchestrator_model,
                    tools=static_tools,
                    strict_tools=cfg.strict_tools,
                    on_token=_on_token,
                )
            else:
                response = await llm_client.complete(
                    state["messages"],
                    model=settings.orchestrator_model,
                    tools=static_tools,
                    strict_tools=cfg.strict_tools,
                )
            span.update(
                output={
                    "tool_calls": [tc.name for tc in response.tool_calls],
                    "validation_errors": len(response.validation_errors),
                    "usage": response.usage.model_dump(),
                }
            )
        new_usage = _merge_usage(state["total_usage"], response.usage)
        next_step = state["step_count"] + 1
        await _emit_event(
            on_event,
            "step",
            {
                "step": next_step,
                "status": "completed",
                "tool_calls": [tc.name for tc in response.tool_calls],
                "usage": new_usage,
            },
        )
        new_messages = copy.deepcopy(state["messages"])

        if response.validation_errors:
            raw_calls = []
            for tc in response.tool_calls:
                item: dict[str, Any] = {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.raw_arguments},
                }
                if tc.extra_content is not None:
                    item["extra_content"] = tc.extra_content
                raw_calls.append(item)
            for err in response.validation_errors:
                err_item: dict[str, Any] = {
                    "id": err.tool_call_id,
                    "type": "function",
                    "function": {"name": err.tool_name, "arguments": err.raw_arguments},
                }
                if err.extra_content is not None:
                    err_item["extra_content"] = err.extra_content
                raw_calls.append(err_item)
            new_messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": raw_calls,
                }
            )
            for tc in response.tool_calls:
                new_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(
                            {
                                "status": "deferred",
                                "message": "Deferred due to sibling tool validation error.",
                            }
                        ),
                    }
                )
            for err in response.validation_errors:
                new_messages.append(err.to_tool_message())

            hit_limit = next_step >= max_steps
            return {
                "messages": new_messages,
                "step_count": next_step,
                "total_usage": new_usage,
                "pending_tool_calls": [],
                "finished": hit_limit,
                "final_summary": (
                    f"Stopped at max_steps={max_steps} after tool validation errors."
                    if hit_limit
                    else ""
                ),
            }

        if not response.tool_calls:
            text_reply = (response.content or "").strip()
            new_messages.append({"role": "assistant", "content": text_reply})

            needs_verification = (
                cfg.enable_evaluator_loop
                and state["files_modified_since_last_verification"]
                and not state["last_verification_passed"]
                and next_step < max_steps
            )
            if needs_verification:
                new_messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Verification required: files were modified since the last passing "
                            "verification. Run `pytest` or `ruff` before calling `finish_task`."
                        ),
                    }
                )
                return {
                    "messages": new_messages,
                    "step_count": next_step,
                    "total_usage": new_usage,
                    "pending_tool_calls": [],
                    "finished": False,
                }

            return {
                "messages": new_messages,
                "step_count": next_step,
                "total_usage": new_usage,
                "pending_tool_calls": [],
                "finished": True,
                "final_summary": text_reply or "Task completed.",
            }

        pending = [
            {
                "id": tc.id,
                "name": tc.name,
                "arguments": tc.arguments,
                "raw_arguments": tc.raw_arguments,
                "extra_content": tc.extra_content,
            }
            for tc in response.tool_calls
        ]
        assistant_tool_calls: list[dict[str, Any]] = []
        for tc in response.tool_calls:
            item: dict[str, Any] = {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.raw_arguments},
            }
            if tc.extra_content is not None:
                item["extra_content"] = tc.extra_content
            assistant_tool_calls.append(item)

        new_messages.append(
            {
                "role": "assistant",
                "content": response.content,
                "tool_calls": assistant_tool_calls,
            }
        )
        return {
            "messages": new_messages,
            "step_count": next_step,
            "total_usage": new_usage,
            "pending_tool_calls": pending,
        }

    def route_after_agent(state: AgentState) -> str:
        if state["finished"]:
            return END
        if state["pending_tool_calls"]:
            return "hitl_gate"
        max_steps = state["max_steps"] or configured_max_steps
        if state["step_count"] >= max_steps:
            return END
        return "compact_context"

    async def hitl_gate(state: AgentState) -> dict[str, Any]:
        gated_actions = [
            {
                "tool_call_id": tc["id"],
                "tool": tc["name"],
                "arguments": tc["arguments"],
            }
            for tc in state["pending_tool_calls"]
            if requires_confirmation(tc["name"], hitl_enabled=effective_hitl)
        ]
        if not gated_actions:
            return {"hitl_decision": {"approved": True, "reason": None}}

        raw_decision = interrupt(
            {
                "message": "Approval required before executing mutating/destructive action(s).",
                "actions": gated_actions,
            }
        )
        return {"hitl_decision": _normalize_hitl_decision(raw_decision)}

    async def _run_parallel_call(
        tc: dict[str, Any],
        *,
        step_num: int,
    ) -> tuple[str, SubagentResult | None]:
        name = tc["name"]
        call_id = tc["id"]
        args = tc["arguments"]
        if name == "spawn_subagent":
            if not cfg.enable_subagents:
                return "Error: sub-agents are disabled by AgentConfig.", None
            result = await subagent_runner.run(
                SpawnSubagentArgs.model_validate(args),
                call_id=call_id,
                step=step_num,
            )
            return result.summary, result

        await _emit_event(
            on_event,
            "tool_start",
            {"call_id": call_id, "name": name, "arguments": args, "step": step_num},
        )
        t0 = time.perf_counter()
        if name == "ast_repo_map":
            out = await asyncio.to_thread(
                effective_toolkit.ast_repo_map,
                AstRepoMapArgs.model_validate(args),
            )
        elif name == "smart_read_file":
            out = await asyncio.to_thread(
                effective_toolkit.smart_read_file,
                SmartReadFileArgs.model_validate(args),
            )
        elif name == "call_mcp_tool":
            if not mcp_enabled or mcp_manager is None:
                out = "Error: MCP integration is disabled or not configured."
            else:
                parsed_mcp = CallMCPToolArgs.model_validate(args)
                out = await mcp_manager.call_tool(
                    parsed_mcp.server_name,
                    parsed_mcp.tool_name,
                    parsed_mcp.arguments,
                )
        else:
            raise ValueError(f"Unsupported parallel tool: {name}")

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        await _emit_event(
            on_event,
            "tool_end",
            {
                "call_id": call_id,
                "name": name,
                "arguments": args,
                "output": out,
                "duration_ms": duration_ms,
                "rejected": False,
                "step": step_num,
            },
        )
        return out, None

    async def execute_tools(state: AgentState) -> dict[str, Any]:
        tool_names = [tc["name"] for tc in state["pending_tool_calls"]]
        with active_tracer.span(
            f"graph:execute_tools:{state['step_count']}",
            input_data={"tools": tool_names},
        ) as span:
            result = await _execute_tools_inner(state)
            span.update(
                output={
                    "finished": result["finished"],
                    "files_modified": result["files_modified_since_last_verification"],
                    "last_verified": result["last_verification_passed"],
                }
            )
            return result

    async def _execute_tools_inner(state: AgentState) -> dict[str, Any]:
        pending = state["pending_tool_calls"]
        approved = bool(state["hitl_decision"].get("approved", True))
        reject_reason = state["hitl_decision"].get("reason") or "Rejected by user."

        new_messages = copy.deepcopy(state["messages"])
        new_todo = copy.deepcopy(state["todo"])
        files_modified = state["files_modified_since_last_verification"]
        last_verified = state["last_verification_passed"]
        finished = state["finished"]
        final_summary = state["final_summary"]
        new_usage = dict(state["total_usage"])
        max_steps = state["max_steps"] or configured_max_steps

        has_mcp_activation = any(tc["name"] == "activate_mcp_server" for tc in pending)
        sequential_only = {"manage_todo", "finish_task", "activate_mcp_server"}
        if has_mcp_activation:
            sequential_only.add("call_mcp_tool")

        parallel_indices = [
            idx
            for idx, tc in enumerate(pending)
            if tc["name"] == "spawn_subagent"
            or (is_read_only_tool(tc["name"]) and tc["name"] not in sequential_only)
        ]

        parallel_outputs: dict[int, tuple[str, SubagentResult | None]] = {}
        if parallel_indices:
            gathered = await asyncio.gather(
                *(
                    _run_parallel_call(pending[idx], step_num=state["step_count"])
                    for idx in parallel_indices
                )
            )
            for idx, res in zip(parallel_indices, gathered, strict=True):
                parallel_outputs[idx] = res

        ordered_tool_messages: list[dict[str, Any]] = []
        for idx, tc in enumerate(pending):
            name = tc["name"]
            call_id = tc["id"]
            args = tc["arguments"]

            if idx in parallel_outputs:
                output, sub_res = parallel_outputs[idx]
                if sub_res is not None:
                    new_usage = _merge_usage(new_usage, sub_res.usage)
                    if sub_res.role == "verifier" and sub_res.verification_passed is not None:
                        if sub_res.verification_passed:
                            files_modified = False
                            last_verified = True
                        else:
                            last_verified = False
                ordered_tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": output,
                    }
                )
                continue

            if requires_confirmation(name, hitl_enabled=effective_hitl) and not approved:
                rejected_content = f"Action '{name}' rejected by user: {reject_reason}"
                await _emit_event(
                    on_event,
                    "tool_start",
                    {
                        "call_id": call_id,
                        "name": name,
                        "arguments": args,
                        "step": state["step_count"],
                    },
                )
                await _emit_event(
                    on_event,
                    "tool_end",
                    {
                        "call_id": call_id,
                        "name": name,
                        "arguments": args,
                        "output": rejected_content,
                        "duration_ms": 0.0,
                        "rejected": True,
                        "step": state["step_count"],
                    },
                )
                ordered_tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": rejected_content,
                    }
                )
                continue

            if name == "manage_todo":
                parsed_todo = ManageTodoArgs.model_validate(args)
                new_todo = [item.model_dump() for item in parsed_todo.items]
                content = "TODO plan updated."
                await _emit_event(
                    on_event,
                    "todo",
                    {"items": new_todo, "step": state["step_count"]},
                )
            elif name == "finish_task":
                parsed_finish = FinishTaskArgs.model_validate(args)
                gate_blocks = (
                    cfg.enable_evaluator_loop
                    and files_modified
                    and not last_verified
                    and state["step_count"] < max_steps
                )
                if gate_blocks:
                    await _emit_event(
                        on_event,
                        "tool_start",
                        {
                            "call_id": call_id,
                            "name": name,
                            "arguments": args,
                            "step": state["step_count"],
                        },
                    )
                    content = (
                        "Blocked finish_task: files were modified since the last passing "
                        "verification. You MUST run `pytest` or `ruff` via `run_bash` (or "
                        "`spawn_subagent(role='verifier', ...)`) and observe exit code 0 "
                        "before finishing."
                    )
                    await _emit_event(
                        on_event,
                        "tool_end",
                        {
                            "call_id": call_id,
                            "name": name,
                            "arguments": args,
                            "output": content,
                            "duration_ms": 0.0,
                            "rejected": False,
                            "step": state["step_count"],
                        },
                    )
                else:
                    finished = True
                    final_summary = parsed_finish.summary
                    content = f"Task marked complete: {parsed_finish.summary}"
            else:
                await _emit_event(
                    on_event,
                    "tool_start",
                    {
                        "call_id": call_id,
                        "name": name,
                        "arguments": args,
                        "step": state["step_count"],
                    },
                )
                t0 = time.perf_counter()
                if name == "activate_mcp_server":
                    if not mcp_enabled or mcp_manager is None:
                        content = "Error: MCP integration is disabled or not configured."
                    else:
                        parsed_act = ActivateMCPServerArgs.model_validate(args)
                        content = await mcp_manager.activate_server(parsed_act.server_name)
                elif name == "call_mcp_tool":
                    if not mcp_enabled or mcp_manager is None:
                        content = "Error: MCP integration is disabled or not configured."
                    else:
                        parsed_call = CallMCPToolArgs.model_validate(args)
                        content = await mcp_manager.call_tool(
                            parsed_call.server_name,
                            parsed_call.tool_name,
                            parsed_call.arguments,
                        )
                elif name == "apply_search_replace":
                    parsed_patch = ApplySearchReplaceArgs.model_validate(args)
                    content = await asyncio.to_thread(
                        effective_toolkit.apply_search_replace, parsed_patch
                    )
                    if content.startswith("Successfully patched"):
                        files_modified = True
                        last_verified = False
                elif name == "run_bash":
                    parsed_bash = RunBashArgs.model_validate(args)
                    content = await asyncio.to_thread(
                        effective_toolkit.run_bash,
                        parsed_bash,
                        step_num=state["step_count"],
                    )
                    if is_verification_command(parsed_bash.command) and content.startswith(
                        "[exit_code:"
                    ):
                        if content.startswith("[exit_code: 0]"):
                            files_modified = False
                            last_verified = True
                        else:
                            last_verified = False
                else:
                    content = f"Error: unknown tool '{name}'."

                duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                await _emit_event(
                    on_event,
                    "tool_end",
                    {
                        "call_id": call_id,
                        "name": name,
                        "arguments": args,
                        "output": content,
                        "duration_ms": duration_ms,
                        "rejected": False,
                        "step": state["step_count"],
                    },
                )

            ordered_tool_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": content,
                }
            )

        # Attach working-memory TODO block to the tail of the latest tool message only,
        # preserving the static prefix and append-only message history invariant.
        if ordered_tool_messages and new_todo:
            todo_block = format_todo_block(new_todo)
            ordered_tool_messages[-1]["content"] = (
                f"{ordered_tool_messages[-1]['content']}\n\n{todo_block}"
            )

        new_messages.extend(ordered_tool_messages)

        if state["step_count"] >= max_steps and not finished:
            finished = True
            if not final_summary:
                final_summary = f"Stopped at max_steps={max_steps}."

        return {
            "messages": new_messages,
            "todo": new_todo,
            "files_modified_since_last_verification": files_modified,
            "last_verification_passed": last_verified,
            "pending_tool_calls": [],
            "hitl_decision": {"approved": True, "reason": None},
            "total_usage": new_usage,
            "finished": finished,
            "final_summary": final_summary,
        }

    def route_after_tools(state: AgentState) -> str:
        if state["finished"] or state["step_count"] >= (state["max_steps"] or configured_max_steps):
            return END
        return "compact_context"

    graph = StateGraph(AgentState)
    graph.add_node("init_context", init_context)
    graph.add_node("compact_context", compact_context)
    graph.add_node("agent_step", agent_step)
    graph.add_node("hitl_gate", hitl_gate)
    graph.add_node("execute_tools", execute_tools)

    graph.add_edge(START, "init_context")
    graph.add_edge("init_context", "compact_context")
    graph.add_edge("compact_context", "agent_step")
    graph.add_conditional_edges(
        "agent_step",
        route_after_agent,
        {"hitl_gate": "hitl_gate", "compact_context": "compact_context", END: END},
    )
    graph.add_edge("hitl_gate", "execute_tools")
    graph.add_conditional_edges(
        "execute_tools",
        route_after_tools,
        {"compact_context": "compact_context", END: END},
    )

    return graph.compile(checkpointer=checkpointer or MemorySaver())
