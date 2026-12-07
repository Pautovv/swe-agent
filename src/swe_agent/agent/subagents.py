"""Isolated parallel sub-agents (explorer and verifier) running on fast_model."""

from __future__ import annotations

import asyncio
import inspect
import os
import re
import subprocess
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from swe_agent.agent.compaction import truncate_to_token_budget
from swe_agent.config import Settings
from swe_agent.llm.client import LLMClient, ToolDefinition, UsageStats, ValidatedToolCall
from swe_agent.tools.core import (
    AstRepoMapArgs,
    CoreToolkit,
    RunBashArgs,
    SmartReadFileArgs,
    _to_relative_workspace_path,
)
from swe_agent.tools.guardrails import validate_workspace_path

_VERIFICATION_CMD_RE = re.compile(
    r"(?:^|[;&|]\s*|\|\|\s*|&&\s*)"
    r"(?:[A-Za-z_][A-Za-z0-9_]*=[^\s;&|]+\s+)*"
    r"(?:uv\s+run\s+|python3?\s+-m\s+)?"
    r"(?:pytest|ruff|unittest|mypy|flake8)\b",
    re.IGNORECASE,
)

_SKIP_SEARCH_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
        "dist",
        "build",
    }
)

_EXPLORER_TOOL_NAMES = frozenset(
    {"ast_repo_map", "smart_read_file", "grep_search", "git_read_only"}
)
_VERIFIER_TOOL_NAMES = frozenset({"run_bash", "smart_read_file"})

_EXPLORER_SYSTEM_PROMPT = (
    "You are an isolated read-only Explorer sub-agent. Use ast_repo_map, smart_read_file, "
    "grep_search, and git_read_only to inspect the codebase and answer the task. "
    "Return a concise factual summary (under 300 tokens) citing exact file paths, line numbers, "
    "and relevant symbols."
)

_VERIFIER_SYSTEM_PROMPT = (
    "You are an isolated Verifier sub-agent. Run tests and linters via run_bash inside the "
    "Docker sandbox (and inspect logs with smart_read_file if needed). "
    "Return a crisp diagnosis (under 200 tokens): pass/fail status, failing test/lint names, "
    "and root cause."
)


def is_verification_command(command: str) -> bool:
    """Return True if the bash command invokes a test or lint verification tool."""
    return bool(_VERIFICATION_CMD_RE.search(command))


class SpawnSubagentArgs(BaseModel):
    """Arguments for spawn_subagent."""

    role: Literal["explorer", "verifier"] = Field(
        description="Sub-agent role: 'explorer' (read-only) or 'verifier' (tests/linters)."
    )
    task_description: str = Field(
        min_length=1,
        description="Focused sub-task for the sub-agent to execute in isolation.",
    )


class GrepSearchArgs(BaseModel):
    """Arguments for read-only regex/text search inside the workspace."""

    pattern: str = Field(min_length=1, description="Regex or substring pattern to search for.")
    path: str = Field(default=".", description="Relative directory or file inside /workspace.")
    max_results: int = Field(default=50, ge=1, le=200)


class GitReadOnlyArgs(BaseModel):
    """Arguments for read-only git inspection."""

    subcommand: Literal["status", "diff", "log", "show"]
    args: list[str] = Field(default_factory=list, description="Additional safe git arguments.")


class SubagentResult(BaseModel):
    """Structured compact summary returned by a sub-agent to the parent agent."""

    role: Literal["explorer", "verifier"]
    summary: str
    usage: UsageStats = Field(default_factory=UsageStats)
    steps_used: int = 0
    verification_passed: bool | None = None
    available_tools: list[str] = Field(default_factory=list)


def _run_grep_search(repo_root: Path, args: GrepSearchArgs) -> str:
    decision = validate_workspace_path(args.path, allow_tmp_logs=False)
    if not decision.allowed:
        return decision.reason or f"Blocked path: {args.path}"

    resolved_root = repo_root.resolve()
    rel_target = _to_relative_workspace_path(args.path)
    target = (resolved_root / rel_target).resolve()
    if target != resolved_root and resolved_root not in target.parents:
        return f"Error: path '{args.path}' escapes repository root."
    if not target.exists():
        return f"Error: path '{args.path}' does not exist."

    try:
        regex = re.compile(args.pattern)
    except re.error:
        regex = re.compile(re.escape(args.pattern))

    if target.is_file():
        files = [target]
    else:
        files = []
        for root, dirs, filenames in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_SEARCH_DIRS)
            for fname in sorted(filenames):
                if fname.startswith(".env") and fname not in (
                    ".env.example",
                    ".env.sample",
                    ".env.template",
                ):
                    continue
                files.append(Path(root) / fname)

    matches: list[str] = []
    for file_path in files:
        if len(matches) >= args.max_results:
            break
        try:
            raw = file_path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue
        text = raw.decode("utf-8", errors="replace")
        rel_posix = file_path.relative_to(resolved_root).as_posix()
        for line_no, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                matches.append(f"{rel_posix}:{line_no}: {line.strip()[:200]}")
                if len(matches) >= args.max_results:
                    break

    if not matches:
        return f"No matches for '{args.pattern}' under '{args.path}'."
    return "\n".join(matches)


def _run_git_read_only(repo_root: Path, args: GitReadOnlyArgs) -> str:
    forbidden_tokens = ("--output", "--ext-diff", "-c", "--exec", "..")
    for token in args.args:
        if any(bad in token for bad in forbidden_tokens):
            return f"Blocked unsafe git argument '{token}' in read-only git tool."

    cmd = ["git", args.subcommand, *args.args]
    try:
        proc = subprocess.run(
            cmd,
            cwd=repo_root.resolve(),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"Error running git {args.subcommand}: {exc}"

    output = "\n".join(part.rstrip("\n") for part in (proc.stdout, proc.stderr) if part).strip()
    if not output:
        return f"[git {args.subcommand} exited with code {proc.returncode} (no output)]"
    if len(output) > 4000:
        return output[:4000] + "\n... [truncated git output]"
    return output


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


class SubagentRunner:
    """Executes explorer and verifier sub-agents in isolated local contexts."""

    def __init__(
        self,
        llm_client: LLMClient,
        settings: Settings,
        toolkit: CoreToolkit,
        *,
        max_steps: int = 6,
        strict_tools: bool = False,
        tracer: Any | None = None,
        on_event: EventCallback | None = None,
    ) -> None:
        self._llm_client = llm_client
        self._settings = settings
        self._toolkit = toolkit
        self._max_steps = max_steps
        self._strict_tools = strict_tools
        self._tracer = tracer
        self._on_event = on_event

    def get_explorer_tools(self) -> list[ToolDefinition]:
        """Return strictly read-only tools for the explorer sub-agent."""
        core_by_name = {
            t.name: t for t in self._toolkit.get_tool_definitions(strict=self._strict_tools)
        }
        return [
            core_by_name["ast_repo_map"],
            core_by_name["smart_read_file"],
            ToolDefinition(
                name="grep_search",
                description="Search repository text files for a pattern (read-only).",
                args_model=GrepSearchArgs,
                strict=self._strict_tools,
            ),
            ToolDefinition(
                name="git_read_only",
                description="Run read-only git inspection (status, diff, log, show).",
                args_model=GitReadOnlyArgs,
                strict=self._strict_tools,
            ),
        ]

    def get_verifier_tools(self) -> list[ToolDefinition]:
        """Return sandbox verification tools for the verifier sub-agent."""
        core_by_name = {
            t.name: t for t in self._toolkit.get_tool_definitions(strict=self._strict_tools)
        }
        return [
            core_by_name["run_bash"],
            core_by_name["smart_read_file"],
        ]

    def _execute_explorer_tool(self, call: ValidatedToolCall) -> str:
        if call.name not in _EXPLORER_TOOL_NAMES:
            return (
                f"Permission denied: tool '{call.name}' is not available to read-only explorer."
            )
        if call.name == "ast_repo_map":
            return self._toolkit.ast_repo_map(
                call.parsed_model
                if isinstance(call.parsed_model, AstRepoMapArgs)
                else AstRepoMapArgs.model_validate(call.arguments)
            )
        if call.name == "smart_read_file":
            return self._toolkit.smart_read_file(
                call.parsed_model
                if isinstance(call.parsed_model, SmartReadFileArgs)
                else SmartReadFileArgs.model_validate(call.arguments)
            )
        if call.name == "grep_search":
            return _run_grep_search(
                self._toolkit.repo_root,
                call.parsed_model
                if isinstance(call.parsed_model, GrepSearchArgs)
                else GrepSearchArgs.model_validate(call.arguments),
            )
        return _run_git_read_only(
            self._toolkit.repo_root,
            call.parsed_model
            if isinstance(call.parsed_model, GitReadOnlyArgs)
            else GitReadOnlyArgs.model_validate(call.arguments),
        )

    def _execute_verifier_tool(
        self, call: ValidatedToolCall
    ) -> tuple[str, bool | None]:
        if call.name not in _VERIFIER_TOOL_NAMES:
            return (
                f"Permission denied: tool '{call.name}' is not available to verifier.",
                None,
            )
        if call.name == "smart_read_file":
            out = self._toolkit.smart_read_file(
                call.parsed_model
                if isinstance(call.parsed_model, SmartReadFileArgs)
                else SmartReadFileArgs.model_validate(call.arguments)
            )
            return out, None

        run_args = (
            call.parsed_model
            if isinstance(call.parsed_model, RunBashArgs)
            else RunBashArgs.model_validate(call.arguments)
        )
        out = self._toolkit.run_bash(run_args)
        verified: bool | None = None
        if is_verification_command(run_args.command) and out.startswith("[exit_code:"):
            verified = out.startswith("[exit_code: 0]")
        return out, verified

    async def run(
        self,
        args: SpawnSubagentArgs,
        *,
        call_id: str | None = None,
        step: int | None = None,
    ) -> SubagentResult:
        """Run a sub-agent in an isolated local message history on fast_model."""
        effective_id = call_id or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        await _emit_event(
            self._on_event,
            "subagent_start",
            {
                "call_id": effective_id,
                "role": args.role,
                "task_description": args.task_description,
                "step": step,
            },
        )
        if self._tracer is not None:
            with self._tracer.span(
                f"subagent:{args.role}",
                input_data={"role": args.role, "task_description": args.task_description},
                metadata={"model": self._settings.fast_model},
            ) as span:
                result = await self._run_isolated(args)
                span.update(
                    output={
                        "summary": result.summary,
                        "steps_used": result.steps_used,
                        "verification_passed": result.verification_passed,
                    }
                )
        else:
            result = await self._run_isolated(args)

        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        await _emit_event(
            self._on_event,
            "subagent_end",
            {
                "call_id": effective_id,
                "role": args.role,
                "task_description": args.task_description,
                "summary": result.summary,
                "steps_used": result.steps_used,
                "verification_passed": result.verification_passed,
                "duration_ms": duration_ms,
                "step": step,
            },
        )
        return result

    async def _run_isolated(self, args: SpawnSubagentArgs) -> SubagentResult:
        is_explorer = args.role == "explorer"
        tools = self.get_explorer_tools() if is_explorer else self.get_verifier_tools()
        system_prompt = _EXPLORER_SYSTEM_PROMPT if is_explorer else _VERIFIER_SYSTEM_PROMPT
        token_budget = 300 if is_explorer else 200

        local_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": args.task_description},
        ]
        total_usage = UsageStats()
        verification_passed: bool | None = None
        last_tool_output = ""
        steps_used = 0

        for step in range(1, self._max_steps + 1):
            steps_used = step
            response = await self._llm_client.complete(
                local_messages,
                model=self._settings.fast_model,
                tools=tools,
                strict_tools=self._strict_tools,
            )
            total_usage = total_usage + response.usage

            if response.validation_errors and not response.tool_calls:
                err_text = "; ".join(e.message for e in response.validation_errors)
                return SubagentResult(
                    role=args.role,
                    summary=truncate_to_token_budget(
                        f"Sub-agent tool validation failed: {err_text}", token_budget
                    ),
                    usage=total_usage,
                    steps_used=steps_used,
                    verification_passed=verification_passed,
                    available_tools=[t.name for t in tools],
                )

            if not response.tool_calls:
                raw_summary = (response.content or "").strip() or last_tool_output or "No output."
                return SubagentResult(
                    role=args.role,
                    summary=truncate_to_token_budget(raw_summary, token_budget),
                    usage=total_usage,
                    steps_used=steps_used,
                    verification_passed=verification_passed,
                    available_tools=[t.name for t in tools],
                )

            serialized_calls = []
            for tc in response.tool_calls:
                item: dict[str, Any] = {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.raw_arguments},
                }
                if tc.extra_content is not None:
                    item["extra_content"] = tc.extra_content
                serialized_calls.append(item)

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": response.content,
                "tool_calls": serialized_calls,
            }
            local_messages.append(assistant_msg)

            if is_explorer:
                outputs = await asyncio.gather(
                    *(
                        asyncio.to_thread(self._execute_explorer_tool, tc)
                        for tc in response.tool_calls
                    )
                )
                for tc, out in zip(response.tool_calls, outputs, strict=True):
                    last_tool_output = out
                    local_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": out,
                        }
                    )
            else:
                for tc in response.tool_calls:
                    out, verified = await asyncio.to_thread(self._execute_verifier_tool, tc)
                    if verified is not None:
                        verification_passed = verified
                    last_tool_output = out
                    local_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": out,
                        }
                    )

        fallback = (
            f"Reached max sub-agent steps ({self._max_steps}). Last output:\n"
            f"{last_tool_output}"
        )
        return SubagentResult(
            role=args.role,
            summary=truncate_to_token_budget(fallback, token_budget),
            usage=total_usage,
            steps_used=steps_used,
            verification_passed=verification_passed,
            available_tools=[t.name for t in tools],
        )
