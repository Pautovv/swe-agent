"""Lazy MCP client manager over stdio with task-isolated AsyncExitStack lifecycles."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field


class MCPServerConfig(BaseModel):
    """Launch configuration for a stdio MCP server."""

    name: str
    command: str
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None


class MCPToolSpec(BaseModel):
    """Cached metadata and JSON schema for a tool exposed by an MCP server."""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)


@dataclass
class _ManagedSession:
    session: ClientSession
    stop_event: asyncio.Event
    owner_task: asyncio.Task[None]


def _extract_tool_schema(tool: Any) -> dict[str, Any]:
    for attr in ("inputSchema", "input_schema"):
        schema = getattr(tool, attr, None)
        if isinstance(schema, dict):
            return schema
    return {}


def _extract_call_result_text(result: Any) -> str:
    content = getattr(result, "content", None)
    is_error = bool(getattr(result, "isError", False)) or bool(
        getattr(result, "is_error", False)
    )
    parts: list[str] = []

    if isinstance(content, list):
        for item in content:
            text = getattr(item, "text", None)
            if isinstance(text, str):
                parts.append(text)
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            else:
                parts.append(str(item))
    elif content is not None:
        parts.append(str(content))

    rendered = "\n".join(parts).strip() or "(empty MCP tool output)"
    if is_error:
        return f"MCP tool error: {rendered}"
    return rendered


class MCPManager:
    """Manages on-demand MCP stdio server sessions for Cache-Safe Progressive Disclosure."""

    def __init__(self, server_configs: Mapping[str, MCPServerConfig] | None = None) -> None:
        self._configs: dict[str, MCPServerConfig] = dict(server_configs or {})
        self._managed: dict[str, _ManagedSession] = {}
        self._tools_cache: dict[str, dict[str, MCPToolSpec]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    @classmethod
    def for_repository(
        cls,
        repo_root: str | Path,
        *,
        docs_root: str | Path | None = None,
    ) -> MCPManager:
        """Create a manager configured with local stdio 'git' and 'docs' MCP servers."""
        resolved_repo = Path(repo_root).resolve()
        resolved_docs = Path(docs_root).resolve() if docs_root is not None else resolved_repo
        configs = {
            "git": MCPServerConfig(
                name="git",
                command=sys.executable,
                args=[
                    "-m",
                    "swe_agent.mcp_integration.servers.git_server",
                    "--repo-root",
                    str(resolved_repo),
                ],
                cwd=str(resolved_repo),
            ),
            "docs": MCPServerConfig(
                name="docs",
                command=sys.executable,
                args=[
                    "-m",
                    "swe_agent.mcp_integration.servers.docs_server",
                    "--docs-root",
                    str(resolved_docs),
                ],
                cwd=str(resolved_docs),
            ),
        }
        return cls(configs)

    @property
    def available_servers(self) -> list[str]:
        return sorted(self._configs.keys())

    @property
    def active_servers(self) -> list[str]:
        return sorted(self._managed.keys())

    def get_cached_tools(self, server_name: str) -> dict[str, MCPToolSpec]:
        return dict(self._tools_cache.get(server_name, {}))

    async def _spawn_managed_session(
        self, cfg: MCPServerConfig
    ) -> tuple[_ManagedSession, dict[str, MCPToolSpec]]:
        """Start stdio_client + ClientSession inside a dedicated owner task for anyio safety."""
        loop = asyncio.get_running_loop()
        ready_future: asyncio.Future[tuple[ClientSession, dict[str, MCPToolSpec]]] = (
            loop.create_future()
        )
        stop_event = asyncio.Event()

        async def _owner() -> None:
            params = StdioServerParameters(
                command=cfg.command,
                args=cfg.args,
                env=cfg.env,
                cwd=cfg.cwd,
            )
            try:
                async with AsyncExitStack() as stack:
                    read_stream, write_stream = await stack.enter_async_context(
                        stdio_client(params)
                    )
                    session = await stack.enter_async_context(
                        ClientSession(read_stream, write_stream)
                    )
                    await session.initialize()
                    tools_result = await session.list_tools()

                    specs: dict[str, MCPToolSpec] = {}
                    for tool in tools_result.tools:
                        specs[tool.name] = MCPToolSpec(
                            name=tool.name,
                            description=getattr(tool, "description", None) or "",
                            input_schema=_extract_tool_schema(tool),
                        )

                    if not ready_future.done():
                        ready_future.set_result((session, specs))

                    await stop_event.wait()
            except BaseException as exc:
                if not ready_future.done():
                    ready_future.set_exception(exc)

        owner_task = asyncio.create_task(_owner(), name=f"mcp-server-{cfg.name}")
        try:
            session, specs = await ready_future
        except BaseException:
            stop_event.set()
            await asyncio.gather(owner_task, return_exceptions=True)
            raise

        return _ManagedSession(session=session, stop_event=stop_event, owner_task=owner_task), specs

    async def activate_server(self, name: str) -> str:
        """Lazily connect to an MCP server, discover its tools, and return their JSON schemas."""
        cfg = self._configs.get(name)
        if cfg is None:
            return (
                f"Error: unknown MCP server '{name}'. "
                f"Available servers: {self.available_servers}."
            )

        lock = self._locks.setdefault(name, asyncio.Lock())
        async with lock:
            if name not in self._managed:
                managed, specs = await self._spawn_managed_session(cfg)
                self._managed[name] = managed
                self._tools_cache[name] = specs

        payload = {
            "server": name,
            "status": "active",
            "tools": [spec.model_dump() for spec in self._tools_cache[name].values()],
            "usage_hint": (
                f"Invoke any tool above with call_mcp_tool(server_name='{name}', "
                "tool_name=..., arguments={...})."
            ),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> str:
        """Validate arguments against cached schema and proxy execution to the MCP server."""
        if server_name not in self._configs:
            return (
                f"Error: unknown MCP server '{server_name}'. "
                f"Available servers: {self.available_servers}."
            )

        managed = self._managed.get(server_name)
        if managed is None:
            return (
                f"Error: MCP server '{server_name}' is not active. "
                f"Call activate_mcp_server(server_name='{server_name}') first."
            )

        tools = self._tools_cache.get(server_name, {})
        spec = tools.get(tool_name)
        if spec is None:
            return (
                f"Error: unknown tool '{tool_name}' on MCP server '{server_name}'. "
                f"Available tools: {sorted(tools.keys())}."
            )

        args = dict(arguments) if arguments is not None else {}
        if not isinstance(args, dict):
            return "Error: arguments must be a JSON object."

        required_fields = spec.input_schema.get("required", [])
        if isinstance(required_fields, list):
            missing = [field for field in required_fields if field not in args]
            if missing:
                return (
                    f"Error: missing required argument(s) {missing} for MCP tool "
                    f"'{server_name}.{tool_name}'. Expected schema: "
                    f"{json.dumps(spec.input_schema, ensure_ascii=False)}"
                )

        result = await managed.session.call_tool(tool_name, arguments=args)
        return _extract_call_result_text(result)

    async def close(self) -> None:
        """Close all active MCP client sessions cleanly in their owner tasks."""
        managed_items = list(self._managed.values())
        self._managed.clear()
        self._tools_cache.clear()
        for item in managed_items:
            item.stop_event.set()
        if managed_items:
            await asyncio.gather(
                *(item.owner_task for item in managed_items),
                return_exceptions=True,
            )

    async def __aenter__(self) -> MCPManager:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()
