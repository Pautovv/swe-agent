"""Thin FastAPI + SSE server exposing swe-agent graphs and persistent UI sessions."""

from __future__ import annotations

import asyncio
import copy
import datetime
import json
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from swe_agent.agent.graph import build_agent_graph, create_initial_state
from swe_agent.config import Settings, get_settings
from swe_agent.evals.swebench_runner import AblationPreset, get_ablation_config
from swe_agent.llm.client import LLMClient, UsageStats
from swe_agent.mcp_integration.client import MCPManager
from swe_agent.observability.tracing import AgentTracer, estimate_cost_usd
from swe_agent.sandbox.docker_env import DockerSandbox
from swe_agent.tools.core import CoreToolkit

DEFAULT_SESSIONS_FILENAME = ".swe_ui_sessions.json"
DEFAULT_SANDBOX_IMAGE = os.environ.get("SWE_AGENT_SANDBOX_IMAGE", "swe-agent-sandbox:latest")
SessionPreset = AblationPreset


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat().replace("+00:00", "Z")


class ChatMessageRecord(BaseModel):
    """Persisted chat message (user prompt or assistant response + activity)."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    role: Literal["user", "assistant"]
    content: str = ""
    created_at: str = Field(default_factory=_utc_now_iso)
    status: Literal["done", "streaming", "waiting_approval", "stopped", "error"] = "done"
    activity: list[dict[str, Any]] = Field(default_factory=list)
    telemetry: dict[str, Any] | None = None
    pending_interrupt: dict[str, Any] | None = None
    error: str | None = None


class SessionRecord(BaseModel):
    """Full persisted chat session."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    title: str = "New chat"
    repo_path: str
    preset: SessionPreset = "full"
    hitl_enabled: bool = True
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)
    messages: list[ChatMessageRecord] = Field(default_factory=list)


class SessionSummary(BaseModel):
    """Lightweight session metadata for sidebar listing."""

    id: str
    title: str
    repo_path: str
    preset: SessionPreset
    hitl_enabled: bool
    created_at: str
    updated_at: str
    message_count: int


class CreateSessionRequest(BaseModel):
    """Payload for creating a new chat session."""

    title: str | None = None
    repo_path: str | None = None
    preset: SessionPreset = "full"
    hitl_enabled: bool | None = None


class UpdateSessionRequest(BaseModel):
    """Payload for updating session parameters."""

    title: str | None = None
    repo_path: str | None = None
    preset: SessionPreset | None = None
    hitl_enabled: bool | None = None


class RunRequest(BaseModel):
    """Payload for starting a user task run in a session."""

    task: str = Field(min_length=1)
    repo_path: str | None = None
    preset: SessionPreset | None = None
    hitl_enabled: bool | None = None


class ResumeRequest(BaseModel):
    """Payload for resuming a paused HITL interrupt."""

    approved: bool
    reason: str | None = None


class SessionStore:
    """Thread-safe JSON file store for local UI sessions."""

    def __init__(self, file_path: Path) -> None:
        self._path = file_path
        self._lock = threading.RLock()
        self._sessions: dict[str, SessionRecord] = {}
        self._load()

    @property
    def file_path(self) -> Path:
        return self._path

    def _load(self) -> None:
        with self._lock:
            if not self._path.exists():
                self._sessions = {}
                return
            try:
                raw = self._path.read_text(encoding="utf-8")
                if not raw.strip():
                    self._sessions = {}
                    return
                parsed = json.loads(raw)
                items = parsed.get("sessions", []) if isinstance(parsed, dict) else []
                loaded: dict[str, SessionRecord] = {}
                for item in items:
                    rec = SessionRecord.model_validate(item)
                    loaded[rec.id] = rec
                self._sessions = loaded
            except Exception:
                self._sessions = {}

    def _save(self) -> None:
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            ordered = sorted(
                self._sessions.values(),
                key=lambda s: s.updated_at,
                reverse=True,
            )
            payload = {
                "version": 1,
                "sessions": [s.model_dump() for s in ordered],
            }
            tmp_path = self._path.with_suffix(f"{self._path.suffix}.tmp")
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_path, self._path)

    def list_summaries(self) -> list[SessionSummary]:
        with self._lock:
            ordered = sorted(
                self._sessions.values(),
                key=lambda s: s.updated_at,
                reverse=True,
            )
            return [
                SessionSummary(
                    id=s.id,
                    title=s.title,
                    repo_path=s.repo_path,
                    preset=s.preset,
                    hitl_enabled=s.hitl_enabled,
                    created_at=s.created_at,
                    updated_at=s.updated_at,
                    message_count=len(s.messages),
                )
                for s in ordered
            ]

    def get(self, session_id: str) -> SessionRecord | None:
        with self._lock:
            rec = self._sessions.get(session_id)
            return rec.model_copy(deep=True) if rec is not None else None

    def create(
        self,
        *,
        repo_path: str,
        preset: SessionPreset = "full",
        hitl_enabled: bool = True,
        title: str | None = None,
    ) -> SessionRecord:
        with self._lock:
            now = _utc_now_iso()
            rec = SessionRecord(
                title=(title or "New chat").strip() or "New chat",
                repo_path=repo_path,
                preset=preset,
                hitl_enabled=hitl_enabled,
                created_at=now,
                updated_at=now,
            )
            self._sessions[rec.id] = rec
            self._save()
            return rec.model_copy(deep=True)

    def update(self, session_id: str, **fields: Any) -> SessionRecord | None:
        with self._lock:
            rec = self._sessions.get(session_id)
            if rec is None:
                return None
            data = rec.model_dump()
            for key, value in fields.items():
                if value is not None and key in data:
                    data[key] = value
            data["updated_at"] = _utc_now_iso()
            updated = SessionRecord.model_validate(data)
            self._sessions[session_id] = updated
            self._save()
            return updated.model_copy(deep=True)

    def append_messages(
        self,
        session_id: str,
        *messages: ChatMessageRecord,
        new_title: str | None = None,
    ) -> SessionRecord | None:
        with self._lock:
            rec = self._sessions.get(session_id)
            if rec is None:
                return None
            rec.messages.extend(copy.deepcopy(m) for m in messages)
            if new_title:
                rec.title = new_title
            rec.updated_at = _utc_now_iso()
            self._save()
            return rec.model_copy(deep=True)

    def update_message(
        self,
        session_id: str,
        message_id: str,
        *,
        content: str | None = None,
        status: Literal["done", "streaming", "waiting_approval", "stopped", "error"] | None = None,
        activity: list[dict[str, Any]] | None = None,
        telemetry: dict[str, Any] | None = None,
        pending_interrupt: dict[str, Any] | None = None,
        clear_interrupt: bool = False,
        error: str | None = None,
    ) -> None:
        with self._lock:
            rec = self._sessions.get(session_id)
            if rec is None:
                return
            for msg in rec.messages:
                if msg.id == message_id:
                    if content is not None:
                        msg.content = content
                    if status is not None:
                        msg.status = status
                    if activity is not None:
                        msg.activity = copy.deepcopy(activity)
                    if telemetry is not None:
                        msg.telemetry = copy.deepcopy(telemetry)
                    if clear_interrupt:
                        msg.pending_interrupt = None
                    elif pending_interrupt is not None:
                        msg.pending_interrupt = copy.deepcopy(pending_interrupt)
                    if error is not None:
                        msg.error = error
                    break
            rec.updated_at = _utc_now_iso()
            self._save()

    def delete(self, session_id: str) -> bool:
        with self._lock:
            if session_id not in self._sessions:
                return False
            del self._sessions[session_id]
            self._save()
            return True


@dataclass
class ActiveRun:
    """In-memory execution context for a running or HITL-paused graph."""

    session_id: str
    assistant_msg_id: str
    settings: Settings
    sandbox: DockerSandbox
    toolkit: CoreToolkit
    mcp_manager: MCPManager | None
    tracer: AgentTracer
    llm_client: LLMClient
    checkpointer: MemorySaver
    graph: Any
    thread_cfg: dict[str, Any]
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None]
    started_at: float
    task: asyncio.Task[None] | None = None
    root_span_cm: Any = None
    root_span: Any = None
    waiting_approval: bool = False
    activity: list[dict[str, Any]] = field(default_factory=list)
    _cleaned: bool = False

    def record_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Update structured in-memory activity timeline from graph callbacks."""
        if event_type == "thinking_delta":
            step = data.get("step")
            delta = str(data.get("text", ""))
            if not delta:
                return
            if (
                self.activity
                and self.activity[-1].get("type") == "thinking"
                and self.activity[-1].get("step") == step
            ):
                self.activity[-1]["text"] = self.activity[-1].get("text", "") + delta
            else:
                self.activity.append(
                    {
                        "id": f"thinking-{step}-{len(self.activity)}",
                        "type": "thinking",
                        "step": step,
                        "text": delta,
                    }
                )
            return

        if event_type == "todo":
            items = copy.deepcopy(data.get("items", []))
            step = data.get("step")
            for item in reversed(self.activity):
                if item.get("type") == "todo":
                    item["items"] = items
                    item["step"] = step
                    return
            self.activity.append(
                {
                    "id": "todo-plan",
                    "type": "todo",
                    "items": items,
                    "step": step,
                }
            )
            return

        if event_type == "tool_start":
            call_id = str(data.get("call_id") or uuid.uuid4().hex[:8])
            self.activity.append(
                {
                    "id": call_id,
                    "type": "tool",
                    "call_id": call_id,
                    "name": data.get("name", ""),
                    "arguments": copy.deepcopy(data.get("arguments", {})),
                    "status": "running",
                    "step": data.get("step"),
                }
            )
            return

        if event_type == "tool_end":
            call_id = str(data.get("call_id") or "")
            status = "rejected" if data.get("rejected") else "done"
            for item in reversed(self.activity):
                if item.get("type") == "tool" and item.get("call_id") == call_id:
                    item["status"] = status
                    item["output"] = data.get("output", "")
                    item["duration_ms"] = data.get("duration_ms")
                    return
            self.activity.append(
                {
                    "id": call_id or uuid.uuid4().hex[:8],
                    "type": "tool",
                    "call_id": call_id,
                    "name": data.get("name", ""),
                    "arguments": copy.deepcopy(data.get("arguments", {})),
                    "status": status,
                    "output": data.get("output", ""),
                    "duration_ms": data.get("duration_ms"),
                    "step": data.get("step"),
                }
            )
            return

        if event_type == "subagent_start":
            call_id = str(data.get("call_id") or uuid.uuid4().hex[:8])
            self.activity.append(
                {
                    "id": call_id,
                    "type": "subagent",
                    "call_id": call_id,
                    "role": data.get("role", "explorer"),
                    "task_description": data.get("task_description", ""),
                    "status": "running",
                    "step": data.get("step"),
                }
            )
            return

        if event_type == "subagent_end":
            call_id = str(data.get("call_id") or "")
            for item in reversed(self.activity):
                if item.get("type") == "subagent" and item.get("call_id") == call_id:
                    item["status"] = "done"
                    item["summary"] = data.get("summary", "")
                    item["steps_used"] = data.get("steps_used")
                    item["verification_passed"] = data.get("verification_passed")
                    item["duration_ms"] = data.get("duration_ms")
                    return
            self.activity.append(
                {
                    "id": call_id or uuid.uuid4().hex[:8],
                    "type": "subagent",
                    "call_id": call_id,
                    "role": data.get("role", "explorer"),
                    "task_description": data.get("task_description", ""),
                    "status": "done",
                    "summary": data.get("summary", ""),
                    "steps_used": data.get("steps_used"),
                    "verification_passed": data.get("verification_passed"),
                    "duration_ms": data.get("duration_ms"),
                    "step": data.get("step"),
                }
            )
            return

        if event_type == "compaction":
            self.activity.append(
                {
                    "id": f"compaction-{data.get('compaction_count', len(self.activity))}",
                    "type": "compaction",
                    "compaction_count": data.get("compaction_count", 1),
                    "before_messages": data.get("before_messages"),
                    "after_messages": data.get("after_messages"),
                    "step": data.get("step"),
                }
            )


def _derive_session_title(task: str) -> str:
    single_line = " ".join(task.strip().split())
    if not single_line:
        return "New chat"
    if len(single_line) <= 58:
        return single_line
    return single_line[:55].rstrip() + "..."


def _build_task_with_history(session: SessionRecord, current_task: str) -> str:
    prior = [
        m
        for m in session.messages
        if m.content.strip() and m.status in ("done", "stopped")
    ]
    if not prior:
        return current_task
    snippets: list[str] = []
    for msg in prior[-6:]:
        label = "User" if msg.role == "user" else "Assistant"
        text = msg.content.strip()
        if len(text) > 800:
            text = text[:800].rstrip() + "..."
        snippets.append(f"{label}: {text}")
    history_block = "\n\n".join(snippets)
    return (
        "## Prior Conversation Context\n"
        f"{history_block}\n\n"
        "## Current User Request\n"
        f"{current_task}"
    )


def _extract_final_text(final_state: dict[str, Any]) -> str:
    summary = str(final_state.get("final_summary") or "").strip()
    if summary:
        return summary
    for msg in reversed(final_state.get("messages") or []):
        if msg.get("role") == "assistant" and isinstance(msg.get("content"), str):
            text = msg["content"].strip()
            if text:
                return text
    return "Task completed."


def _build_telemetry(
    final_state: dict[str, Any],
    *,
    settings: Settings,
    started_at: float,
) -> dict[str, Any]:
    raw_usage = final_state.get("total_usage") or {}
    usage = UsageStats(
        prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
        completion_tokens=int(raw_usage.get("completion_tokens", 0)),
        cached_tokens=int(raw_usage.get("cached_tokens", 0)),
    )
    duration_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
    return {
        "steps": int(final_state.get("step_count", 0)),
        "compactions": int(final_state.get("compaction_count", 0)),
        "verification_passed": bool(final_state.get("last_verification_passed", False)),
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "cached_tokens": usage.cached_tokens,
        "total_tokens": usage.total_tokens,
        "cache_hit_rate": round(usage.cache_hit_rate, 4),
        "estimated_cost_usd": estimate_cost_usd(settings.orchestrator_model, usage),
        "duration_ms": duration_ms,
        "model": settings.orchestrator_model,
    }


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _sse_stream(
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None],
) -> AsyncIterator[str]:
    while True:
        try:
            item = await asyncio.wait_for(queue.get(), timeout=15.0)
        except TimeoutError:
            yield ": ping\n\n"
            continue
        if item is None:
            break
        event_name, payload = item
        yield _format_sse(event_name, payload)


async def _cleanup_active_run(run: ActiveRun) -> None:
    if run._cleaned:
        return
    run._cleaned = True
    if run.mcp_manager is not None:
        with suppress(Exception):
            await run.mcp_manager.close()
    with suppress(Exception):
        await asyncio.to_thread(run.sandbox.stop)
    with suppress(Exception):
        await run.llm_client.close()
    if run.root_span_cm is not None:
        with suppress(Exception):
            run.root_span_cm.__exit__(None, None, None)
    with suppress(Exception):
        run.tracer.shutdown()


def create_app(
    *,
    sessions_path: Path | None = None,
    sandbox_factory: Callable[[Path, str], Any] | None = None,
    llm_client_factory: Callable[[Settings, AgentTracer], Any] | None = None,
) -> FastAPI:
    """Create the FastAPI application for the local swe-agent web UI."""
    resolved_sessions_path = sessions_path or Path(
        os.environ.get("SWE_AGENT_SESSIONS_FILE", DEFAULT_SESSIONS_FILENAME)
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        yield
        active_runs: dict[str, ActiveRun] = fastapi_app.state.active_runs
        for run in list(active_runs.values()):
            if run.task is not None and not run.task.done():
                run.task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await run.task
            await _cleanup_active_run(run)
        active_runs.clear()

    api = FastAPI(title="swe-agent web", version="0.1.0", lifespan=lifespan)
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    api.state.store = SessionStore(resolved_sessions_path)
    api.state.active_runs = {}
    api.state.sandbox_factory = sandbox_factory or (
        lambda repo, image: DockerSandbox(repo, image=image)
    )
    api.state.llm_client_factory = llm_client_factory or (
        lambda cfg_settings, tracer: LLMClient(cfg_settings, tracer=tracer)
    )

    def _get_store(req: Request) -> SessionStore:
        return req.app.state.store

    def _get_active_runs(req: Request) -> dict[str, ActiveRun]:
        return req.app.state.active_runs

    async def _drive_graph(
        *,
        run: ActiveRun,
        payload: Any,
        store: SessionStore,
        active_runs: dict[str, ActiveRun],
        start_sandbox: bool,
    ) -> None:
        try:
            if start_sandbox:
                await asyncio.to_thread(run.sandbox.start)

            interrupted_payload: dict[str, Any] | None = None
            async for update in run.graph.astream(
                payload,
                config=run.thread_cfg,
                stream_mode="updates",
            ):
                if "__interrupt__" in update:
                    interrupts = update["__interrupt__"]
                    raw_val = interrupts[0].value if interrupts else update["__interrupt__"]
                    if isinstance(raw_val, dict):
                        interrupted_payload = copy.deepcopy(raw_val)
                    else:
                        interrupted_payload = {
                            "message": "Approval required.",
                            "actions": [{"details": raw_val}],
                        }

            if interrupted_payload is not None:
                run.waiting_approval = True
                store.update_message(
                    run.session_id,
                    run.assistant_msg_id,
                    status="waiting_approval",
                    activity=run.activity,
                    pending_interrupt=interrupted_payload,
                )
                await run.queue.put(("hitl_interrupt", interrupted_payload))
                await run.queue.put(None)
                return

            snapshot = await run.graph.aget_state(run.thread_cfg)
            final_state = dict(snapshot.values)
            final_text = _extract_final_text(final_state)
            telemetry = _build_telemetry(
                final_state,
                settings=run.settings,
                started_at=run.started_at,
            )
            if run.root_span is not None:
                with suppress(Exception):
                    run.root_span.update(
                        output={
                            "finished": final_state.get("finished"),
                            "steps": final_state.get("step_count"),
                        }
                    )

            store.update_message(
                run.session_id,
                run.assistant_msg_id,
                content=final_text,
                status="done",
                activity=run.activity,
                telemetry=telemetry,
                clear_interrupt=True,
            )
            await run.queue.put(
                (
                    "final",
                    {
                        "content": final_text,
                        "telemetry": telemetry,
                        "activity": run.activity,
                        "message_id": run.assistant_msg_id,
                    },
                )
            )
            await run.queue.put(None)
            active_runs.pop(run.session_id, None)
            await _cleanup_active_run(run)
        except asyncio.CancelledError:
            store.update_message(
                run.session_id,
                run.assistant_msg_id,
                status="stopped",
                activity=run.activity,
                clear_interrupt=True,
            )
            with suppress(Exception):
                await run.queue.put(None)
            active_runs.pop(run.session_id, None)
            await _cleanup_active_run(run)
            raise
        except Exception as exc:
            err_msg = str(exc) or exc.__class__.__name__
            store.update_message(
                run.session_id,
                run.assistant_msg_id,
                status="error",
                activity=run.activity,
                clear_interrupt=True,
                error=err_msg,
            )
            await run.queue.put(("error", {"message": err_msg}))
            await run.queue.put(None)
            active_runs.pop(run.session_id, None)
            await _cleanup_active_run(run)

    @api.get("/api/config")
    async def get_ui_config(req: Request) -> dict[str, Any]:
        settings = get_settings()
        recent_repos: list[str] = []
        seen: set[str] = set()
        for summary in _get_store(req).list_summaries():
            rp = summary.repo_path.strip()
            if rp and rp not in seen and Path(rp).is_dir():
                seen.add(rp)
                recent_repos.append(rp)
        demo_repo = Path("/tmp/swe_demo_repo")
        if demo_repo.is_dir():
            demo_str = str(demo_repo)
            if demo_str not in seen:
                seen.add(demo_str)
                recent_repos.append(demo_str)
        return {
            "default_repo_path": str(Path.cwd()),
            "orchestrator_model": settings.orchestrator_model,
            "fast_model": settings.fast_model,
            "default_hitl": settings.hitl_enabled,
            "recent_repos": recent_repos,
        }

    @api.post("/api/pick-folder")
    async def pick_folder() -> dict[str, Any]:
        """Open native macOS Finder folder picker via osascript."""
        try:
            proc = await asyncio.create_subprocess_exec(
                "osascript",
                "-e",
                'POSIX path of (choose folder with prompt "Select repository folder")',
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _stderr = await proc.communicate()
        except FileNotFoundError:
            raise HTTPException(
                status_code=501,
                detail="Native folder picker is only available on macOS.",
            ) from None

        if proc.returncode != 0:
            return {"cancelled": True}

        selected = stdout.decode("utf-8", errors="replace").strip()
        if not selected:
            return {"cancelled": True}
        if len(selected) > 1 and selected.endswith("/"):
            selected = selected.rstrip("/")
        return {"path": selected}

    @api.get("/api/sessions")
    async def list_sessions(req: Request) -> list[SessionSummary]:
        return _get_store(req).list_summaries()

    @api.post("/api/sessions", status_code=201)
    async def create_session(req: Request, body: CreateSessionRequest) -> SessionRecord:
        settings = get_settings()
        repo_path = (body.repo_path or "").strip() or str(Path.cwd())
        hitl = settings.hitl_enabled if body.hitl_enabled is None else body.hitl_enabled
        return _get_store(req).create(
            repo_path=repo_path,
            preset=body.preset,
            hitl_enabled=hitl,
            title=body.title,
        )

    @api.get("/api/sessions/{session_id}")
    async def get_session(req: Request, session_id: str) -> SessionRecord:
        rec = _get_store(req).get(session_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        return rec

    @api.patch("/api/sessions/{session_id}")
    async def update_session(
        req: Request,
        session_id: str,
        body: UpdateSessionRequest,
    ) -> SessionRecord:
        store = _get_store(req)
        existing = store.get(session_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        if body.repo_path is not None and existing.messages:
            raise HTTPException(
                status_code=400,
                detail="repo_path cannot be changed after the session has started.",
            )
        updated = store.update(
            session_id,
            title=body.title,
            repo_path=body.repo_path.strip() if body.repo_path is not None else None,
            preset=body.preset,
            hitl_enabled=body.hitl_enabled,
        )
        assert updated is not None
        return updated

    @api.delete("/api/sessions/{session_id}")
    async def delete_session(req: Request, session_id: str) -> dict[str, bool]:
        active_runs = _get_active_runs(req)
        run = active_runs.pop(session_id, None)
        if run is not None:
            if run.task is not None and not run.task.done():
                run.task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await run.task
            await _cleanup_active_run(run)

        deleted = _get_store(req).delete(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Session not found.")
        return {"deleted": True}

    @api.post("/api/sessions/{session_id}/stop")
    async def stop_session_run(req: Request, session_id: str) -> dict[str, bool]:
        store = _get_store(req)
        if store.get(session_id) is None:
            raise HTTPException(status_code=404, detail="Session not found.")

        active_runs = _get_active_runs(req)
        run = active_runs.pop(session_id, None)
        if run is None:
            return {"stopped": False}

        if run.task is not None and not run.task.done():
            run.task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await run.task
        else:
            store.update_message(
                session_id,
                run.assistant_msg_id,
                status="stopped",
                activity=run.activity,
                clear_interrupt=True,
            )
            with suppress(Exception):
                await run.queue.put(None)
        await _cleanup_active_run(run)
        return {"stopped": True}

    @api.post("/api/sessions/{session_id}/run")
    async def run_session_task(
        req: Request,
        session_id: str,
        body: RunRequest,
    ) -> StreamingResponse:
        store = _get_store(req)
        active_runs = _get_active_runs(req)

        session = store.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        if session_id in active_runs:
            raise HTTPException(
                status_code=409,
                detail="Session already has an active or paused run.",
            )

        effective_repo_str = (
            body.repo_path.strip()
            if body.repo_path and not session.messages
            else session.repo_path
        )
        effective_preset = body.preset or session.preset
        effective_hitl = (
            session.hitl_enabled if body.hitl_enabled is None else body.hitl_enabled
        )

        resolved_repo = Path(effective_repo_str).expanduser().resolve()
        if not resolved_repo.exists() or not resolved_repo.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"Repository directory does not exist: {effective_repo_str}",
            )

        # Persist updated session parameters before appending messages.
        if (
            str(resolved_repo) != session.repo_path
            or effective_preset != session.preset
            or effective_hitl != session.hitl_enabled
        ):
            updated = store.update(
                session_id,
                repo_path=str(resolved_repo),
                preset=effective_preset,
                hitl_enabled=effective_hitl,
            )
            if updated is not None:
                session = updated

        task_text = body.task.strip()
        if not task_text:
            raise HTTPException(status_code=400, detail="Task must not be empty.")

        prompt_for_agent = _build_task_with_history(session, task_text)
        user_msg = ChatMessageRecord(role="user", content=task_text, status="done")
        assistant_msg = ChatMessageRecord(role="assistant", content="", status="streaming")

        new_title = _derive_session_title(task_text) if not session.messages else None
        store.append_messages(session_id, user_msg, assistant_msg, new_title=new_title)

        settings = get_settings()
        agent_cfg = get_ablation_config(effective_preset, max_steps=settings.max_steps)
        agent_cfg.hitl_enabled = effective_hitl

        tracer = AgentTracer(settings)
        llm_client = req.app.state.llm_client_factory(settings, tracer)
        sandbox = req.app.state.sandbox_factory(resolved_repo, DEFAULT_SANDBOX_IMAGE)
        toolkit = CoreToolkit(
            resolved_repo,
            sandbox=sandbox,
            offload_char_limit=settings.offload_char_limit,
        )
        mcp_manager: MCPManager | None = None
        if agent_cfg.enable_context_engineering and agent_cfg.enable_mcp:
            mcp_manager = MCPManager.for_repository(resolved_repo)

        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
        checkpointer = MemorySaver()
        thread_cfg = {"configurable": {"thread_id": f"web-{session_id}-{uuid.uuid4().hex[:8]}"}}

        root_span_cm = tracer.trace_task(
            "web:run",
            input_data={"repo": str(resolved_repo), "task": task_text, "preset": effective_preset},
            metadata=agent_cfg.model_dump(),
        )
        root_span = root_span_cm.__enter__()

        run = ActiveRun(
            session_id=session_id,
            assistant_msg_id=assistant_msg.id,
            settings=settings,
            sandbox=sandbox,
            toolkit=toolkit,
            mcp_manager=mcp_manager,
            tracer=tracer,
            llm_client=llm_client,
            checkpointer=checkpointer,
            graph=None,
            thread_cfg=thread_cfg,
            queue=queue,
            started_at=time.perf_counter(),
            root_span_cm=root_span_cm,
            root_span=root_span,
        )

        async def _on_event(event_type: str, data: dict[str, Any]) -> None:
            run.record_event(event_type, data)
            await run.queue.put((event_type, data))

        run.graph = build_agent_graph(
            llm_client,
            settings,
            toolkit,
            config=agent_cfg,
            checkpointer=checkpointer,
            mcp_manager=mcp_manager,
            tracer=tracer,
            on_event=_on_event,
        )
        active_runs[session_id] = run

        initial_state = create_initial_state(prompt_for_agent, max_steps=settings.max_steps)
        run.task = asyncio.create_task(
            _drive_graph(
                run=run,
                payload=initial_state,
                store=store,
                active_runs=active_runs,
                start_sandbox=True,
            ),
            name=f"swe-agent-run-{session_id}",
        )

        return StreamingResponse(
            _sse_stream(run.queue),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @api.post("/api/sessions/{session_id}/resume")
    async def resume_session_task(
        req: Request,
        session_id: str,
        body: ResumeRequest,
    ) -> StreamingResponse:
        store = _get_store(req)
        active_runs = _get_active_runs(req)

        if store.get(session_id) is None:
            raise HTTPException(status_code=404, detail="Session not found.")

        run = active_runs.get(session_id)
        if run is None or not run.waiting_approval:
            raise HTTPException(
                status_code=409,
                detail="No paused HITL approval is pending for this session.",
            )

        run.waiting_approval = False
        run.queue = asyncio.Queue()
        store.update_message(
            session_id,
            run.assistant_msg_id,
            status="streaming",
            activity=run.activity,
            clear_interrupt=True,
        )

        decision = {
            "approved": body.approved,
            "reason": None if body.approved else (body.reason or "Rejected by user."),
        }
        run.task = asyncio.create_task(
            _drive_graph(
                run=run,
                payload=Command(resume=decision),
                store=store,
                active_runs=active_runs,
                start_sandbox=False,
            ),
            name=f"swe-agent-resume-{session_id}",
        )

        return StreamingResponse(
            _sse_stream(run.queue),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return api


app = create_app()
