"""Langfuse tracing wrapper supporting v3+ SDK, v2 ingestion API, and safe no-op mode."""

from __future__ import annotations

import contextvars
import datetime
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from typing import Any

import httpx
from langfuse import Langfuse

from swe_agent.config import Settings
from swe_agent.llm.client import UsageStats

# Approximate USD per 1M tokens: (uncached_input, cached_input, output)
_MODEL_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    "anthropic/claude-sonnet-4": (3.00, 0.30, 15.00),
    "anthropic/claude-3.5-sonnet": (3.00, 0.30, 15.00),
    "deepseek/deepseek-chat": (0.27, 0.07, 1.10),
    "google/gemini-2.5-flash": (0.15, 0.0375, 0.60),
    "google/gemini-2.0-flash": (0.10, 0.025, 0.40),
    "gemini-3-flash-preview": (0.15, 0.0375, 0.60),
    "gemini-3.5-flash-lite": (0.10, 0.025, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.025, 0.40),
    "gemini-3.8-flash": (0.15, 0.0375, 0.60),
}
_DEFAULT_PRICING_PER_M: tuple[float, float, float] = (1.00, 0.25, 3.00)

_CURRENT_TRACE_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "swe_agent_trace_id", default=None
)
_CURRENT_OBS_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "swe_agent_obs_id", default=None
)


def _utc_iso() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat().replace("+00:00", "Z")


def estimate_cost_usd(model: str, usage: UsageStats) -> float:
    """Estimate USD cost accounting for prompt cache discounts."""
    normalized = model.strip().lower()
    pricing = _DEFAULT_PRICING_PER_M
    for prefix, rates in _MODEL_PRICING_PER_M.items():
        if normalized == prefix or normalized.startswith(prefix):
            pricing = rates
            break

    input_rate, cached_rate, output_rate = pricing
    cached_tokens = min(max(usage.cached_tokens, 0), max(usage.prompt_tokens, 0))
    uncached_input_tokens = max(usage.prompt_tokens - cached_tokens, 0)
    completion_tokens = max(usage.completion_tokens, 0)

    cost = (
        (uncached_input_tokens / 1_000_000) * input_rate
        + (cached_tokens / 1_000_000) * cached_rate
        + (completion_tokens / 1_000_000) * output_rate
    )
    return round(cost, 6)


def _detect_langfuse_v2(host: str) -> bool:
    """Return True if the configured Langfuse host reports a v2.x server."""
    try:
        resp = httpx.get(f"{host.rstrip('/')}/api/public/health", timeout=2.0)
        if resp.status_code == 200:
            version = str(resp.json().get("version", ""))
            return version.startswith("2.")
    except Exception:
        return False
    return False


class _LangfuseV2Observation:
    """Buffered observation handle flushed via Langfuse v2 /api/public/ingestion."""

    def __init__(
        self,
        *,
        client: _LangfuseV2Client,
        kind: str,
        obs_id: str,
        trace_id: str,
        parent_id: str | None,
        name: str,
        input_data: Any = None,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> None:
        self._client = client
        self._kind = kind
        self.id = obs_id
        self.trace_id = trace_id
        self._parent_id = parent_id
        self._name = name
        self._start_time = _utc_iso()
        self._input = input_data
        self._output: Any = None
        self._metadata: dict[str, Any] = dict(metadata or {})
        self._model = model
        self._usage_details: dict[str, int] | None = None
        self._cost_details: dict[str, float] | None = None
        self._level: str | None = None
        self._status_message: str | None = None

    def update(
        self,
        *,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
        usage_details: dict[str, int] | None = None,
        cost_details: dict[str, float] | None = None,
        level: str | None = None,
        status_message: str | None = None,
        **kwargs: Any,
    ) -> None:
        if output is not None:
            self._output = output
        if metadata:
            self._metadata.update(metadata)
        if model is not None:
            self._model = model
        if usage_details is not None:
            self._usage_details = dict(usage_details)
        if cost_details is not None:
            self._cost_details = dict(cost_details)
        if level is not None:
            self._level = level
        if status_message is not None:
            self._status_message = status_message

    def finalize(self) -> None:
        end_time = _utc_iso()
        if self._kind == "agent":
            body: dict[str, Any] = {
                "id": self.trace_id,
                "timestamp": self._start_time,
                "name": self._name,
                "input": self._input,
                "output": self._output,
                "metadata": self._metadata,
            }
            self._client.enqueue("trace-create", body)
            return

        body = {
            "id": self.id,
            "traceId": self.trace_id,
            "name": self._name,
            "startTime": self._start_time,
            "endTime": end_time,
            "input": self._input,
            "output": self._output,
            "metadata": self._metadata,
        }
        if self._parent_id is not None:
            body["parentObservationId"] = self._parent_id
        if self._level is not None:
            body["level"] = self._level
        if self._status_message is not None:
            body["statusMessage"] = self._status_message

        if self._kind == "generation":
            if self._model is not None:
                body["model"] = self._model
            if self._usage_details is not None:
                cached = int(self._usage_details.get("cached_input", 0))
                body["usage"] = {
                    "input": int(self._usage_details.get("input", 0)),
                    "output": int(self._usage_details.get("output", 0)),
                    "total": int(self._usage_details.get("total", 0)),
                    "unit": "TOKENS",
                }
                body["metadata"]["cached_tokens"] = cached
            if self._cost_details is not None:
                body["metadata"]["estimated_cost_usd"] = float(
                    self._cost_details.get("total", 0.0)
                )
            self._client.enqueue("generation-create", body)
        else:
            self._client.enqueue("span-create", body)


class _LangfuseV2Client:
    """Lightweight REST batch ingestion client compatible with Langfuse v2.x servers."""

    def __init__(self, *, public_key: str, secret_key: str, host: str) -> None:
        self._auth = (public_key, secret_key)
        self._endpoint = f"{host.rstrip('/')}/api/public/ingestion"
        self._batch: list[dict[str, Any]] = []

    def enqueue(self, event_type: str, body: dict[str, Any]) -> None:
        self._batch.append(
            {
                "id": str(uuid.uuid4()),
                "timestamp": _utc_iso(),
                "type": event_type,
                "body": body,
            }
        )

    @contextmanager
    def start_as_current_observation(
        self,
        *,
        name: str,
        as_type: str = "span",
        input: Any = None,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> Iterator[_LangfuseV2Observation]:
        parent_trace = _CURRENT_TRACE_ID.get()
        parent_obs = _CURRENT_OBS_ID.get()

        if as_type == "agent" or parent_trace is None:
            trace_id = str(uuid.uuid4())
            obs_id = trace_id
            obs_parent = None
        else:
            trace_id = parent_trace
            obs_id = str(uuid.uuid4())
            obs_parent = parent_obs if parent_obs != trace_id else None

        obs = _LangfuseV2Observation(
            client=self,
            kind=as_type,
            obs_id=obs_id,
            trace_id=trace_id,
            parent_id=obs_parent,
            name=name,
            input_data=input,
            metadata=metadata,
            model=model,
        )
        t_tok = _CURRENT_TRACE_ID.set(trace_id)
        o_tok = _CURRENT_OBS_ID.set(obs_id)
        try:
            yield obs
        finally:
            obs.finalize()
            _CURRENT_OBS_ID.reset(o_tok)
            _CURRENT_TRACE_ID.reset(t_tok)

    def flush(self) -> None:
        if not self._batch:
            return
        # Ensure trace-create events precede child spans/generations in the batch.
        traces = [e for e in self._batch if e["type"] == "trace-create"]
        others = [e for e in self._batch if e["type"] != "trace-create"]
        payload = {"batch": traces + others}
        self._batch.clear()
        with suppress(Exception):
            httpx.post(self._endpoint, auth=self._auth, json=payload, timeout=10.0)

    def shutdown(self) -> None:
        self.flush()


class SpanHandle:
    """Handle for updating an active trace/span observation (or no-op)."""

    def __init__(self, observation: Any | None = None) -> None:
        self._observation = observation
        self._start = time.perf_counter()

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000.0

    def update(
        self,
        *,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        level: str | None = None,
        status_message: str | None = None,
    ) -> None:
        if self._observation is None:
            return
        kwargs: dict[str, Any] = {}
        if output is not None:
            kwargs["output"] = output
        if metadata is not None:
            kwargs["metadata"] = metadata
        if level is not None:
            kwargs["level"] = level
        if status_message is not None:
            kwargs["status_message"] = status_message
        if kwargs:
            self._observation.update(**kwargs)


class GenerationHandle(SpanHandle):
    """Handle for recording LLM token usage, cache hits, latency, and cost."""

    def __init__(self, model: str, observation: Any | None = None) -> None:
        super().__init__(observation)
        self._model = model

    def record_usage(
        self,
        usage: UsageStats,
        *,
        output: Any = None,
        model: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> float:
        """Record generation usage, latency, and estimated USD cost; returns cost."""
        effective_model = model or self._model
        cost_usd = estimate_cost_usd(effective_model, usage)
        latency_ms = round(self.elapsed_ms, 2)

        if self._observation is None:
            return cost_usd

        merged_meta = dict(metadata or {})
        merged_meta["latency_ms"] = latency_ms
        merged_meta["cache_hit_rate"] = round(usage.cache_hit_rate, 4)
        merged_meta["cached_tokens"] = usage.cached_tokens

        self._observation.update(
            model=effective_model,
            output=output,
            usage_details={
                "input": usage.prompt_tokens,
                "output": usage.completion_tokens,
                "cached_input": usage.cached_tokens,
                "total": usage.total_tokens,
            },
            cost_details={"total": cost_usd},
            metadata=merged_meta,
        )
        return cost_usd


class AgentTracer:
    """Thin wrapper over Langfuse (v3+ SDK and v2 REST) with automatic no-op fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
    ) -> None:
        self._client: Any | None = None
        if client is not None:
            self._client = client
        elif settings is not None and settings.langfuse_enabled:
            pub = settings.langfuse_public_key.get_secret_value()
            sec = settings.langfuse_secret_key.get_secret_value()
            if _detect_langfuse_v2(settings.langfuse_host):
                self._client = _LangfuseV2Client(
                    public_key=pub,
                    secret_key=sec,
                    host=settings.langfuse_host,
                )
            else:
                self._client = Langfuse(
                    public_key=pub,
                    secret_key=sec,
                    host=settings.langfuse_host,
                )

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @contextmanager
    def trace_task(
        self,
        name: str,
        *,
        input_data: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        """Open a root trace observation for a full agent task run."""
        if self._client is None:
            yield SpanHandle(None)
            return

        with self._client.start_as_current_observation(
            name=name,
            as_type="agent",
            input=input_data,
            metadata=metadata,
        ) as obs:
            yield SpanHandle(obs)

    @contextmanager
    def span(
        self,
        name: str,
        *,
        input_data: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        """Open a nested span for a graph node, tool batch, or parallel sub-agent."""
        if self._client is None:
            yield SpanHandle(None)
            return

        with self._client.start_as_current_observation(
            name=name,
            as_type="span",
            input=input_data,
            metadata=metadata,
        ) as obs:
            yield SpanHandle(obs)

    @contextmanager
    def generation(
        self,
        name: str,
        *,
        model: str,
        input_data: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[GenerationHandle]:
        """Open a nested generation observation for an LLM completion call."""
        if self._client is None:
            yield GenerationHandle(model, None)
            return

        with self._client.start_as_current_observation(
            name=name,
            as_type="generation",
            model=model,
            input=input_data,
            metadata=metadata,
        ) as obs:
            yield GenerationHandle(model, obs)

    def flush(self) -> None:
        if self._client is not None and hasattr(self._client, "flush"):
            self._client.flush()

    def shutdown(self) -> None:
        if self._client is not None:
            if hasattr(self._client, "flush"):
                self._client.flush()
            if hasattr(self._client, "shutdown"):
                self._client.shutdown()
