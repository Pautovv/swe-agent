"""Langfuse tracing wrapper with safe no-op mode when keys are absent."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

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
}
_DEFAULT_PRICING_PER_M: tuple[float, float, float] = (1.00, 0.25, 3.00)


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
    """Thin wrapper over Langfuse 5.x with automatic no-op fallback when unconfigured."""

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
            self._client = Langfuse(
                public_key=settings.langfuse_public_key.get_secret_value(),
                secret_key=settings.langfuse_secret_key.get_secret_value(),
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
