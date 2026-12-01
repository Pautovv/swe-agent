"""Unit tests for Langfuse tracing, SWE-bench ablation runner/report, and CLI."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from swe_agent.cli import app
from swe_agent.config import Settings
from swe_agent.evals.report import generate_ablation_markdown, load_metrics_jsonl
from swe_agent.evals.swebench_runner import (
    QuotaExhaustedError,
    SWEBenchTask,
    TaskEvalMetrics,
    get_ablation_config,
    run_ablation_benchmark,
    write_prediction_jsonl,
)
from swe_agent.llm.client import UsageStats
from swe_agent.observability.tracing import AgentTracer, estimate_cost_usd


def test_estimate_cost_usd_accounts_for_cached_tokens() -> None:
    uncached = estimate_cost_usd(
        "anthropic/claude-sonnet-4",
        UsageStats(prompt_tokens=1_000_000, completion_tokens=0, cached_tokens=0),
    )
    cached = estimate_cost_usd(
        "anthropic/claude-sonnet-4",
        UsageStats(prompt_tokens=1_000_000, completion_tokens=0, cached_tokens=800_000),
    )
    assert uncached == pytest.approx(3.0)
    assert cached == pytest.approx(0.84)
    assert cached < uncached


def test_agent_tracer_noop_mode_without_keys() -> None:
    settings = Settings(_env_file=None)
    tracer = AgentTracer(settings)
    assert tracer.enabled is False

    with tracer.trace_task("task:noop", input_data={"task": "x"}) as root:
        root.update(output={"ok": True})
        with tracer.span("graph:agent_step:1") as span:
            span.update(metadata={"step": 1})
            with tracer.generation("llm_completion", model="google/gemini-2.5-flash") as gen:
                cost = gen.record_usage(
                    UsageStats(prompt_tokens=1000, completion_tokens=100, cached_tokens=500)
                )
                assert cost > 0

    tracer.flush()
    tracer.shutdown()


def test_agent_tracer_logs_nested_observations_to_langfuse_client() -> None:
    recorded_obs: list[dict[str, Any]] = []

    class _FakeObs:
        def __init__(self, entry: dict[str, Any]) -> None:
            self._entry = entry

        def update(self, **kwargs: Any) -> None:
            self._entry.setdefault("updates", []).append(kwargs)

    class _FakeLangfuse:
        def __init__(self) -> None:
            self.flushed = False
            self.closed = False

        @contextmanager
        def start_as_current_observation(self, **kwargs: Any):
            entry = {"start": kwargs, "updates": []}
            recorded_obs.append(entry)
            yield _FakeObs(entry)

        def flush(self) -> None:
            self.flushed = True

        def shutdown(self) -> None:
            self.closed = True

    fake_client = _FakeLangfuse()
    tracer = AgentTracer(client=fake_client)
    assert tracer.enabled is True

    with tracer.trace_task("task:root", input_data={"task": "fix"}) as root:
        with tracer.span("subagent:explorer", input_data={"role": "explorer"}) as sub:
            with tracer.generation("llm_completion", model="anthropic/claude-sonnet-4") as gen:
                gen.record_usage(
                    UsageStats(prompt_tokens=2000, completion_tokens=150, cached_tokens=1200),
                    output={"tool_calls": ["ast_repo_map"]},
                )
            sub.update(output={"summary": "found bug"})
        root.update(output={"finished": True})

    tracer.shutdown()
    assert fake_client.flushed is True
    assert fake_client.closed is True

    assert [obs["start"]["name"] for obs in recorded_obs] == [
        "task:root",
        "subagent:explorer",
        "llm_completion",
    ]
    assert [obs["start"]["as_type"] for obs in recorded_obs] == [
        "agent",
        "span",
        "generation",
    ]
    gen_update = recorded_obs[2]["updates"][0]
    assert gen_update["usage_details"] == {
        "input": 2000,
        "output": 150,
        "cached_input": 1200,
        "total": 2150,
    }
    assert gen_update["cost_details"]["total"] > 0
    assert "latency_ms" in gen_update["metadata"]


def test_ablation_presets_match_specification() -> None:
    baseline = get_ablation_config("baseline")
    assert baseline.enable_context_engineering is False
    assert baseline.enable_subagents is False
    assert baseline.enable_evaluator_loop is False
    assert baseline.enable_mcp is False
    assert baseline.hitl_enabled is False

    ctx = get_ablation_config("context_eng")
    assert ctx.enable_context_engineering is True
    assert ctx.enable_mcp is True
    assert ctx.enable_subagents is False
    assert ctx.enable_evaluator_loop is False
    assert ctx.hitl_enabled is False

    full = get_ablation_config("full")
    assert full.enable_context_engineering is True
    assert full.enable_mcp is True
    assert full.enable_subagents is True
    assert full.enable_evaluator_loop is True
    assert full.hitl_enabled is False


def test_predictions_jsonl_and_ablation_markdown_report(tmp_path: Path) -> None:
    pred_file = tmp_path / "full" / "predictions.jsonl"
    write_prediction_jsonl(
        pred_file,
        instance_id="django__django-10001",
        model_name_or_path="swe-agent-full",
        model_patch="diff --git a/a.py b/a.py\n",
    )
    loaded_pred = json.loads(pred_file.read_text(encoding="utf-8").strip())
    assert loaded_pred == {
        "instance_id": "django__django-10001",
        "model_name_or_path": "swe-agent-full",
        "model_patch": "diff --git a/a.py b/a.py\n",
    }

    samples = {
        "baseline": [
            TaskEvalMetrics(
                instance_id="t1",
                config_name="baseline",
                model_name="m",
                resolved=False,
                total_tokens=10_000,
                prompt_tokens=9_000,
                completion_tokens=1_000,
                cached_tokens=0,
                cache_hit_rate=0.0,
                steps=12,
                latency_sec=30.0,
                estimated_cost_usd=0.042,
                patch_chars=120,
            ),
            TaskEvalMetrics(
                instance_id="t2",
                config_name="baseline",
                model_name="m",
                resolved=True,
                total_tokens=10_000,
                prompt_tokens=9_000,
                completion_tokens=1_000,
                cached_tokens=0,
                cache_hit_rate=0.0,
                steps=8,
                latency_sec=20.0,
                estimated_cost_usd=0.042,
                patch_chars=80,
            ),
        ],
        "context_eng": [
            TaskEvalMetrics(
                instance_id="t1",
                config_name="context_eng",
                model_name="m",
                resolved=True,
                total_tokens=6_000,
                prompt_tokens=5_000,
                completion_tokens=1_000,
                cached_tokens=3_500,
                cache_hit_rate=0.7,
                steps=9,
                latency_sec=18.0,
                estimated_cost_usd=0.020,
                patch_chars=120,
            ),
            TaskEvalMetrics(
                instance_id="t2",
                config_name="context_eng",
                model_name="m",
                resolved=True,
                total_tokens=6_000,
                prompt_tokens=5_000,
                completion_tokens=1_000,
                cached_tokens=3_500,
                cache_hit_rate=0.7,
                steps=7,
                latency_sec=14.0,
                estimated_cost_usd=0.020,
                patch_chars=80,
            ),
        ],
        "full": [
            TaskEvalMetrics(
                instance_id="t1",
                config_name="full",
                model_name="m",
                resolved=True,
                total_tokens=5_000,
                prompt_tokens=4_000,
                completion_tokens=1_000,
                cached_tokens=3_200,
                cache_hit_rate=0.8,
                steps=6,
                latency_sec=12.0,
                estimated_cost_usd=0.015,
                patch_chars=110,
            ),
            TaskEvalMetrics(
                instance_id="t2",
                config_name="full",
                model_name="m",
                resolved=True,
                total_tokens=5_000,
                prompt_tokens=4_000,
                completion_tokens=1_000,
                cached_tokens=3_200,
                cache_hit_rate=0.8,
                steps=6,
                latency_sec=11.0,
                estimated_cost_usd=0.015,
                patch_chars=90,
            ),
        ],
    }

    for cfg_name, items in samples.items():
        mpath = tmp_path / cfg_name / "metrics.jsonl"
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text("\n".join(m.model_dump_json() for m in items) + "\n", encoding="utf-8")

    assert len(load_metrics_jsonl(tmp_path / "full" / "metrics.jsonl")) == 2

    md = generate_ablation_markdown(tmp_path)
    assert "| `baseline` | 2 | 50.0% (1/2) | 10,000 | 0.0% | 0.0% | $0.0420 | 10.0 |" in md
    assert "| `context_eng` | 2 | 100.0% (2/2) | 6,000 | +40.0% | 70.0% | $0.0200 | 8.0 |" in md
    assert "| `full` | 2 | 100.0% (2/2) | 5,000 | +50.0% | 80.0% | $0.0150 | 6.0 |" in md


def test_cli_help_commands() -> None:
    runner = CliRunner()
    for args in (["--help"], ["run", "--help"], ["eval", "--help"], ["report", "--help"]):
        res = runner.invoke(app, args)
        assert res.exit_code == 0, f"Failed for {args}: {res.output}"


async def test_eval_runner_resume_and_graceful_429_stop(tmp_path: Path) -> None:
    settings = Settings(_env_file=None)
    tasks = [
        SWEBenchTask(instance_id="t1", repo="o/r", base_commit="abc", problem_statement="p1"),
        SWEBenchTask(instance_id="t2", repo="o/r", base_commit="abc", problem_statement="p2"),
        SWEBenchTask(instance_id="t3", repo="o/r", base_commit="abc", problem_statement="p3"),
    ]
    seen_ids: list[str] = []

    async def fake_eval_run1(task: SWEBenchTask, **kwargs: Any) -> tuple[str, TaskEvalMetrics]:
        seen_ids.append(task.instance_id)
        if task.instance_id == "t2":
            raise QuotaExhaustedError("429 daily quota reached")
        return (
            "diff --git a/x.py b/x.py\n",
            TaskEvalMetrics(
                instance_id=task.instance_id,
                config_name="full",
                model_name="m",
                resolved=True,
                total_tokens=1000,
                prompt_tokens=800,
                completion_tokens=200,
                cached_tokens=400,
                cache_hit_rate=0.5,
                steps=5,
                latency_sec=1.0,
                estimated_cost_usd=0.001,
                patch_chars=25,
            ),
        )

    res1 = await run_ablation_benchmark(
        preset="full",
        settings=settings,
        concurrency=1,
        resume=True,
        output_dir=tmp_path,
        tasks=tasks,
        task_evaluator=fake_eval_run1,
    )
    assert [m.instance_id for m in res1] == ["t1"]
    assert seen_ids == ["t1", "t2"]

    # Resume picks up at t2 and t3, skipping already-completed t1
    seen_ids.clear()

    async def fake_eval_run2(task: SWEBenchTask, **kwargs: Any) -> tuple[str, TaskEvalMetrics]:
        seen_ids.append(task.instance_id)
        return (
            "diff --git a/x.py b/x.py\n",
            TaskEvalMetrics(
                instance_id=task.instance_id,
                config_name="full",
                model_name="m",
                resolved=True,
                total_tokens=1000,
                prompt_tokens=800,
                completion_tokens=200,
                cached_tokens=400,
                cache_hit_rate=0.5,
                steps=5,
                latency_sec=1.0,
                estimated_cost_usd=0.001,
                patch_chars=25,
            ),
        )

    res2 = await run_ablation_benchmark(
        preset="full",
        settings=settings,
        concurrency=1,
        resume=True,
        output_dir=tmp_path,
        tasks=tasks,
        task_evaluator=fake_eval_run2,
    )
    assert seen_ids == ["t2", "t3"]
    assert [m.instance_id for m in res2] == ["t1", "t2", "t3"]
