"""Deterministic SWE-bench Lite ablation runner producing official predictions JSONL."""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from swe_agent.agent.graph import AgentConfig, build_agent_graph, create_initial_state
from swe_agent.config import Settings
from swe_agent.llm.client import LLMClient, UsageStats
from swe_agent.mcp_integration.client import MCPManager
from swe_agent.observability.tracing import AgentTracer, estimate_cost_usd
from swe_agent.sandbox.docker_env import DockerSandbox
from swe_agent.tools.core import CoreToolkit

AblationPreset = Literal["baseline", "context_eng", "full"]


class SWEBenchTask(BaseModel):
    """Subset of SWE-bench Lite task metadata needed for evaluation."""

    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    test_patch: str = ""
    fail_to_pass: str = ""


class TaskEvalMetrics(BaseModel):
    """Per-task evaluation telemetry recorded alongside predictions JSONL."""

    instance_id: str
    config_name: str
    model_name: str
    resolved: bool
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    cache_hit_rate: float
    steps: int
    latency_sec: float
    estimated_cost_usd: float
    patch_chars: int
    error: str | None = None


def get_ablation_config(preset: AblationPreset, *, max_steps: int = 40) -> AgentConfig:
    """Return the AgentConfig corresponding to an ablation study preset."""
    if preset == "baseline":
        return AgentConfig(
            enable_context_engineering=False,
            enable_subagents=False,
            enable_evaluator_loop=False,
            enable_mcp=False,
            hitl_enabled=False,
            max_steps=max_steps,
        )
    if preset == "context_eng":
        return AgentConfig(
            enable_context_engineering=True,
            enable_subagents=False,
            enable_evaluator_loop=False,
            enable_mcp=True,
            hitl_enabled=False,
            max_steps=max_steps,
        )
    if preset == "full":
        return AgentConfig(
            enable_context_engineering=True,
            enable_subagents=True,
            enable_evaluator_loop=True,
            enable_mcp=True,
            hitl_enabled=False,
            max_steps=max_steps,
        )
    raise ValueError(f"Unknown ablation preset: {preset}")


def load_swebench_lite_tasks(
    *,
    limit: int = 50,
    seed: int = 42,
    split: str = "test",
) -> list[SWEBenchTask]:
    """Load a deterministic seeded subset of princeton-nlp/SWE-bench_Lite."""
    if limit <= 0:
        raise ValueError("limit must be a positive integer")

    from datasets import load_dataset

    dataset = load_dataset("princeton-nlp/SWE-bench_Lite", split=split)
    indices = list(range(len(dataset)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    selected_indices = indices[: min(limit, len(indices))]

    tasks: list[SWEBenchTask] = []
    for idx in selected_indices:
        row = dataset[idx]
        tasks.append(
            SWEBenchTask(
                instance_id=str(row["instance_id"]),
                repo=str(row["repo"]),
                base_commit=str(row["base_commit"]),
                problem_statement=str(row["problem_statement"]),
                test_patch=str(row.get("test_patch") or ""),
                fail_to_pass=str(row.get("FAIL_TO_PASS") or ""),
            )
        )
    return tasks


def capture_git_diff(repo_path: Path) -> str:
    """Capture unstaged and staged repository edits as a unified git diff."""
    proc = subprocess.run(
        ["git", "diff"],
        cwd=repo_path.resolve(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return proc.stdout if proc.returncode == 0 else ""


def write_prediction_jsonl(
    path: Path,
    *,
    instance_id: str,
    model_name_or_path: str,
    model_patch: str,
) -> None:
    """Append one SWE-bench evaluator-compatible prediction record to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "instance_id": instance_id,
        "model_name_or_path": model_name_or_path,
        "model_patch": model_patch,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _append_metrics_jsonl(path: Path, metrics: TaskEvalMetrics) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(metrics.model_dump_json() + "\n")


def prepare_task_repo(task: SWEBenchTask, work_dir: Path) -> Path:
    """Clone task repository (cached) and check out an isolated copy at base_commit."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = work_dir / "_repo_cache" / task.repo.replace("/", "__")
    if not cache_dir.exists():
        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", f"https://github.com/{task.repo}.git", str(cache_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )

    instance_dir = work_dir / task.instance_id.replace("/", "__")
    if instance_dir.exists():
        shutil.rmtree(instance_dir)
    subprocess.run(
        ["git", "clone", str(cache_dir), str(instance_dir)],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    subprocess.run(
        ["git", "checkout", task.base_commit],
        cwd=instance_dir,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return instance_dir


async def evaluate_single_task(
    task: SWEBenchTask,
    *,
    preset: AblationPreset,
    settings: Settings,
    work_dir: Path,
    tracer: AgentTracer | None = None,
    llm_client: LLMClient | None = None,
    repo_path_override: Path | None = None,
    sandbox_factory: Callable[[Path], Any] | None = None,
    sandbox_image: str = "swe-agent-sandbox:latest",
) -> tuple[str, TaskEvalMetrics]:
    """Run the SWE-agent on one task and return (git_diff, TaskEvalMetrics)."""
    agent_cfg = get_ablation_config(preset, max_steps=settings.max_steps)
    active_tracer = tracer or AgentTracer(settings)
    owns_llm = llm_client is None
    client = llm_client or LLMClient(settings, tracer=active_tracer)
    started_at = time.perf_counter()

    repo_dir = repo_path_override or prepare_task_repo(task, work_dir)
    make_sandbox = sandbox_factory or (
        lambda path: DockerSandbox(path, image=sandbox_image)
    )

    git_diff = ""
    error_msg: str | None = None
    result_state: dict[str, Any] = {}

    try:
        with (
            active_tracer.trace_task(
                f"swebench:{preset}:{task.instance_id}",
                input_data={
                    "instance_id": task.instance_id,
                    "repo": task.repo,
                    "preset": preset,
                },
                metadata=agent_cfg.model_dump(),
            ) as root_span,
            make_sandbox(repo_dir) as sandbox,
        ):
            toolkit = CoreToolkit(
                repo_dir,
                sandbox=sandbox,
                offload_char_limit=settings.offload_char_limit,
            )

            mcp_manager: MCPManager | None = None
            if agent_cfg.enable_context_engineering and agent_cfg.enable_mcp:
                mcp_manager = MCPManager.for_repository(repo_dir)

            try:
                graph = build_agent_graph(
                    client,
                    settings,
                    toolkit,
                    config=agent_cfg,
                    mcp_manager=mcp_manager,
                    tracer=active_tracer,
                )
                result_state = await graph.ainvoke(
                    create_initial_state(task.problem_statement, max_steps=settings.max_steps),
                    config={"configurable": {"thread_id": f"{preset}:{task.instance_id}"}},
                )
            finally:
                if mcp_manager is not None:
                    await mcp_manager.close()

            git_diff = capture_git_diff(repo_dir)
            root_span.update(
                output={
                    "finished": bool(result_state.get("finished")),
                    "verified": bool(result_state.get("last_verification_passed")),
                    "patch_chars": len(git_diff),
                }
            )
    except Exception as exc:
        error_msg = str(exc)
    finally:
        if owns_llm:
            await client.close()
        active_tracer.flush()

    latency_sec = round(time.perf_counter() - started_at, 3)
    raw_usage = result_state.get("total_usage") or {}
    usage = UsageStats(
        prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
        completion_tokens=int(raw_usage.get("completion_tokens", 0)),
        cached_tokens=int(raw_usage.get("cached_tokens", 0)),
    )
    resolved = bool(git_diff.strip()) and bool(result_state.get("last_verification_passed", False))
    metrics = TaskEvalMetrics(
        instance_id=task.instance_id,
        config_name=preset,
        model_name=settings.orchestrator_model,
        resolved=resolved,
        total_tokens=usage.total_tokens,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        cached_tokens=usage.cached_tokens,
        cache_hit_rate=round(usage.cache_hit_rate, 4),
        steps=int(result_state.get("step_count", 0)),
        latency_sec=latency_sec,
        estimated_cost_usd=estimate_cost_usd(settings.orchestrator_model, usage),
        patch_chars=len(git_diff),
        error=error_msg,
    )
    return git_diff, metrics


async def run_ablation_benchmark(
    *,
    preset: AblationPreset,
    settings: Settings,
    limit: int = 50,
    seed: int = 42,
    output_dir: Path = Path("eval_results"),
    work_dir: Path = Path(".eval_workspaces"),
    tasks: Sequence[SWEBenchTask] | None = None,
    sandbox_image: str = "swe-agent-sandbox:latest",
) -> list[TaskEvalMetrics]:
    """Run an ablation preset over SWE-bench Lite tasks and persist JSONL outputs."""
    selected_tasks = (
        list(tasks)
        if tasks is not None
        else load_swebench_lite_tasks(limit=limit, seed=seed)
    )

    preset_dir = output_dir / preset
    predictions_path = preset_dir / "predictions.jsonl"
    metrics_path = preset_dir / "metrics.jsonl"
    preset_dir.mkdir(parents=True, exist_ok=True)
    predictions_path.write_text("", encoding="utf-8")
    metrics_path.write_text("", encoding="utf-8")

    tracer = AgentTracer(settings)
    model_tag = f"swe-agent-{preset}-{settings.orchestrator_model}"
    all_metrics: list[TaskEvalMetrics] = []

    try:
        for task in selected_tasks:
            git_diff, metrics = await evaluate_single_task(
                task,
                preset=preset,
                settings=settings,
                work_dir=work_dir / preset,
                tracer=tracer,
                sandbox_image=sandbox_image,
            )
            write_prediction_jsonl(
                predictions_path,
                instance_id=task.instance_id,
                model_name_or_path=model_tag,
                model_patch=git_diff,
            )
            _append_metrics_jsonl(metrics_path, metrics)
            all_metrics.append(metrics)
    finally:
        tracer.shutdown()

    return all_metrics
