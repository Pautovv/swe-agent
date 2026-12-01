"""Deterministic SWE-bench Lite ablation runner producing official predictions JSONL."""

from __future__ import annotations

import asyncio
import json
import random
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from openai import RateLimitError
from pydantic import BaseModel

from swe_agent.agent.graph import AgentConfig, build_agent_graph, create_initial_state
from swe_agent.config import Settings
from swe_agent.llm.client import LLMClient, UsageStats
from swe_agent.mcp_integration.client import MCPManager
from swe_agent.observability.tracing import AgentTracer, estimate_cost_usd
from swe_agent.sandbox.docker_env import DockerSandbox
from swe_agent.tools.core import CoreToolkit

AblationPreset = Literal["baseline", "context_eng", "full"]
_DIFF_FILE_RE = re.compile(r"^diff --git a/\S+ b/(\S+)$", re.MULTILINE)


class QuotaExhaustedError(RuntimeError):
    """Raised when the upstream API returns 429 quota exhausted after all retries."""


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
    verification_method: str = "agent_verified"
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


def _load_existing_metrics(path: Path) -> list[TaskEvalMetrics]:
    if not path.is_file():
        return []
    records: list[TaskEvalMetrics] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        records.append(TaskEvalMetrics.model_validate_json(stripped))
    return records


def _verify_with_test_patch(
    sandbox: Any,
    repo_dir: Path,
    task: SWEBenchTask,
) -> tuple[bool | None, str]:
    """Attempt to apply SWE-bench test_patch and run its pytest targets in DockerSandbox."""
    if not task.test_patch.strip():
        return None, "no_test_patch"

    test_files = [f for f in _DIFF_FILE_RE.findall(task.test_patch) if f.endswith(".py")]
    if not test_files:
        return None, "no_test_files"

    apply_proc = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=task.test_patch,
        cwd=repo_dir.resolve(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if apply_proc.returncode != 0:
        return None, "test_patch_apply_failed"

    try:
        targets = " ".join(test_files[:5])
        res = sandbox.exec_command(f"PYTHONPATH=. pytest -q {targets}", timeout=60)
        combined = res.combined_output
        if res.exit_code == 0:
            return True, "test_patch"
        if "ModuleNotFoundError" in combined or "ImportError" in combined:
            return None, "env_missing"
        return False, "test_patch"
    finally:
        subprocess.run(
            ["git", "apply", "-R", "--whitespace=nowarn", "-"],
            input=task.test_patch,
            cwd=repo_dir.resolve(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )


def prepare_task_repo(task: SWEBenchTask, work_dir: Path) -> Path:
    """Clone task repository (cached) and check out an isolated copy at base_commit."""
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_root = (
        work_dir.parent / "_repo_cache"
        if work_dir.name in ("baseline", "context_eng", "full")
        else work_dir / "_repo_cache"
    )
    cache_dir = cache_root / task.repo.replace("/", "__")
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
    test_patch_resolved: bool | None = None
    verification_method = "agent_verified"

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
            if git_diff.strip():
                test_patch_resolved, method = _verify_with_test_patch(sandbox, repo_dir, task)
                if test_patch_resolved is not None:
                    verification_method = method

            root_span.update(
                output={
                    "finished": bool(result_state.get("finished")),
                    "verified": bool(result_state.get("last_verification_passed")),
                    "test_patch_resolved": test_patch_resolved,
                    "patch_chars": len(git_diff),
                }
            )
    except RateLimitError as exc:
        raise QuotaExhaustedError(
            f"Rate limit / quota exhausted on {task.instance_id}: {exc}"
        ) from exc
    except Exception as exc:
        if "429" in str(exc) and "quota" in str(exc).lower():
            raise QuotaExhaustedError(
                f"Rate limit / quota exhausted on {task.instance_id}: {exc}"
            ) from exc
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
    if test_patch_resolved is not None:
        resolved = bool(git_diff.strip()) and test_patch_resolved
    else:
        resolved = bool(git_diff.strip()) and bool(
            result_state.get("last_verification_passed", False)
        )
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
        verification_method=verification_method,
        error=error_msg,
    )
    return git_diff, metrics


async def run_ablation_benchmark(
    *,
    preset: AblationPreset,
    settings: Settings,
    limit: int = 50,
    seed: int = 42,
    concurrency: int = 1,
    resume: bool = True,
    output_dir: Path = Path("eval_results"),
    work_dir: Path = Path(".eval_workspaces"),
    tasks: Sequence[SWEBenchTask] | None = None,
    sandbox_image: str = "swe-agent-sandbox:latest",
    task_evaluator: Callable[..., Any] | None = None,
    on_status: Callable[[str], None] | None = None,
) -> list[TaskEvalMetrics]:
    """Run an ablation preset with resume, bounded concurrency, and graceful 429 stop."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")

    selected_tasks = (
        list(tasks)
        if tasks is not None
        else load_swebench_lite_tasks(limit=limit, seed=seed)
    )

    preset_dir = output_dir / preset
    predictions_path = preset_dir / "predictions.jsonl"
    metrics_path = preset_dir / "metrics.jsonl"
    preset_dir.mkdir(parents=True, exist_ok=True)

    existing_metrics: list[TaskEvalMetrics] = []
    if resume:
        existing_metrics = _load_existing_metrics(metrics_path)
    else:
        predictions_path.write_text("", encoding="utf-8")
        metrics_path.write_text("", encoding="utf-8")

    completed_ids = {m.instance_id for m in existing_metrics if m.error is None}
    remaining_tasks = [t for t in selected_tasks if t.instance_id not in completed_ids]

    if on_status is not None and completed_ids:
        on_status(
            f"[resume] Skipping {len(selected_tasks) - len(remaining_tasks)} already-completed "
            f"task(s) for '{preset}'; {len(remaining_tasks)} remaining."
        )

    tracer = AgentTracer(settings)
    model_tag = f"swe-agent-{preset}-{settings.orchestrator_model}"
    all_metrics: list[TaskEvalMetrics] = list(existing_metrics)
    evaluator_fn = task_evaluator or evaluate_single_task

    semaphore = asyncio.Semaphore(concurrency)
    io_lock = asyncio.Lock()
    quota_exhausted = asyncio.Event()

    async def _run_one(task: SWEBenchTask) -> None:
        if quota_exhausted.is_set():
            return
        async with semaphore:
            if quota_exhausted.is_set():
                return
            try:
                git_diff, metrics = await evaluator_fn(
                    task,
                    preset=preset,
                    settings=settings,
                    work_dir=work_dir / preset,
                    tracer=tracer,
                    sandbox_image=sandbox_image,
                )
            except QuotaExhaustedError as exc:
                quota_exhausted.set()
                if on_status is not None:
                    on_status(
                        f"[quota] Daily/API 429 quota exhausted on {task.instance_id}: {exc}. "
                        f"Saved {len(all_metrics)} completed task(s); stopping cleanly."
                    )
                return

            async with io_lock:
                write_prediction_jsonl(
                    predictions_path,
                    instance_id=task.instance_id,
                    model_name_or_path=model_tag,
                    model_patch=git_diff,
                )
                _append_metrics_jsonl(metrics_path, metrics)
                all_metrics.append(metrics)
                if on_status is not None:
                    on_status(
                        f"[{preset}] {task.instance_id}: resolved={metrics.resolved} "
                        f"steps={metrics.steps} tokens={metrics.total_tokens:,} "
                        f"cache={metrics.cache_hit_rate * 100:.1f}% "
                        f"({len(all_metrics)}/{len(selected_tasks)})"
                    )

    try:
        if concurrency == 1:
            for task in remaining_tasks:
                if quota_exhausted.is_set():
                    break
                await _run_one(task)
        else:
            await asyncio.gather(*(_run_one(task) for task in remaining_tasks))
    finally:
        tracer.shutdown()

    return all_metrics
