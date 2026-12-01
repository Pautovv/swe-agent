"""Typer + Rich CLI for running swe-agent interactively and executing ablations."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Annotated, Any

import typer
from langgraph.types import Command
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from swe_agent.agent.graph import build_agent_graph, create_initial_state
from swe_agent.config import Settings, get_settings
from swe_agent.evals.report import generate_ablation_markdown
from swe_agent.evals.swebench_runner import (
    AblationPreset,
    get_ablation_config,
    run_ablation_benchmark,
)
from swe_agent.llm.client import LLMClient, UsageStats
from swe_agent.mcp_integration.client import MCPManager
from swe_agent.observability.tracing import AgentTracer, estimate_cost_usd
from swe_agent.sandbox.docker_env import DockerSandbox
from swe_agent.tools.core import CoreToolkit

app = typer.Typer(
    name="swe-agent",
    help=(
        "Autonomous SWE agent CLI with Context Engineering, Docker sandbox, "
        "parallel sub-agents, MCP, and Langfuse tracing."
    ),
    no_args_is_help=True,
)
console = Console()


def _render_todo_table(todo_items: list[dict[str, Any]]) -> None:
    if not todo_items:
        return
    table = Table(title="Working Memory Plan (TODO)", show_lines=False)
    table.add_column("#", justify="right", style="cyan", no_wrap=True)
    table.add_column("Status", style="magenta", no_wrap=True)
    table.add_column("Step", style="white")
    for idx, item in enumerate(todo_items, start=1):
        status = str(item.get("status", "pending"))
        style = {"done": "green", "in_progress": "yellow"}.get(status, "dim")
        table.add_row(str(idx), f"[{style}]{status}[/{style}]", str(item.get("content", "")))
    console.print(table)


def _render_final_summary(state: dict[str, Any], settings: Settings) -> None:
    raw_usage = state.get("total_usage") or {}
    usage = UsageStats(
        prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
        completion_tokens=int(raw_usage.get("completion_tokens", 0)),
        cached_tokens=int(raw_usage.get("cached_tokens", 0)),
    )
    cost = estimate_cost_usd(settings.orchestrator_model, usage)

    table = Table(title="Run Summary", show_header=False)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("Steps", str(state.get("step_count", 0)))
    table.add_row("Compactions", str(state.get("compaction_count", 0)))
    table.add_row("Verification Passed", str(state.get("last_verification_passed", False)))
    table.add_row("Prompt Tokens", f"{usage.prompt_tokens:,}")
    table.add_row("Completion Tokens", f"{usage.completion_tokens:,}")
    table.add_row("Cached Tokens", f"{usage.cached_tokens:,} ({usage.cache_hit_rate * 100:.1f}%)")
    table.add_row("Estimated Cost", f"${cost:.4f}")
    console.print(table)

    summary_text = str(state.get("final_summary") or "Completed.")
    console.print(Panel(summary_text, title="Final Summary", border_style="green"))


def _prompt_hitl_decision(interrupt_value: Any) -> dict[str, Any]:
    actions = (
        interrupt_value.get("actions", [])
        if isinstance(interrupt_value, dict)
        else [{"details": interrupt_value}]
    )
    formatted = json.dumps(actions, indent=2, ensure_ascii=False)
    console.print(
        Panel(
            formatted,
            title="[bold yellow]HITL Approval Required[/bold yellow]",
            border_style="yellow",
        )
    )
    approved = Confirm.ask("Approve and execute this action?", default=True, console=console)
    if approved:
        return {"approved": True, "reason": None}
    reason = Prompt.ask("Rejection reason (sent to agent)", default="Rejected by user")
    return {"approved": False, "reason": reason}


async def _run_interactive_agent(
    *,
    repo: Path,
    task: str,
    preset: AblationPreset,
    hitl_enabled: bool,
    settings: Settings,
    sandbox_image: str,
) -> None:
    agent_cfg = get_ablation_config(preset, max_steps=settings.max_steps)
    agent_cfg.hitl_enabled = hitl_enabled

    tracer = AgentTracer(settings)
    llm_client = LLMClient(settings, tracer=tracer)
    thread_cfg = {"configurable": {"thread_id": f"cli-{uuid.uuid4().hex[:8]}"}}

    console.print(
        Panel(
            f"[bold]Repo:[/bold] {repo}\n"
            f"[bold]Model:[/bold] {settings.orchestrator_model} "
            f"(fast: {settings.fast_model})\n"
            f"[bold]Config:[/bold] {preset} | [bold]HITL:[/bold] {hitl_enabled} | "
            f"[bold]Langfuse:[/bold] {'enabled' if tracer.enabled else 'no-op'}\n"
            f"[bold]Task:[/bold] {task}",
            title="swe-agent",
            border_style="blue",
        )
    )

    try:
        with (
            tracer.trace_task(
                "cli:run",
                input_data={"repo": str(repo), "task": task, "preset": preset},
                metadata=agent_cfg.model_dump(),
            ) as root_span,
            DockerSandbox(repo, image=sandbox_image) as sandbox,
        ):
            toolkit = CoreToolkit(
                repo,
                sandbox=sandbox,
                offload_char_limit=settings.offload_char_limit,
            )
            mcp_manager: MCPManager | None = None
            if agent_cfg.enable_context_engineering and agent_cfg.enable_mcp:
                mcp_manager = MCPManager.for_repository(repo)

            try:
                graph = build_agent_graph(
                    llm_client,
                    settings,
                    toolkit,
                    config=agent_cfg,
                    mcp_manager=mcp_manager,
                    tracer=tracer,
                )

                payload: Any = create_initial_state(task, max_steps=settings.max_steps)
                while True:
                    interrupted_payload: Any = None
                    async for update in graph.astream(
                        payload,
                        config=thread_cfg,
                        stream_mode="updates",
                    ):
                        if "__interrupt__" in update:
                            interrupts = update["__interrupt__"]
                            interrupted_payload = (
                                interrupts[0].value if interrupts else update["__interrupt__"]
                            )
                            continue

                        for node_name, node_out in update.items():
                            if not isinstance(node_out, dict):
                                continue
                            if node_name == "compact_context" and node_out.get("compaction_count"):
                                console.print(
                                    "[bold magenta]Context compacted[/bold magenta] "
                                    f"(#{node_out['compaction_count']})"
                                )
                            elif node_name == "agent_step":
                                step = node_out.get("step_count", "?")
                                pending = [
                                    tc["name"] for tc in node_out.get("pending_tool_calls", [])
                                ]
                                label = ", ".join(pending) if pending else "final response"
                                console.print(f"[cyan]Step {step}[/cyan] -> {label}")
                            elif node_name == "execute_tools" and node_out.get("todo"):
                                _render_todo_table(node_out["todo"])

                    if interrupted_payload is not None:
                        decision = _prompt_hitl_decision(interrupted_payload)
                        payload = Command(resume=decision)
                        continue
                    break

                snapshot = await graph.aget_state(thread_cfg)
                final_state = dict(snapshot.values)
                root_span.update(
                    output={
                        "finished": final_state.get("finished"),
                        "steps": final_state.get("step_count"),
                    }
                )
                _render_final_summary(final_state, settings)
            finally:
                if mcp_manager is not None:
                    await mcp_manager.close()
    finally:
        await llm_client.close()
        tracer.shutdown()


@app.command("run")
def run_cmd(
    repo: Annotated[Path, typer.Option("--repo", help="Path to local target repository.")],
    task: Annotated[str, typer.Option("--task", help="Task description for the agent.")],
    no_hitl: Annotated[
        bool,
        typer.Option("--no-hitl", help="Disable HITL confirmation prompts (headless mode)."),
    ] = False,
    config: Annotated[
        str,
        typer.Option("--config", help="Agent preset: baseline | context_eng | full."),
    ] = "full",
    model: Annotated[
        str | None,
        typer.Option("--model", help="Override orchestrator model."),
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", help="Override max agent steps."),
    ] = None,
    sandbox_image: Annotated[
        str,
        typer.Option("--sandbox-image", help="Docker image for isolated sandbox."),
    ] = "swe-agent-sandbox:latest",
) -> None:
    """Run the autonomous SWE agent interactively on a local repository."""
    if config not in ("baseline", "context_eng", "full"):
        raise typer.BadParameter("config must be one of: baseline, context_eng, full")

    resolved_repo = repo.resolve()
    if not resolved_repo.is_dir():
        raise typer.BadParameter(f"Repository directory does not exist: {repo}")

    settings = get_settings()
    if model is not None:
        settings.orchestrator_model = model
    if max_steps is not None:
        settings.max_steps = max_steps

    hitl_enabled = False if no_hitl else settings.hitl_enabled
    asyncio.run(
        _run_interactive_agent(
            repo=resolved_repo,
            task=task,
            preset=config,  # type: ignore[arg-type]
            hitl_enabled=hitl_enabled,
            settings=settings,
            sandbox_image=sandbox_image,
        )
    )


@app.command("eval")
def eval_cmd(
    config: Annotated[
        str,
        typer.Option("--config", help="Ablation preset: baseline | context_eng | full."),
    ] = "full",
    limit: Annotated[
        int,
        typer.Option("--limit", min=1, help="Number of SWE-bench Lite tasks to evaluate."),
    ] = 5,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Deterministic sampling seed."),
    ] = 42,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", min=1, help="Max concurrent task evaluations."),
    ] = 1,
    resume: Annotated[
        bool,
        typer.Option("--resume/--no-resume", help="Skip instance_ids already in metrics.jsonl."),
    ] = True,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Directory to save predictions.jsonl and metrics.jsonl."),
    ] = Path("eval_results"),
    work_dir: Annotated[
        Path,
        typer.Option("--work-dir", help="Working directory for cloned evaluation repos."),
    ] = Path(".eval_workspaces"),
    sandbox_image: Annotated[
        str,
        typer.Option("--sandbox-image", help="Docker image for evaluation sandboxes."),
    ] = "swe-agent-sandbox:latest",
) -> None:
    """Run SWE-bench Lite ablation study for a given configuration."""
    if config not in ("baseline", "context_eng", "full"):
        raise typer.BadParameter("config must be one of: baseline, context_eng, full")

    settings = get_settings()
    console.print(
        f"Running SWE-bench Lite ablation [bold cyan]{config}[/bold cyan] "
        f"(limit={limit}, seed={seed}, concurrency={concurrency}, resume={resume})..."
    )
    metrics = asyncio.run(
        run_ablation_benchmark(
            preset=config,  # type: ignore[arg-type]
            settings=settings,
            limit=limit,
            seed=seed,
            concurrency=concurrency,
            resume=resume,
            output_dir=output_dir,
            work_dir=work_dir,
            sandbox_image=sandbox_image,
            on_status=lambda msg: console.print(msg),
        )
    )

    resolved = sum(1 for m in metrics if m.resolved)
    console.print(
        Panel(
            f"Completed {len(metrics)} task(s) | Resolved: {resolved}/{len(metrics)}\n"
            f"Predictions: {output_dir / config / 'predictions.jsonl'}\n"
            f"Metrics: {output_dir / config / 'metrics.jsonl'}",
            title=f"Ablation Complete: {config}",
            border_style="green",
        )
    )


@app.command("report")
def report_cmd(
    results_dir: Annotated[
        Path,
        typer.Option("--results-dir", help="Directory containing ablation config subfolders."),
    ] = Path("eval_results"),
) -> None:
    """Print the Markdown ablation study comparison table."""
    markdown = generate_ablation_markdown(results_dir)
    console.print(markdown)


if __name__ == "__main__":
    app()
