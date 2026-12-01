"""Aggregate SWE-bench Lite ablation results into a Markdown comparison table."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from swe_agent.evals.swebench_runner import TaskEvalMetrics


class ConfigSummary(BaseModel):
    """Aggregated benchmark metrics for a single ablation configuration."""

    config_name: str
    num_tasks: int
    resolved_count: int
    pass_at_1: float
    avg_tokens: float
    token_reduction_pct: float | None = None
    cache_hit_rate: float
    avg_cost_usd: float
    avg_steps: float
    avg_latency_sec: float


def load_metrics_jsonl(path: Path) -> list[TaskEvalMetrics]:
    """Load TaskEvalMetrics records from a JSONL file."""
    if not path.is_file():
        return []
    records: list[TaskEvalMetrics] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        records.append(TaskEvalMetrics.model_validate_json(stripped))
    return records


def aggregate_config_metrics(
    config_name: str,
    metrics: Sequence[TaskEvalMetrics],
    *,
    baseline_avg_tokens: float | None = None,
) -> ConfigSummary:
    """Compute Pass@1, average tokens, token reduction %, cache-hit rate, and cost."""
    n = len(metrics)
    if n == 0:
        return ConfigSummary(
            config_name=config_name,
            num_tasks=0,
            resolved_count=0,
            pass_at_1=0.0,
            avg_tokens=0.0,
            token_reduction_pct=None,
            cache_hit_rate=0.0,
            avg_cost_usd=0.0,
            avg_steps=0.0,
            avg_latency_sec=0.0,
        )

    resolved_count = sum(1 for m in metrics if m.resolved)
    total_prompt = sum(m.prompt_tokens for m in metrics)
    total_cached = sum(m.cached_tokens for m in metrics)
    avg_tokens = sum(m.total_tokens for m in metrics) / n
    cache_hit = (total_cached / total_prompt) if total_prompt > 0 else 0.0

    reduction_pct: float | None = None
    if baseline_avg_tokens is not None and baseline_avg_tokens > 0:
        reduction_pct = ((baseline_avg_tokens - avg_tokens) / baseline_avg_tokens) * 100.0

    return ConfigSummary(
        config_name=config_name,
        num_tasks=n,
        resolved_count=resolved_count,
        pass_at_1=(resolved_count / n) * 100.0,
        avg_tokens=avg_tokens,
        token_reduction_pct=reduction_pct,
        cache_hit_rate=cache_hit * 100.0,
        avg_cost_usd=sum(m.estimated_cost_usd for m in metrics) / n,
        avg_steps=sum(m.steps for m in metrics) / n,
        avg_latency_sec=sum(m.latency_sec for m in metrics) / n,
    )


def generate_ablation_markdown(
    results_dir: Path,
    configs: Sequence[str] = ("baseline", "context_eng", "full"),
) -> str:
    """Generate a Markdown summary table comparing ablation study configurations."""
    loaded: dict[str, list[TaskEvalMetrics]] = {
        name: load_metrics_jsonl(results_dir / name / "metrics.jsonl") for name in configs
    }

    baseline_metrics = loaded.get("baseline", [])
    baseline_avg_tokens = (
        sum(m.total_tokens for m in baseline_metrics) / len(baseline_metrics)
        if baseline_metrics
        else None
    )

    lines = [
        "| Config | Tasks | Pass@1 | Avg Tokens | Token Reduction | Cache Hit Rate | Avg Cost (USD) | Avg Steps |",  # noqa: E501
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for name in configs:
        summary = aggregate_config_metrics(
            name,
            loaded.get(name, []),
            baseline_avg_tokens=baseline_avg_tokens,
        )
        if summary.num_tasks == 0:
            lines.append(f"| `{name}` | 0 | - | - | - | - | - | - |")
            continue

        reduction_str = (
            "0.0%"
            if name == "baseline"
            else (
                f"{summary.token_reduction_pct:+.1f}%"
                if summary.token_reduction_pct is not None
                else "-"
            )
        )
        lines.append(
            f"| `{summary.config_name}` | {summary.num_tasks} | "
            f"{summary.pass_at_1:.1f}% ({summary.resolved_count}/{summary.num_tasks}) | "
            f"{summary.avg_tokens:,.0f} | {reduction_str} | "
            f"{summary.cache_hit_rate:.1f}% | ${summary.avg_cost_usd:.4f} | "
            f"{summary.avg_steps:.1f} |"
        )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SWE-bench ablation Markdown report.")
    parser.add_argument(
        "results_dir",
        nargs="?",
        default="eval_results",
        help="Directory containing <config>/metrics.jsonl files.",
    )
    args = parser.parse_args()
    print(generate_ablation_markdown(Path(args.results_dir)))


if __name__ == "__main__":
    main()
