"""SWE-bench Lite evaluation runner and ablation study reporting."""

from swe_agent.evals.report import (
    ConfigSummary,
    aggregate_config_metrics,
    generate_ablation_markdown,
    load_metrics_jsonl,
)
from swe_agent.evals.swebench_runner import (
    AblationPreset,
    SWEBenchTask,
    TaskEvalMetrics,
    capture_git_diff,
    evaluate_single_task,
    get_ablation_config,
    load_swebench_lite_tasks,
    run_ablation_benchmark,
    write_prediction_jsonl,
)

__all__ = [
    "AblationPreset",
    "ConfigSummary",
    "SWEBenchTask",
    "TaskEvalMetrics",
    "aggregate_config_metrics",
    "capture_git_diff",
    "evaluate_single_task",
    "generate_ablation_markdown",
    "get_ablation_config",
    "load_metrics_jsonl",
    "load_swebench_lite_tasks",
    "run_ablation_benchmark",
    "write_prediction_jsonl",
]
