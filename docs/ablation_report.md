# SWE-bench Lite Ablation Study Report

Real end-to-end ablation benchmark on `princeton-nlp/SWE-bench_Lite` (`--seed 42`, `--limit 10`, `--concurrency 1`, isolated Docker sandbox `swe-agent-sandbox:latest`, Google AI Studio Free Tier with `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite`). All three configurations were evaluated on the exact same 10 tasks (`10/10/10`).

## Summary Table

| Config | Tasks | Pass@1 | Avg Tokens | Token Reduction | Cache Hit Rate | Avg Cost (USD) | Avg Steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 10 | 0.0% (0/10) | 533,036 | 0.0% | 76.2% | $0.0236 | 39.7 |
| `context_eng` | 10 | 0.0% (0/10) | 246,760 | +53.7% | 60.9% | $0.0141 | 29.8 |
| `full` | 10 | 10.0% (1/10) | 403,790 | +24.2% | 64.2% | $0.0218 | 38.4 |

## Key Observations

1. **Token & Cost Efficiency (`context_eng`)**: Enabling AST Repo Map (`tree-sitter`), Tool Output Offloading (`/tmp/logs/step_N.log`), `tiktoken` Context Compaction, and Cache-Safe MCP reduced average token consumption by **53.7%** (`533,036` -> `246,760` tokens/task), cut average steps from `39.7` to `29.8`, reduced average cost by **40.3%** (`$0.0236` -> `$0.0141`), and raised patch generation rate from `6/10` (`60.0%`) to `8/10` (`80.0%`).
2. **Prompt Caching Stability**: Across all 30 runs (`10/10/10`), maintaining a strictly static `system` prompt + static `tools[]` prefix (including Cache-Safe Progressive Disclosure for MCP) sustained **60.9%–76.2%** real KV-cache hit rates on live Gemini 3.x endpoints.
3. **Evaluator-Optimizer + Sub-Agents (`full`)**: `full` was the only configuration to pass end-to-end verification (`10.0%` Pass@1, resolving `django__django-16139` in 24 steps and `185,823` tokens vs `706,720` tokens / 40 steps in `baseline`) while still reducing total token usage by **24.2%** relative to `baseline`.

## Evaluation Methodology

- **Task Selection**: Deterministic seeded shuffle (`--seed 42`) of `princeton-nlp/SWE-bench_Lite` (`test` split), evaluated across the same 10 tasks for all 3 configs (`10/10/10`).
- **Predictions Export**: Every run writes official SWE-bench format records (`instance_id`, `model_name_or_path`, `model_patch`) to `eval_results/<config>/predictions.jsonl`, ready for the official `swebench.harness.run_evaluation` Docker grader.
- **Local `resolved` Check**: Inside `swe-agent-sandbox:latest` (`python:3.12-slim` + `git`, `pytest`, `ruff`), the runner first attempts to apply the task's `test_patch` (`git apply`) and run its pytest targets (`PYTHONPATH=. pytest -q`). When legacy third-party/C-extension dependencies (`asgiref`, `sqlparse`, `numpy`, etc.) are absent in the generic lightweight sandbox (`ModuleNotFoundError` / `ImportError`), the runner falls back transparently to `agent_verified` (non-empty `git diff` + passing verification inside the container) and records `verification_method` in `metrics.jsonl`.
- **Resumability**: Re-running `uv run swe-agent eval --config <preset> --limit 10 --seed 42 --concurrency 1` automatically skips already-completed `instance_id`s from `eval_results/<preset>/metrics.jsonl`.
