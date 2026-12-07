# swe-agent

Autonomous Software Engineering (SWE) agent (Web UI & CLI) built in Python with the native `openai` SDK (`AsyncOpenAI` over OpenRouter), `LangGraph`, isolated Docker sandboxing, Cache-Safe MCP Progressive Disclosure, and self-hosted Langfuse observability.

![swe-agent Web UI Demo](assets/swe_agent_demo.gif)

## Architecture (6 Layers)

```text
+------------------------------------------------------------------------------+
| Layer 6: Web UI, CLI & Evaluation Harness                                    |
|   FastAPI + SSE + React/Vite Web UI | swe-agent run | eval | report          |
+------------------------------------------------------------------------------+
| Layer 5: Observability & Tracing                                             |
|   AgentTracer (Langfuse 5.x + safe no-op mode: root trace -> spans -> gen)   |
+------------------------------------------------------------------------------+
| Layer 4: LangGraph Orchestration & Governance                                |
|   StateGraph + MemorySaver | Plan-and-Execute (manage_todo)                  |
|   Evaluator-Optimizer Gate (finish_task) | HITL interrupt() Gates            |
+------------------------------------------------------------------------------+
| Layer 3: Context Engineering & Parallel Sub-Agents                           |
|   Byte-for-Byte Static Prefix (Prompt Caching) | Procedural Memory           |
|   Context Compaction (tiktoken + fast_model) | Parallel explorer / verifier  |
+------------------------------------------------------------------------------+
| Layer 2: Tools, Guardrails & Cache-Safe MCP                                  |
|   ast_repo_map (tree-sitter) | smart_read_file | apply_search_replace        |
|   run_bash + Tool Output Offloading (/tmp/logs/step_N.log)                   |
|   MCPManager (stdio git/docs) via 2 static meta-tools (Progressive Discl.)   |
+------------------------------------------------------------------------------+
| Layer 1: LLM Transport & Isolated Execution                                  |
|   LLMClient (AsyncOpenAI + OpenRouter provider pinning + Pydantic retries)   |
|   DockerSandbox (network_mode=none, mem_limit=2g, nano_cpus=2e9, /workspace) |
+------------------------------------------------------------------------------+
```

## Quick Start

```bash
# 1. Install dependencies (Python 3.11+ with uv)
uv sync

# 2. Configure environment
cp .env.example .env
# Set OPENROUTER_API_KEY (and optional PROVIDER_ORDER / LANGFUSE_* keys)

# 3. (Optional) Build custom sandbox image with git, pytest, ruff preinstalled
docker build -f Dockerfile.sandbox -t swe-agent-sandbox:latest .

# 4. Run tests and linter
uv run pytest -v
uv run ruff check .
```

## Local Langfuse Tracing (Headless Setup)

`docker-compose.langfuse.yml` boots a self-hosted Langfuse + Postgres stack with headless project/key initialization (no manual UI signup required):

```bash
docker compose -f docker-compose.langfuse.yml up -d
```

Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` (matching the compose defaults for local dev) and open `http://localhost:3000` to inspect nested trace trees (`root task -> graph step spans -> LLM generations with prompt/completion/cached tokens, latency & estimated cost -> parallel sub-agent spans`). `AgentTracer` auto-detects Langfuse v2 (`/api/public/ingestion`) vs v3+ (SDK OTEL) and falls back to safe no-op mode when keys are empty.

## Web UI

A local web interface (`FastAPI` + Server-Sent Events backend in `src/swe_agent/web/server.py`, `React` + `Vite` + `Tailwind CSS` frontend in `web/`) lets you run and monitor the agent interactively in the browser:

- **Live SSE Activity Stream**: Real-time visibility into agent steps, tool executions, parallel sub-agents, context compaction, and syntax-highlighted Markdown responses.
- **Interactive HITL Approval Cards**: Approve or reject mutating/destructive tool calls (with optional rejection feedback) directly in the chat stream, or toggle HITL per session.
- **Persistent Sessions & Repo Picker**: Chat sessions are persisted locally in `.swe_ui_sessions.json` with sidebar history, stop/cancel support, preset switching (`baseline` / `context_eng` / `full`), native folder picker, and per-run token/cache/cost telemetry.

```bash
# Terminal 1: Start the FastAPI + SSE backend (http://127.0.0.1:8000)
uv run uvicorn swe_agent.web.server:app --reload --port 8000

# Terminal 2: Install frontend dependencies and start Vite dev server (http://127.0.0.1:5173)
cd web
npm install
npm run dev
```

Open `http://127.0.0.1:5173` in your browser (Vite proxies `/api` requests to the FastAPI backend on port `8000`).

## CLI Usage

```bash
# Inspect CLI commands
uv run swe-agent --help

# Interactive run with HITL approval gates on mutating/destructive tools
uv run swe-agent run --repo /path/to/repo --task "Fix failing unit test in auth.py"

# Headless run without HITL prompts
uv run swe-agent run --repo /path/to/repo --task "Add input validation" --no-hitl

# Use custom sandbox image
uv run swe-agent run --repo /path/to/repo --task "Fix bug" --sandbox-image swe-agent-sandbox:latest
```

## SWE-bench Lite Ablation Study Results

Live benchmark on `princeton-nlp/SWE-bench_Lite` (`--seed 42`, `--limit 10`, `--concurrency 1`, isolated Docker sandbox, `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite`; full methodology in [docs/ablation_report.md](docs/ablation_report.md)):

| Config | Tasks | Pass@1 | Avg Tokens | Token Reduction | Cache Hit Rate | Avg Cost (USD) | Avg Steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 10 | 0.0% (0/10) | 533,036 | 0.0% | 76.2% | $0.0236 | 39.7 |
| `context_eng` | 10 | 0.0% (0/10) | 246,760 | +53.7% | 60.9% | $0.0141 | 29.8 |
| `full` | 10 | 10.0% (1/10) | 403,790 | +24.2% | 64.2% | $0.0218 | 38.4 |

### Reproducing the Ablation Study

Three reproducible presets share the exact same seeded subset of `princeton-nlp/SWE-bench_Lite` (`--seed 42`). `--resume` is enabled by default so runs stopped by daily API quotas (`429`) continue without losing progress:

| Preset | Description |
| --- | --- |
| `baseline` | Plain ReAct loop (`enable_context_engineering=False`, `enable_subagents=False`, `enable_evaluator_loop=False`, `enable_mcp=False`) |
| `context_eng` | + AST repo map, Tool Output Offloading, Context Compaction, Prompt Caching, Cache-Safe MCP |
| `full` | + Parallel `explorer`/`verifier` sub-agents + Evaluator-Optimizer verification gate |

```bash
uv run swe-agent eval --config baseline --limit 10 --seed 42 --concurrency 1
uv run swe-agent eval --config context_eng --limit 10 --seed 42 --concurrency 1
uv run swe-agent eval --config full --limit 10 --seed 42 --concurrency 1

# Generate Markdown comparison table (Pass@1, Avg Tokens, Token Reduction %, Cache Hit Rate, Avg Cost)
uv run swe-agent report --results-dir eval_results
```

Each preset writes:
- `eval_results/<config>/predictions.jsonl` (compatible with the official `swebench` evaluator)
- `eval_results/<config>/metrics.jsonl` (tokens, cache hit rate, steps, latency, estimated cost)
