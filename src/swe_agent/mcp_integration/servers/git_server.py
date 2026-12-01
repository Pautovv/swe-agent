"""Local stdio MCP server providing safe read-only git inspection tools."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from pathlib import Path

from mcp.server import MCPServer

from swe_agent.tools.guardrails import validate_workspace_path

_SAFE_REF_RE = re.compile(r"^[A-Za-z0-9._/~^:@-]+$")
_MAX_OUTPUT_CHARS = 12_000


def _run_git(repo_root: Path, args: list[str], *, timeout: int = 15) -> str:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"Error running git: {exc}"

    stdout = proc.stdout.rstrip("\n")
    stderr = proc.stderr.rstrip("\n")
    if proc.returncode != 0:
        detail = stderr or stdout or f"git exited with code {proc.returncode}"
        return f"Error (exit_code={proc.returncode}): {detail}"

    if not stdout:
        return "(no output)"
    if len(stdout) > _MAX_OUTPUT_CHARS:
        return stdout[:_MAX_OUTPUT_CHARS] + f"\n... [truncated at {_MAX_OUTPUT_CHARS} chars]"
    return stdout


def create_git_server(repo_root: str | Path) -> MCPServer:
    """Create a read-only MCPServer scoped strictly to repo_root."""
    resolved_root = Path(repo_root).resolve()
    server = MCPServer(
        name="git",
        instructions="Read-only git inspection tools scoped to the repository.",
    )

    @server.tool()
    def git_log(max_count: int = 10) -> str:
        """Show recent commit history (--oneline --decorate)."""
        if max_count < 1 or max_count > 100:
            return "Error: max_count must be between 1 and 100."
        return _run_git(
            resolved_root,
            ["log", f"-n{max_count}", "--oneline", "--decorate"],
        )

    @server.tool()
    def git_diff(ref: str = "HEAD") -> str:
        """Show git diff against a git ref (default: HEAD)."""
        cleaned = ref.strip()
        if not cleaned or cleaned.startswith("-") or not _SAFE_REF_RE.match(cleaned):
            return f"Error: invalid or unsafe git ref '{ref}'."
        out = _run_git(resolved_root, ["diff", cleaned])
        return "(no diff)" if out == "(no output)" else out

    @server.tool()
    def git_blame(path: str, start_line: int = 1, end_line: int = 50) -> str:
        """Show git blame annotations for an inclusive line range of a file."""
        decision = validate_workspace_path(path, allow_tmp_logs=False)
        if not decision.allowed:
            return decision.reason or f"Error: blocked path '{path}'."

        if start_line < 1 or end_line < start_line:
            return "Error: require 1 <= start_line <= end_line."
        if end_line - start_line + 1 > 250:
            return "Error: git_blame range cannot exceed 250 lines."

        cleaned = path.strip().replace("\\", "/")
        if cleaned.startswith("/workspace/"):
            cleaned = cleaned[len("/workspace/") :]
        target = (resolved_root / cleaned).resolve()
        if target != resolved_root and resolved_root not in target.parents:
            return f"Error: path '{path}' escapes repository root."
        if not target.is_file():
            return f"Error: file '{path}' does not exist."

        rel_posix = target.relative_to(resolved_root).as_posix()
        return _run_git(
            resolved_root,
            ["blame", "-L", f"{start_line},{end_line}", "--", rel_posix],
        )

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local stdio git MCP server.")
    parser.add_argument(
        "--repo-root",
        default=os.environ.get("SWE_AGENT_REPO_ROOT", "."),
        help="Path to the target git repository.",
    )
    args = parser.parse_args()
    server = create_git_server(args.repo_root)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
