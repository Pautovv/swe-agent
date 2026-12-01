"""Local stdio MCP server for searching and reading project documentation."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

from mcp.server import MCPServer

from swe_agent.tools.guardrails import validate_workspace_path

_DOC_EXTENSIONS = frozenset({".md", ".mdx", ".rst", ".txt"})
_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        "dist",
        "build",
    }
)


def create_docs_server(docs_root: str | Path) -> MCPServer:
    """Create a read-only MCPServer for searching/reading markdown and text docs."""
    resolved_root = Path(docs_root).resolve()
    server = MCPServer(
        name="docs",
        instructions="Read-only documentation search and reader scoped to the project docs.",
    )

    @server.tool()
    def search_docs(query: str, max_results: int = 20) -> str:
        """Search markdown/text documentation files for a case-insensitive query."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return "Error: query must not be empty."
        if max_results < 1 or max_results > 100:
            return "Error: max_results must be between 1 and 100."

        try:
            pattern = re.compile(cleaned_query, re.IGNORECASE)
        except re.error:
            pattern = re.compile(re.escape(cleaned_query), re.IGNORECASE)

        matches: list[str] = []
        for root, dirs, files in os.walk(resolved_root):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            for fname in sorted(files):
                if fname.startswith(".env") and fname not in (
                    ".env.example",
                    ".env.sample",
                    ".env.template",
                ):
                    continue
                file_path = Path(root) / fname
                if file_path.suffix.lower() not in _DOC_EXTENSIONS:
                    continue
                try:
                    text = file_path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                rel_posix = file_path.relative_to(resolved_root).as_posix()
                for line_no, line in enumerate(text.splitlines(), start=1):
                    if pattern.search(line):
                        matches.append(f"{rel_posix}:{line_no}: {line.strip()[:200]}")
                        if len(matches) >= max_results:
                            return "\n".join(matches)

        if not matches:
            return f"No documentation matches found for '{cleaned_query}'."
        return "\n".join(matches)

    @server.tool()
    def read_doc(path: str, max_chars: int = 8000) -> str:
        """Read a documentation file relative to the docs root."""
        decision = validate_workspace_path(path, allow_tmp_logs=False)
        if not decision.allowed:
            return decision.reason or f"Error: blocked path '{path}'."
        if max_chars < 100 or max_chars > 50_000:
            return "Error: max_chars must be between 100 and 50000."

        cleaned = path.strip().replace("\\", "/")
        if cleaned.startswith("/workspace/"):
            cleaned = cleaned[len("/workspace/") :]
        target = (resolved_root / cleaned).resolve()
        if target != resolved_root and resolved_root not in target.parents:
            return f"Error: path '{path}' escapes documentation root."
        if not target.is_file():
            return f"Error: documentation file '{path}' does not exist."

        content = target.read_text(encoding="utf-8", errors="replace")
        if len(content) > max_chars:
            return (
                content[:max_chars].rstrip()
                + f"\n... [truncated doc at {max_chars} chars]"
            )
        return content

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local stdio docs MCP server.")
    parser.add_argument(
        "--docs-root",
        default=os.environ.get("SWE_AGENT_DOCS_ROOT", "."),
        help="Path to the documentation root directory.",
    )
    args = parser.parse_args()
    server = create_docs_server(args.docs_root)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
