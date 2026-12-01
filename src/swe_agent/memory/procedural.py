"""Repository procedural memory loader (AGENTS.md or deterministic summary)."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

_SKIP_TOP_LEVEL = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
        "dist",
        "build",
    }
)


def _detect_python_version(root: Path) -> str:
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
            req = data.get("project", {}).get("requires-python")
            if isinstance(req, str) and req.strip():
                return req.strip()
        except (OSError, tomllib.TOMLDecodeError):
            pass

    python_version_file = root / ".python-version"
    if python_version_file.is_file():
        try:
            content = python_version_file.read_text(encoding="utf-8").strip()
            if content:
                return content
        except OSError:
            pass

    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def _detect_test_commands(root: Path) -> list[str]:
    commands: list[str] = []
    has_uv = (root / "uv.lock").is_file()
    prefix = "uv run " if has_uv else ""

    pyproject_text = ""
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            pyproject_text = pyproject.read_text(encoding="utf-8")
        except OSError:
            pyproject_text = ""

    has_pytest = (
        (root / "pytest.ini").is_file()
        or (root / "tests").is_dir()
        or "pytest" in pyproject_text
    )
    if has_pytest:
        commands.append(f"{prefix}pytest")
    elif (root / "test").is_dir():
        commands.append("python -m unittest discover")

    if "ruff" in pyproject_text or (root / "ruff.toml").is_file():
        commands.append(f"{prefix}ruff check .")

    return commands or ["pytest"]


def _top_level_entries(root: Path, *, max_entries: int = 30) -> list[str]:
    if not root.is_dir():
        return []
    entries: list[str] = []
    for child in sorted(root.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        if child.name in _SKIP_TOP_LEVEL or child.name.endswith(".egg-info"):
            continue
        suffix = "/" if child.is_dir() else ""
        entries.append(f"{child.name}{suffix}")
        if len(entries) >= max_entries:
            break
    return entries


def load_procedural_memory(repo_root: str | Path, *, max_chars: int = 12_000) -> str:
    """Load AGENTS.md if present, or synthesize a compact repository summary."""
    root = Path(repo_root).resolve()
    agents_md = root / "AGENTS.md"
    if agents_md.is_file():
        try:
            content = agents_md.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            content = ""
        if content:
            if len(content) > max_chars:
                content = (
                    content[:max_chars].rstrip()
                    + f"\n... [truncated AGENTS.md at {max_chars} chars]"
                )
            return f"[Repository Procedural Memory (AGENTS.md)]\n{content}"

    py_version = _detect_python_version(root)
    top_level = _top_level_entries(root)
    test_cmds = _detect_test_commands(root)

    structure_line = ", ".join(top_level) if top_level else "(empty directory)"
    commands_line = " ; ".join(test_cmds)
    summary = (
        "[Repository Procedural Memory (Auto-generated)]\n"
        f"- Python: {py_version}\n"
        f"- Top-level structure: {structure_line}\n"
        f"- Verification commands: {commands_line}"
    )
    return summary
