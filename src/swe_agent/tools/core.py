"""Core SWE-agent tools: AST repo map, smart read, search/replace, and sandboxed bash."""

from __future__ import annotations

import os
import posixpath
from pathlib import Path
from typing import Any

import tree_sitter
import tree_sitter_python
from pydantic import BaseModel, Field, model_validator

from swe_agent.llm.client import ToolDefinition
from swe_agent.sandbox.docker_env import DockerSandbox, SandboxError
from swe_agent.tools.guardrails import check_bash_command, validate_workspace_path

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
        "build",
        "dist",
        ".eggs",
    }
)

_PY_LANGUAGE = tree_sitter.Language(tree_sitter_python.language())


class AstRepoMapArgs(BaseModel):
    """Arguments for ast_repo_map."""

    root_path: str = Field(
        default=".",
        description="Relative directory or file path inside /workspace to map.",
    )


class SmartReadFileArgs(BaseModel):
    """Arguments for smart_read_file."""

    path: str = Field(description="Path to the file inside /workspace or /tmp/logs.")
    start_line: int = Field(ge=1, description="1-based inclusive start line number.")
    end_line: int = Field(ge=1, description="1-based inclusive end line number.")

    @model_validator(mode="after")
    def _validate_range(self) -> SmartReadFileArgs:
        if self.end_line < self.start_line:
            raise ValueError("end_line must be greater than or equal to start_line")
        return self


class ApplySearchReplaceArgs(BaseModel):
    """Arguments for apply_search_replace."""

    path: str = Field(description="Path to the target file inside /workspace.")
    search_block: str = Field(
        min_length=1,
        description="Exact multi-line text block to find (must match exactly once).",
    )
    replace_block: str = Field(description="Replacement text block.")


class RunBashArgs(BaseModel):
    """Arguments for run_bash."""

    command: str = Field(min_length=1, description="Shell command to execute inside the sandbox.")
    timeout: int = Field(default=60, ge=1, le=300, description="Execution timeout in seconds.")


def _iter_python_files(target: Path) -> list[Path]:
    """Return sorted Python files under target, skipping virtualenv and cache dirs."""
    if target.is_file():
        return [target] if target.suffix == ".py" else []

    py_files: list[Path] = []
    for root, dirs, files in os.walk(target):
        dirs[:] = sorted(
            d for d in dirs if d not in _SKIP_DIRS and not d.endswith(".egg-info")
        )
        for filename in sorted(files):
            if filename.endswith(".py"):
                py_files.append(Path(root) / filename)
    py_files.sort()
    return py_files


def _decode_slice(source_bytes: bytes, start_byte: int, end_byte: int) -> str:
    return source_bytes[start_byte:end_byte].decode("utf-8", errors="replace").strip()


def _format_signature_header(
    source_bytes: bytes,
    node: tree_sitter.Node,
    decorators: list[str],
) -> str:
    body = node.child_by_field_name("body")
    end_byte = body.start_byte if body is not None else node.end_byte
    header = " ".join(_decode_slice(source_bytes, node.start_byte, end_byte).split())
    start_line = node.start_point.row + 1
    end_line = node.end_point.row + 1
    prefix = f"{' '.join(decorators)} " if decorators else ""
    return f"{prefix}{header} [L{start_line}-L{end_line}]"


def _extract_python_outline(source_bytes: bytes, parser: tree_sitter.Parser) -> list[str]:
    """Extract imports, class signatures, and function/method signatures without bodies."""
    tree = parser.parse(source_bytes)
    lines: list[str] = []

    def _handle_definition(
        node: tree_sitter.Node,
        indent: str,
        decorators: list[str],
    ) -> None:
        if node.type == "function_definition":
            lines.append(f"{indent}{_format_signature_header(source_bytes, node, decorators)}")
            return

        if node.type == "class_definition":
            lines.append(f"{indent}{_format_signature_header(source_bytes, node, decorators)}")
            body = node.child_by_field_name("body")
            if body is None:
                return
            for member in body.children:
                if member.type == "decorated_definition":
                    sub_decs = [
                        _decode_slice(source_bytes, child.start_byte, child.end_byte)
                        for child in member.children
                        if child.type == "decorator"
                    ]
                    for child in member.children:
                        if child.type in ("function_definition", "class_definition"):
                            _handle_definition(child, indent + "  ", sub_decs)
                elif member.type in ("function_definition", "class_definition"):
                    _handle_definition(member, indent + "  ", [])

    for child in tree.root_node.children:
        if child.type in (
            "import_statement",
            "import_from_statement",
            "future_import_statement",
        ):
            stmt = " ".join(_decode_slice(source_bytes, child.start_byte, child.end_byte).split())
            lines.append(f"  {stmt}")
        elif child.type == "decorated_definition":
            decorators = [
                _decode_slice(source_bytes, sub.start_byte, sub.end_byte)
                for sub in child.children
                if sub.type == "decorator"
            ]
            for sub in child.children:
                if sub.type in ("function_definition", "class_definition"):
                    _handle_definition(sub, "  ", decorators)
        elif child.type in ("function_definition", "class_definition"):
            _handle_definition(child, "  ", [])

    return lines


def build_ast_repo_map(repo_root: Path, root_path: str = ".") -> str:
    """Build a compact AST map of Python modules (imports, classes, function signatures)."""
    resolved_root = repo_root.resolve()
    decision = validate_workspace_path(root_path, allow_tmp_logs=False)
    if not decision.allowed:
        return decision.reason or f"Invalid root_path: {root_path}"

    rel_target = _to_relative_workspace_path(root_path)
    target = (resolved_root / rel_target).resolve()
    if target != resolved_root and resolved_root not in target.parents:
        return f"Error: root_path '{root_path}' escapes the repository root."
    if not target.exists():
        return f"Error: path '{root_path}' does not exist."

    py_files = _iter_python_files(target)
    if not py_files:
        return f"No Python files found under '{root_path}'."

    parser = tree_sitter.Parser(_PY_LANGUAGE)
    sections: list[str] = []
    for py_file in py_files:
        rel_posix = py_file.relative_to(resolved_root).as_posix()
        try:
            source_bytes = py_file.read_bytes()
        except OSError as exc:
            sections.append(f"{rel_posix}: <read error: {exc}>")
            continue

        outline = _extract_python_outline(source_bytes, parser)
        if outline:
            sections.append(f"{rel_posix}\n" + "\n".join(outline))
        else:
            sections.append(f"{rel_posix} (empty)")

    return "\n\n".join(sections)


def offload_tool_output(
    full_output: str,
    *,
    log_path: str,
    char_limit: int,
    head_lines: int = 25,
    tail_lines: int = 25,
) -> str:
    """Compact oversized command output while referencing the full saved log path."""
    if len(full_output) <= char_limit:
        return full_output

    lines = full_output.splitlines()
    if len(lines) > head_lines + tail_lines:
        head = "\n".join(lines[:head_lines])
        tail = "\n".join(lines[-tail_lines:])
        max_section_chars = max(char_limit, 400)
        if len(head) + len(tail) <= max_section_chars * 2:
            truncated_chars = max(0, len(full_output) - len(head) - len(tail))
            marker = f"... [truncated {truncated_chars} chars, full log saved to {log_path}] ..."
            return f"{head}\n{marker}\n{tail}"

    half = max(100, char_limit // 2)
    head_slice = full_output[:half]
    tail_slice = full_output[-half:]
    truncated_chars = max(0, len(full_output) - len(head_slice) - len(tail_slice))
    marker = f"... [truncated {truncated_chars} chars, full log saved to {log_path}] ..."
    return f"{head_slice}\n{marker}\n{tail_slice}"


def _to_relative_workspace_path(path: str) -> str:
    cleaned = path.strip().replace("\\", "/")
    if cleaned.startswith("/"):
        normalized = posixpath.normpath(cleaned)
        if normalized == "/workspace":
            return "."
        if normalized.startswith("/workspace/"):
            return normalized[len("/workspace/") :]
        return normalized
    normalized = posixpath.normpath(posixpath.join("/workspace", cleaned))
    if normalized == "/workspace":
        return "."
    return normalized[len("/workspace/") :]


class CoreToolkit:
    """Suite of 4 core SWE-agent tools bound to a repository and optional DockerSandbox."""

    def __init__(
        self,
        repo_root: str | Path,
        *,
        sandbox: DockerSandbox | None = None,
        offload_char_limit: int = 2_000,
        max_read_lines: int = 250,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.sandbox = sandbox
        self.offload_char_limit = offload_char_limit
        self.max_read_lines = max_read_lines
        self._step_counter = 0

    def _next_step(self) -> int:
        self._step_counter += 1
        return self._step_counter

    def _resolve_host_path(self, path: str) -> Path:
        rel_path = _to_relative_workspace_path(path)
        candidate = (self.repo_root / rel_path).resolve()
        if candidate != self.repo_root and self.repo_root not in candidate.parents:
            raise SandboxError(f"Path '{path}' escapes repository root.")
        return candidate

    def ast_repo_map(self, args: AstRepoMapArgs) -> str:
        """Return an AST summary map of Python files without function bodies."""
        return build_ast_repo_map(self.repo_root, args.root_path)

    def smart_read_file(self, args: SmartReadFileArgs) -> str:
        """Read an explicit inclusive line range with line numbers on the left."""
        allow_logs = self.sandbox is not None
        decision = validate_workspace_path(args.path, allow_tmp_logs=allow_logs)
        if not decision.allowed:
            return decision.reason or f"Blocked path: {args.path}"

        requested_lines = args.end_line - args.start_line + 1
        if requested_lines > self.max_read_lines:
            return (
                f"Error: requested {requested_lines} lines ({args.start_line}-{args.end_line}), "
                f"which exceeds the per-read limit of {self.max_read_lines} lines. "
                "Narrow your start_line/end_line range."
            )

        normalized_input = posixpath.normpath(args.path.strip().replace("\\", "/"))
        if normalized_input == "/tmp/logs" or normalized_input.startswith("/tmp/logs/"):
            if self.sandbox is None:
                return "Error: reading /tmp/logs requires an active DockerSandbox."
            try:
                content = self.sandbox.read_file(normalized_input)
            except FileNotFoundError:
                return f"Error: file '{args.path}' not found in sandbox."
        else:
            host_path = self._resolve_host_path(args.path)
            if not host_path.exists():
                return f"Error: file '{args.path}' does not exist."
            if not host_path.is_file():
                return f"Error: '{args.path}' is not a regular file."
            content = host_path.read_text(encoding="utf-8", errors="replace")

        lines = content.splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            return f"[{args.path}: empty file (0 lines)]"

        if args.start_line > total_lines:
            return (
                f"Error: start_line {args.start_line} exceeds file length "
                f"({total_lines} lines) for '{args.path}'."
            )

        actual_end = min(args.end_line, total_lines)
        width = len(str(actual_end))
        formatted = [
            f"{line_no:>{width}} | {lines[line_no - 1]}"
            for line_no in range(args.start_line, actual_end + 1)
        ]
        header = f"[{args.path}: lines {args.start_line}-{actual_end} of {total_lines}]"
        return header + "\n" + "\n".join(formatted)

    def apply_search_replace(self, args: ApplySearchReplaceArgs) -> str:
        """Apply an exact search/replace patch only if search_block matches once."""
        decision = validate_workspace_path(args.path, allow_tmp_logs=False)
        if not decision.allowed:
            return decision.reason or f"Blocked path: {args.path}"

        host_path = self._resolve_host_path(args.path)
        if not host_path.exists():
            return f"Error: file '{args.path}' does not exist."
        if not host_path.is_file():
            return f"Error: '{args.path}' is not a regular file."

        original = host_path.read_text(encoding="utf-8", errors="replace")
        occurrences = original.count(args.search_block)

        if occurrences == 0:
            return (
                f"Error: search_block was not found in '{args.path}' (0 matches). "
                "File was NOT modified. Hint: call smart_read_file to verify exact "
                "indentation, whitespace, and line contents before retrying."
            )

        if occurrences > 1:
            match_lines: list[int] = []
            offset = 0
            while True:
                idx = original.find(args.search_block, offset)
                if idx == -1:
                    break
                match_lines.append(original.count("\n", 0, idx) + 1)
                offset = idx + len(args.search_block)
            return (
                f"Error: search_block matched {occurrences} times in '{args.path}' "
                f"(at lines {match_lines}). File was NOT modified. Hint: include more "
                "surrounding context lines so search_block uniquely matches once."
            )

        updated = original.replace(args.search_block, args.replace_block, 1)
        host_path.write_text(updated, encoding="utf-8")
        old_lines = len(args.search_block.splitlines())
        new_lines = len(args.replace_block.splitlines())
        return (
            f"Successfully patched '{args.path}' "
            f"(replaced 1 occurrence: {old_lines} lines -> {new_lines} lines)."
        )

    def run_bash(self, args: RunBashArgs, *, step_num: int | None = None) -> str:
        """Run a guardrailed bash command inside DockerSandbox with log offloading."""
        decision = check_bash_command(args.command)
        if not decision.allowed:
            return decision.reason or "Command blocked by guardrails."

        if self.sandbox is None:
            raise SandboxError("DockerSandbox is required to execute run_bash.")

        result = self.sandbox.exec_command(args.command, timeout=args.timeout)
        step = step_num if step_num is not None else self._next_step()

        header = f"[exit_code: {result.exit_code}]"
        if result.timed_out:
            header += " [timed_out: true]"

        combined = result.combined_output
        if not combined:
            return header

        if len(combined) > self.offload_char_limit:
            log_path = f"/tmp/logs/step_{step}.log"
            self.sandbox.write_file(log_path, combined)
            compacted = offload_tool_output(
                combined,
                log_path=log_path,
                char_limit=self.offload_char_limit,
            )
            return f"{header}\n{compacted}"

        return f"{header}\n{combined}"

    def get_tool_definitions(self, *, strict: bool = False) -> list[ToolDefinition]:
        """Return OpenAI-compatible ToolDefinition schemas for all 4 core tools."""
        return [
            ToolDefinition(
                name="ast_repo_map",
                description=(
                    "Inspect Python repository structure: file paths, imports, classes, "
                    "and function/method signatures without bodies."
                ),
                args_model=AstRepoMapArgs,
                strict=strict,
            ),
            ToolDefinition(
                name="smart_read_file",
                description="Read an explicit inclusive line range of a file with line numbers.",
                args_model=SmartReadFileArgs,
                strict=strict,
            ),
            ToolDefinition(
                name="apply_search_replace",
                description=(
                    "Apply an exact search-and-replace edit to a file. "
                    "The search_block must match uniquely (exactly once)."
                ),
                args_model=ApplySearchReplaceArgs,
                strict=strict,
            ),
            ToolDefinition(
                name="run_bash",
                description=(
                    "Execute a shell command inside the isolated Docker sandbox (/workspace)."
                ),
                args_model=RunBashArgs,
                strict=strict,
            ),
        ]

    def execute(
        self,
        tool_name: str,
        args: BaseModel | dict[str, Any],
        *,
        step_num: int | None = None,
    ) -> str:
        """Dispatch a validated tool call to the corresponding tool implementation."""
        if tool_name == "ast_repo_map":
            parsed = (
                args
                if isinstance(args, AstRepoMapArgs)
                else AstRepoMapArgs.model_validate(args)
            )
            return self.ast_repo_map(parsed)

        if tool_name == "smart_read_file":
            parsed = (
                args
                if isinstance(args, SmartReadFileArgs)
                else SmartReadFileArgs.model_validate(args)
            )
            return self.smart_read_file(parsed)

        if tool_name == "apply_search_replace":
            parsed = (
                args
                if isinstance(args, ApplySearchReplaceArgs)
                else ApplySearchReplaceArgs.model_validate(args)
            )
            return self.apply_search_replace(parsed)

        if tool_name == "run_bash":
            parsed = (
                args if isinstance(args, RunBashArgs) else RunBashArgs.model_validate(args)
            )
            return self.run_bash(parsed, step_num=step_num)

        raise ValueError(f"Unknown core tool: {tool_name}")
