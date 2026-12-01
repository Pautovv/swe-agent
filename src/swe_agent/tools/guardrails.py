"""Deterministic safety guardrails and tool risk classification."""

from __future__ import annotations

import posixpath
import re
from enum import StrEnum

from pydantic import BaseModel


class ToolRiskLevel(StrEnum):
    """Execution risk classification for agent tools."""

    READ_ONLY = "read_only"
    MUTATING = "mutating"
    DESTRUCTIVE = "destructive"


TOOL_CLASSIFICATION: dict[str, ToolRiskLevel] = {
    "ast_repo_map": ToolRiskLevel.READ_ONLY,
    "smart_read_file": ToolRiskLevel.READ_ONLY,
    "grep_search": ToolRiskLevel.READ_ONLY,
    "git_read_only": ToolRiskLevel.READ_ONLY,
    "manage_todo": ToolRiskLevel.READ_ONLY,
    "finish_task": ToolRiskLevel.READ_ONLY,
    "spawn_subagent": ToolRiskLevel.READ_ONLY,
    "activate_mcp_server": ToolRiskLevel.READ_ONLY,
    "call_mcp_tool": ToolRiskLevel.READ_ONLY,
    "apply_search_replace": ToolRiskLevel.MUTATING,
    "run_bash": ToolRiskLevel.DESTRUCTIVE,
}


def get_tool_risk_level(tool_name: str) -> ToolRiskLevel:
    """Return the risk level for a tool (unknown tools default to DESTRUCTIVE)."""
    return TOOL_CLASSIFICATION.get(tool_name, ToolRiskLevel.DESTRUCTIVE)


def is_read_only_tool(tool_name: str) -> bool:
    """Return True if the tool only reads workspace state."""
    return get_tool_risk_level(tool_name) == ToolRiskLevel.READ_ONLY


def requires_confirmation(tool_name: str, *, hitl_enabled: bool = True) -> bool:
    """Return True when HITL is enabled and the tool is mutating or destructive."""
    if not hitl_enabled:
        return False
    return get_tool_risk_level(tool_name) != ToolRiskLevel.READ_ONLY


class GuardrailDecision(BaseModel):
    """Result of evaluating a path or bash command against safety rules."""

    allowed: bool
    reason: str | None = None
    matched_rule: str | None = None


_ALLOWED_ENV_TEMPLATE_RE = re.compile(r"^\.env\.(?:example|sample|template)$")
_DOTENV_BASENAME_RE = re.compile(r"^\.env(?:\..+)?$")


def validate_workspace_path(
    path: str,
    *,
    allow_tmp_logs: bool = False,
) -> GuardrailDecision:
    """Validate that a file path stays inside /workspace (or /tmp/logs) and avoids .env."""
    raw = path.strip()
    if not raw:
        return GuardrailDecision(
            allowed=False,
            matched_rule="empty_path",
            reason="Path must not be empty.",
        )

    if "\\" in raw:
        raw = raw.replace("\\", "/")

    # Reject raw traversal segments before normalization if they try to escape /workspace.
    if raw.startswith("/"):
        normalized = posixpath.normpath(raw)
    else:
        normalized = posixpath.normpath(posixpath.join("/workspace", raw))

    in_workspace = normalized == "/workspace" or normalized.startswith("/workspace/")
    in_tmp_logs = allow_tmp_logs and (
        normalized == "/tmp/logs" or normalized.startswith("/tmp/logs/")
    )
    if not (in_workspace or in_tmp_logs):
        return GuardrailDecision(
            allowed=False,
            matched_rule="workspace_escape",
            reason=(
                f"Blocked path '{path}': resolved path '{normalized}' is outside /workspace"
                + (" and /tmp/logs." if allow_tmp_logs else ".")
            ),
        )

    basename = posixpath.basename(normalized)
    if _DOTENV_BASENAME_RE.match(basename) and not _ALLOWED_ENV_TEMPLATE_RE.match(basename):
        return GuardrailDecision(
            allowed=False,
            matched_rule="sensitive_env_access",
            reason=f"Blocked path '{path}': direct access to secret '.env' files is prohibited.",
        )

    return GuardrailDecision(allowed=True)


_BASH_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "destructive_rm",
        re.compile(
            r"(?:^|[;&|()\s])rm\s+(?=[^\n]*-(?:[a-zA-Z]*[rf][a-zA-Z]*|-recursive|-force))"
            r"[^\n]*(?:\s+/+(?:\*|\s|$|[;&|])|\s+~/?(?:\s|$|[;&|])|\s+\$HOME/?(?:\s|$|[;&|])"
            r"|\s+/workspace/?(?:\*|\s|$|[;&|]))",
            re.IGNORECASE,
        ),
        "Destructive recursive/forced deletion targeting root, home, or /workspace root.",
    ),
    (
        "system_destructive",
        re.compile(
            r"(?:^|[;&|()\s])(?:mkfs(?:\.[a-z0-9]+)?|dd\s+if=|shutdown|reboot|poweroff|halt)"
            r"(?:\s|$|[;&|])|:\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;?\s*:"
            r"|chmod\s+-R\s+777\s+/(?:\s|$)",
            re.IGNORECASE,
        ),
        "Destructive system, disk, or fork-bomb command is prohibited.",
    ),
    (
        "privilege_escalation",
        re.compile(
            r"(?:^|[;&|()\s])(?:sudo|su|docker|podman|mount|umount|chroot|nsenter|unshare|iptables)"
            r"(?:\s|$|[;&|])",
            re.IGNORECASE,
        ),
        "Privilege escalation and container/host management commands are prohibited.",
    ),
    (
        "network_command",
        re.compile(
            r"(?:^|[;&|()\s])(?:curl|wget|nc|netcat|ncat|ssh|scp|sftp|ftp|telnet|rsync)"
            r"(?:\s|$|[;&|])",
            re.IGNORECASE,
        ),
        "Outbound network CLI tools are prohibited in the offline sandbox.",
    ),
    (
        "sensitive_env_access",
        re.compile(
            r"(?:^|[\s/'\"=])\.env"
            r"(?:\.(?!example\b|sample\b|template\b)[A-Za-z0-9_.-]+|(?![A-Za-z0-9_.-]))"
            r"|(?:^|[;&|()\s])(?:printenv|env)(?:\s|$|[;&|])"
            r"|/proc/(?:self|\d+)/environ\b",
            re.IGNORECASE,
        ),
        "Reading .env secret files or process environment dumps is prohibited.",
    ),
    (
        "workspace_escape",
        re.compile(
            r"(?:^|[\s\"'=;/])\.\.(?:$|[\s\"'/;])"
            r"|(?:^|[;&|()\s])cd\s+(?:/(?!(?:workspace|tmp/logs)\b)|~|-)(?:[^\s;&|]*)"
            r"|(?:^|[\s\"'=:])/(?:etc|root|home|var|proc|sys|boot)(?:/|$|\s|[\"'])",
            re.IGNORECASE,
        ),
        "Escaping /workspace via '..', 'cd', or accessing host/system directories is prohibited.",
    ),
)


def check_bash_command(command: str) -> GuardrailDecision:
    """Inspect a bash command before sending it to DockerSandbox."""
    if not command or not command.strip():
        return GuardrailDecision(
            allowed=False,
            matched_rule="empty_command",
            reason="Blocked empty bash command.",
        )

    for rule_name, pattern, reason in _BASH_RULES:
        if pattern.search(command):
            return GuardrailDecision(
                allowed=False,
                matched_rule=rule_name,
                reason=f"Blocked by guardrail ({rule_name}): {reason}",
            )

    return GuardrailDecision(allowed=True)
