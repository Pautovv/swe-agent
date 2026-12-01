"""Token counting via tiktoken and structured Context Compaction."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

import tiktoken

from swe_agent.config import Settings
from swe_agent.llm.client import LLMClient, UsageStats

_COMPACTION_SYSTEM_PROMPT = (
    "You compress an autonomous coding agent's conversation history into a concise, "
    "high-signal handoff snapshot. Preserve exact file paths, line numbers, symbol names, "
    "applied edits, and exact error messages. Output strictly structured markdown with these "
    "sections:\n"
    "## Goal\n"
    "## Explored Files\n"
    "## Applied Edits\n"
    "## Current Errors\n"
    "## Remaining Steps"
)


@lru_cache(maxsize=1)
def _get_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_text_tokens(text: str) -> int:
    """Count tokens in a text string using cl100k_base."""
    if not text:
        return 0
    return len(_get_encoding().encode(text, disallowed_special=()))


def count_messages_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """Estimate token count for a Chat Completions message sequence."""
    total = 0
    for msg in messages:
        total += 4
        role = msg.get("role")
        if isinstance(role, str):
            total += count_text_tokens(role)

        name = msg.get("name")
        if isinstance(name, str):
            total += count_text_tokens(name)

        content = msg.get("content")
        if isinstance(content, str):
            total += count_text_tokens(content)
        elif content is not None:
            total += count_text_tokens(json.dumps(content, ensure_ascii=False))

        tool_calls = msg.get("tool_calls")
        if tool_calls:
            total += count_text_tokens(json.dumps(tool_calls, ensure_ascii=False))

    return total


def truncate_to_token_budget(text: str, max_tokens: int) -> str:
    """Trim text cleanly to max_tokens if it exceeds the budget."""
    if max_tokens <= 0 or not text:
        return ""
    enc = _get_encoding()
    tokens = enc.encode(text, disallowed_special=())
    if len(tokens) <= max_tokens:
        return text
    suffix = "\n... [truncated to token budget]"
    suffix_tokens = len(enc.encode(suffix, disallowed_special=()))
    keep = max(1, max_tokens - suffix_tokens)
    return enc.decode(tokens[:keep]).rstrip() + suffix


def should_compact(messages: Sequence[Mapping[str, Any]], threshold: int) -> bool:
    """Return True when message history exceeds threshold and has history to compact."""
    return len(messages) > 2 and count_messages_tokens(messages) >= threshold


def format_todo_block(todo_items: Sequence[Mapping[str, Any]]) -> str:
    """Format the current working-memory TODO list for insertion at the tail of context."""
    if not todo_items:
        return ""
    lines = ["[Current Plan / TODO]"]
    for idx, item in enumerate(todo_items, start=1):
        status = item.get("status", "pending")
        content = str(item.get("content", "")).strip()
        lines.append(f"{idx}. [{status}] {content}")
    return "\n".join(lines)


def _serialize_history_for_compaction(messages: Sequence[Mapping[str, Any]]) -> str:
    chunks: list[str] = []
    for idx, msg in enumerate(messages, start=1):
        role = msg.get("role", "unknown")
        name = msg.get("name")
        header = f"[{idx}] {role}" + (f" ({name})" if name else "")
        parts = [header]

        content = msg.get("content")
        if isinstance(content, str) and content:
            parts.append(content)
        elif content is not None:
            parts.append(json.dumps(content, ensure_ascii=False))

        tool_calls = msg.get("tool_calls")
        if tool_calls:
            parts.append("tool_calls: " + json.dumps(tool_calls, ensure_ascii=False))

        chunks.append("\n".join(parts))
    return "\n\n---\n\n".join(chunks)


async def compact_messages(
    messages: Sequence[dict[str, Any]],
    *,
    llm_client: LLMClient,
    settings: Settings,
    todo_items: Sequence[Mapping[str, Any]] = (),
) -> tuple[list[dict[str, Any]], UsageStats]:
    """Summarize messages[1:] with fast_model while preserving messages[0] byte-for-byte."""
    if not messages:
        return [], UsageStats()

    system_msg = dict(messages[0])
    history_to_compact = messages[1:]
    if not history_to_compact:
        return [system_msg], UsageStats()

    transcript = _serialize_history_for_compaction(history_to_compact)
    compaction_prompt_messages = [
        {"role": "system", "content": _COMPACTION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Compress the following agent execution history into the 5 required sections.\n\n"
                f"{transcript}"
            ),
        },
    ]

    response = await llm_client.complete(
        compaction_prompt_messages,
        model=settings.fast_model,
        temperature=0.0,
    )
    snapshot = (response.content or "").strip()
    if not snapshot:
        snapshot = (
            "## Goal\nContinue solving the repository task.\n\n"
            "## Explored Files\n(see prior steps)\n\n"
            "## Applied Edits\n(none recorded)\n\n"
            "## Current Errors\n(none)\n\n"
            "## Remaining Steps\nReview current TODO and proceed."
        )

    parts = [f"[Compacted Context Snapshot]\n{snapshot}"]
    todo_block = format_todo_block(todo_items)
    if todo_block:
        parts.append(todo_block)

    compacted = [
        system_msg,
        {"role": "user", "content": "\n\n".join(parts)},
    ]
    return compacted, response.usage
