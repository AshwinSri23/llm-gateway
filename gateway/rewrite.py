"""Cache-aware prompt layout.

Local chat templates (Qwen, Gemma, ...) render the first system message BEFORE the tool schemas. Agents put
per-session text (memory, user profile, date) at the end of that system message, so any change to it forces the
server to re-read every tool schema after it. Moving that volatile tail into a second system message placed after the
tools keeps system text + tools a byte-identical prefix, which the server's prefix cache reuses.
"""
from __future__ import annotations

from .config import RewriteProfile


def split_volatile(system: str, profile: RewriteProfile) -> tuple[str, str] | None:
    """(stable, volatile) split at the earliest volatile marker, or None if no marker matches."""
    starts = [m.start() for p in profile.volatile_tail if (m := p.search(system))]
    if not starts:
        return None
    cut = min(starts)
    stable, volatile = system[:cut].rstrip(), system[cut:].strip()
    if not stable or not volatile:
        return None
    return stable, volatile


def apply(body: dict, profile: RewriteProfile) -> dict | None:
    """Rewrite the request in place. Returns a summary of what moved, or None if the request was left unchanged.
    Only applies when there are tools (otherwise the order already puts system text first and nothing follows it)
    and the first message is a plain-text system message."""
    messages = body.get("messages")
    if not body.get("tools") or not messages or not isinstance(messages, list):
        return None
    first = messages[0]
    if not isinstance(first, dict) or first.get("role") != "system" or not isinstance(first.get("content"), str):
        return None
    parts = split_volatile(first["content"], profile)
    if parts is None:
        return None
    stable, volatile = parts
    body["messages"] = [dict(first, content=stable), {"role": "system", "content": volatile}, *messages[1:]]
    return {"profile": profile.name, "moved_chars": len(volatile), "kept_chars": len(stable)}
