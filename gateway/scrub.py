"""Turn a recorded request into a fixture that is safe to commit.

Request records hold real prompts (memory notes, messages, tool results). They never leave this machine. A test or an
eval case needs the *shape* of a request, not its words, so the scrubber keeps structure and size and replaces content:

  - message text becomes filler with the same number of words and the same line breaks, so token counts stay close;
  - the same text always becomes the same filler, so a repeated prefix is still a repeated prefix (caching tests rely
    on that), and different texts stay different;
  - the system prompt keeps its stable head (agent instructions, skills index) and the volatile tail the rewrite
    profile finds (memory, user profile, date) becomes filler;
  - tool schemas are kept, because tool-selection checks and the prompt's size depend on them;
  - everything that is kept still goes through pattern redaction (emails, URLs, IPs, home paths, tokens, long ids,
    phone numbers);
  - a local deny-list (names, handles, employers; never committed) makes the scrubber refuse to write anything that
    still contains one.

Limits: patterns miss what they don't know, and a tool schema can carry personal names. Read the output before
committing it.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field

from .config import RewriteProfile
from .rewrite import split_volatile

# Order matters: URLs first (they contain things the later patterns would otherwise cut up).
PATTERNS: tuple[tuple[str, re.Pattern, str], ...] = (
    ("url", re.compile(r"https?://[^\s)\]>\"'`]+"), "https://example.invalid/path"),
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "user@example.invalid"),
    ("home_path", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+"), "/home/user"),
    ("ipv4", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "192.0.2.1"),
    ("api_key", re.compile(r"\b(?:sk|pk|ghp|gho|xox[abp]|AKIA)[-_A-Za-z0-9]{16,}\b"), "<key>"),
    ("long_token", re.compile(r"\b[A-Za-z0-9+/]{32,}={0,2}(?![A-Za-z0-9+/])"), "<token>"),
    ("long_id", re.compile(r"\b\d{17,20}\b"), "<id>"),                    # Discord/Twitter-style snowflakes
    ("phone", re.compile(r"(?<![\w.])\+?\d{1,3}[\s.-]?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)"), "+1 555 0100"),
)
WORDS = ("alpha", "river", "stone", "market", "signal", "garden", "window", "copper", "lantern", "harbor", "meadow",
         "ember", "orbit", "velvet", "quartz", "canyon", "willow", "mirror", "thunder", "pebble", "anchor", "breeze",
         "castle", "dragon", "falcon", "glacier", "island", "jungle", "kernel", "ladder", "monsoon", "nectar")


class ScrubError(Exception):
    """Something on the deny-list survived scrubbing, so nothing is written."""


@dataclass
class Report:
    redactions: dict[str, int] = field(default_factory=dict)
    filled_words: int = 0

    def count(self, kind: str, n: int) -> None:
        if n:
            self.redactions[kind] = self.redactions.get(kind, 0) + n


def redact(text: str, report: Report | None = None) -> str:
    for kind, pattern, replacement in PATTERNS:
        text, n = pattern.subn(replacement, text)
        if report:
            report.count(kind, n)
    return text


def filler(text: str, report: Report | None = None) -> str:
    """Same words-and-whitespace layout, different words; a pure function of the text."""
    digest = hashlib.sha256(text.encode()).digest()
    out, i = [], 0
    for piece in re.split(r"(\s+)", text):
        if not piece or piece.isspace():
            out.append(piece)
            continue
        word = WORDS[digest[i % len(digest)] % len(WORDS)]
        out.append(word + str(digest[(i + 7) % len(digest)] % 10) if len(piece) > 6 else word)
        i += 1
    if report:
        report.filled_words += i
    return "".join(out)


def _scrub_arguments(arguments: str, report: Report) -> str:
    """Tool-call arguments: keep the JSON keys (they are the tool's schema) and replace string values."""
    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return filler(x, report) if isinstance(x, str) else x
    try:
        return json.dumps(walk(json.loads(arguments)))
    except (json.JSONDecodeError, TypeError):
        return filler(str(arguments), report)


def _scrub_content(content, report: Report):
    if isinstance(content, str):
        return filler(content, report)
    if isinstance(content, list):          # multi-part content: keep text parts as filler, drop anything else
        return [{"type": "text", "text": filler(p.get("text", ""), report)} if isinstance(p, dict) and p.get("type") == "text"
                else {"type": "text", "text": "[non-text part removed]"} for p in content]
    return content


def _redact_tree(x, report: Report):
    if isinstance(x, str):
        return redact(x, report)
    if isinstance(x, dict):
        return {k: _redact_tree(v, report) for k, v in x.items()}
    if isinstance(x, list):
        return [_redact_tree(v, report) for v in x]
    return x


def scrub_request(body: dict, profile: RewriteProfile | None = None, report: Report | None = None) -> dict:
    """A scrubbed copy of a chat-completions body. The input is not modified."""
    report = report if report is not None else Report()
    out = copy.deepcopy(body)
    ids: dict[str, str] = {}                 # tool_call ids renumbered in order of first appearance
    for n, m in enumerate(out.get("messages", [])):
        if m.get("role") == "system" and isinstance(m.get("content"), str) and n == 0:
            parts = split_volatile(m["content"], profile) if profile else None
            if parts:
                stable, volatile = parts
                m["content"] = redact(stable, report) + "\n\n" + filler(volatile, report)
            else:                              # no tail found: nothing in it can be trusted to be impersonal
                m["content"] = filler(m["content"], report)
            continue
        if "content" in m and m["content"] is not None:
            m["content"] = _scrub_content(m["content"], report)
        for call in m.get("tool_calls") or []:
            call["id"] = ids.setdefault(call.get("id", ""), f"call_{len(ids) + 1}")
            fn = call.get("function", {})
            if "arguments" in fn:
                fn["arguments"] = _scrub_arguments(fn["arguments"], report)
        if m.get("tool_call_id") is not None:
            m["tool_call_id"] = ids.setdefault(m["tool_call_id"], f"call_{len(ids) + 1}")
    if "tools" in out:
        out["tools"] = _redact_tree(out["tools"], report)
    return out


def check_deny_list(scrubbed: dict, deny: list[str]) -> None:
    """Raise if any denied string (case-insensitive) is still in the output."""
    text = json.dumps(scrubbed, ensure_ascii=False).lower()
    hits = sorted({d for d in deny if d.strip() and d.strip().lower() in text})
    if hits:
        raise ScrubError(f"deny-list entries still present after scrubbing: {hits}")


def main() -> None:
    import argparse
    from pathlib import Path

    from .config import load
    ap = argparse.ArgumentParser(description="Scrub one recorded request into a committable fixture (JSON).")
    ap.add_argument("records", help="a records/<day>.jsonl file")
    ap.add_argument("--id", required=True, help="record id to scrub")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="config.yaml", help="to read the rewrite profile that finds the volatile tail")
    ap.add_argument("--profile", default="hermes")
    ap.add_argument("--deny-file", default="~/.config/llm-gateway/deny.txt",
                    help="one string per line (names, handles...); refuse to write if any survives. Keep it out of git.")
    a = ap.parse_args()
    record = next((r for line in Path(a.records).read_text().splitlines() if (r := json.loads(line))["id"] == a.id), None)
    if record is None or not record.get("request"):
        raise SystemExit(f"no record {a.id!r} with a captured request in {a.records}")
    deny_path = Path(a.deny_file).expanduser()
    if not deny_path.exists():
        raise SystemExit(f"{deny_path} not found: create it with the names/handles that must never be committed")
    report = Report()
    scrubbed = scrub_request(record["request"], load(a.config).rewrites.get(a.profile), report)
    check_deny_list(scrubbed, deny_path.read_text().splitlines())
    Path(a.out).write_text(json.dumps(scrubbed, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {a.out}: redactions {report.redactions}, {report.filled_words} words replaced. Read it before committing.")


if __name__ == "__main__":
    main()
