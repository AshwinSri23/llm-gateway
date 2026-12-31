"""Watch a response as it streams through, without changing a byte: time to first token and the usage report."""
from __future__ import annotations

import json
import time


class StreamObserver:
    """Feed it the raw chunks in order. Works for SSE (stream=true) and for a plain JSON body."""

    def __init__(self, streaming: bool) -> None:
        self.streaming = streaming
        self.first_token_at: float | None = None
        self.usage: dict = {}
        self.done = False                  # saw the end of the stream ([DONE]); the answer is complete
        self.answered = False              # the client got something: text, reasoning, a tool call
        self._buf = b""
        self._body = bytearray()

    def feed(self, chunk: bytes) -> None:
        if not self.streaming:
            self._body += chunk
            return
        self._buf += chunk
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            self._line(line.strip())

    def _line(self, line: bytes) -> None:
        if not line.startswith(b"data:"):
            return
        payload = line[5:].strip()
        if payload == b"[DONE]":
            self.done = True
            return
        if not payload:
            return
        try:
            d = json.loads(payload)
        except ValueError:
            return
        self.usage = d.get("usage") or self.usage
        self._look_for_answer(d, "delta")
        if self.first_token_at is None:
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                    self.first_token_at = time.monotonic()
                    break

    def _look_for_answer(self, d: dict, part: str) -> None:
        self.answered = self.answered or any(v for ch in d.get("choices") or [] for k, v in (ch.get(part) or {}).items()
                                             if k != "role")

    @property
    def empty(self) -> bool:
        """The model generated tokens but none reached the client, e.g. the server dropped a tool call it couldn't parse."""
        return not self.answered and bool(self.usage.get("completion_tokens"))

    def finish(self) -> None:
        if self.streaming:
            if self._buf.strip():
                self._line(self._buf.strip())
            return
        try:
            d = json.loads(bytes(self._body))
            self.usage = d.get("usage") or {}
            self._look_for_answer(d, "message")
        except ValueError:
            self.usage = {}
