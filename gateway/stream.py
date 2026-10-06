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
        if self.first_token_at is None:
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                    self.first_token_at = time.monotonic()
                    break

    def finish(self) -> None:
        if self.streaming:
            if self._buf.strip():
                self._line(self._buf.strip())
            return
        try:
            self.usage = json.loads(bytes(self._body)).get("usage") or {}
        except ValueError:
            self.usage = {}
