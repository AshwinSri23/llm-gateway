"""Keep the model server's warm-up set current, automatically, from live traffic.

The server pre-loads saved prompt prefixes into its cache at start and daily (the warm-up). A saved prefix goes stale
as soon as the client's stable prompt changes (a new skill, a toolset change, an upgrade), and then the warm-up
silently does nothing. The gateway sees every request and already splits each prompt into its stable part and its
volatile tail, so it saves the stable part (system text + tool schemas) whenever a client's fingerprint is new.

Only the stable part is written: memory notes, user profile and date live in the volatile tail and never reach disk
here. Files are private to the gateway's user. The newest `keep_per_client` prefixes per client are kept.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

TOUCH_AFTER_S = 3600     # refresh a file's age at most hourly when its prefix is seen again (recency for pruning)


class WarmupStore:
    def __init__(self, directory: Path, keep_per_client: int = 3) -> None:
        self.dir = Path(directory)
        self.keep = keep_per_client
        self.dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)

    @staticmethod
    def fingerprint(stable_system: str, tools: list) -> str:
        blob = json.dumps({"system": stable_system, "tools": tools}, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def observe(self, client: str, stable_system: str, tools: list) -> str | None:
        """Save this client's stable prefix if it is new. Returns the file name when one was written."""
        path = self.dir / f"{client}-{self.fingerprint(stable_system, tools)}.json"
        if path.exists():
            if time.time() - path.stat().st_mtime > TOUCH_AFTER_S:
                path.touch()
            return None
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"messages": [{"role": "system", "content": stable_system}], "tools": tools}, f)
        os.replace(tmp, path)                          # atomic: the warm-up never reads a half-written file
        self._prune(client)
        return path.name

    def _prune(self, client: str) -> None:
        files = sorted(self.dir.glob(f"{client}-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[self.keep:]:
            old.unlink(missing_ok=True)
