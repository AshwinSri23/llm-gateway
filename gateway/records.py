"""Request records: one JSON line per request, one file per UTC day, pruned after keep_days. Local only (prompts can
hold personal data)."""
from __future__ import annotations

import datetime as dt
import json
from collections import deque
from pathlib import Path


class Records:
    def __init__(self, directory: Path, keep_days: int) -> None:
        self.dir = Path(directory)
        self.keep_days = keep_days
        self.dir.mkdir(parents=True, exist_ok=True)
        self._day: dt.date | None = None

    def _path(self, day: dt.date) -> Path:
        return self.dir / f"{day.isoformat()}.jsonl"

    def write(self, record: dict) -> None:
        today = dt.datetime.now(dt.UTC).date()
        if today != self._day:
            self._day = today
            self.prune(today)
        with self._path(today).open("a") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")

    def prune(self, today: dt.date) -> None:
        cutoff = today - dt.timedelta(days=self.keep_days)
        for p in self.dir.glob("*.jsonl"):
            try:
                if dt.date.fromisoformat(p.stem) < cutoff:
                    p.unlink()
            except ValueError:
                continue                     # not one of ours

    def last(self, n: int) -> list[dict]:
        files = sorted(self.dir.glob("*.jsonl"))
        out: deque[dict] = deque(maxlen=n)
        for p in files[-2:]:                 # today and yesterday are enough for "recent"
            with p.open() as f:
                for line in f:
                    if line.strip():
                        out.append(json.loads(line))
        return list(out)
