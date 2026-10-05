"""Backend health: poll each backend's /models. A backend is ready only when its model is listed: a model server's
HTTP port comes up before the model is loaded (OVMS answers 200 with an empty list while loading). Down after
`fail_after` failed polls, up after `ok_after` good ones, so one slow poll does not flap the state. A restart or
model swap simply shows up as down, then up."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

import aiohttp

from .config import Backend
from .metrics import Metrics


@dataclass
class State:
    up: bool | None = None          # None until the first poll
    fails: int = 0
    oks: int = 0


class Health:
    def __init__(self, backends: dict[str, Backend], metrics: Metrics, interval: float = 2.0,
                 fail_after: int = 2, ok_after: int = 3) -> None:
        self.backends = backends
        self.metrics = metrics
        self.interval, self.fail_after, self.ok_after = interval, fail_after, ok_after
        self.state = {n: State() for n in backends}
        self._up = {n: asyncio.Event() for n in backends}

    def set_backends(self, backends: dict[str, Backend]) -> None:
        """Config reload: keep the state of backends that still exist, start new ones unknown."""
        self.backends = backends
        self.state = {n: self.state.get(n, State()) for n in backends}
        self._up = {n: self._up.get(n, asyncio.Event()) for n in backends}

    def is_up(self, name: str) -> bool:
        return self.state[name].up is not False      # unknown counts as up: never refuse before the first poll

    def observe(self, name: str, ok: bool) -> None:
        s = self.state.get(name)
        if s is None:                                  # removed by a reload while its poll was in flight
            return
        if ok:
            s.oks, s.fails = s.oks + 1, 0
            if s.up is None or (not s.up and s.oks >= self.ok_after):
                s.up = True
        else:
            s.fails, s.oks = s.fails + 1, 0
            if s.up is None or (s.up and s.fails >= self.fail_after):
                s.up = False
        self.metrics.backend_up.labels(name).set(1 if s.up else 0)
        (self._up[name].set if s.up else self._up[name].clear)()

    def mark_failed(self, name: str) -> None:
        """A request could not connect: treat as down now instead of waiting for the next polls."""
        s = self.state[name]
        s.up, s.fails, s.oks = False, self.fail_after, 0
        self._up[name].clear()
        self.metrics.backend_up.labels(name).set(0)

    async def wait_up(self, name: str, timeout: float) -> bool:
        if self.is_up(name):
            return True
        try:
            await asyncio.wait_for(self._up[name].wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def poll_once(self, session: aiohttp.ClientSession) -> None:
        backends = dict(self.backends)                 # a reload may swap the dict while we poll
        async def one(b: Backend) -> None:
            headers = {"Authorization": f"Bearer {b.api_key}"} if b.api_key else {}
            try:
                async with session.get(f"{b.url}/models", headers=headers,
                                       timeout=aiohttp.ClientTimeout(total=3)) as r:
                    ids = {m.get("id") for m in (await r.json(content_type=None)).get("data") or []} \
                        if r.status == 200 else set()
                    self.observe(b.name, b.model in ids)
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, AttributeError):
                self.observe(b.name, False)
        await asyncio.gather(*(one(b) for b in backends.values()))

    async def run(self, session: aiohttp.ClientSession) -> None:
        while True:
            await self.poll_once(session)
            await asyncio.sleep(self.interval)

    def snapshot(self) -> dict[str, str]:
        return {n: {None: "unknown", True: "up", False: "down"}[s.up] for n, s in self.state.items()}
