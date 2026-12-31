"""Per-backend admission: at most `slots` requests in flight; waiters are served interactive-first, then FIFO.
A request that has started is never cancelled or pre-empted."""
from __future__ import annotations

import asyncio
import contextlib
import heapq
import itertools

RANK = {"interactive": 0, "background": 1}


class QueueFull(Exception):
    pass


class PriorityGate:
    def __init__(self, slots: int, max_queue: int = 20) -> None:
        self.slots, self.max_queue = slots, max_queue
        self.in_flight = 0
        self._waiters: list[tuple[int, int, asyncio.Future]] = []
        self._seq = itertools.count()

    @property
    def waiting(self) -> int:
        return sum(1 for *_, f in self._waiters if not f.done())

    async def acquire(self, priority: str) -> None:
        if self.in_flight < self.slots and not self.waiting:
            self.in_flight += 1
            return
        if self.waiting >= self.max_queue:
            raise QueueFull
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._waiters, (RANK[priority], next(self._seq), fut))
        try:
            await fut                                  # release() hands the slot over by resolving the future
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():     # slot was handed to us just as we were cancelled
                self.release()
            raise

    def release(self) -> None:
        while self._waiters:
            _, _, fut = heapq.heappop(self._waiters)
            if not fut.done():
                fut.set_result(None)                   # slot passes directly; in_flight is unchanged
                return
        self.in_flight -= 1

    @contextlib.asynccontextmanager
    async def slot(self, priority: str):
        await self.acquire(priority)
        try:
            yield
        finally:
            self.release()
