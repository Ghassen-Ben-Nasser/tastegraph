"""Strategy CPU work off the event loop (review SEC-P4-01).

The API runs one asyncio event loop per worker process. Strategy calls (``init_state``,
``select_next``, ``update``, ``recommend``, ``profile``, ``diagnostics``, state decoding and log
replay) are CPU-bound numpy work that can take hundreds of milliseconds on a large session; run
inline they stall every other request of the process, ``/v1/health`` included.

* :class:`ComputePool` runs them on a small dedicated thread pool
  (``TASTEGRAPH_STRATEGY_WORKERS`` threads). At most ``workers + queue`` calls are admitted at
  once; a call beyond that is shed at once with ``503`` + ``Retry-After`` instead of queueing
  without bound. numpy releases the GIL in its kernels and CPython hands the GIL back to the
  loop thread at least every switch interval, so the loop keeps answering while workers compute.
* :class:`SessionLocks` serialises the requests of one session (one ``asyncio.Lock`` per
  session id), so a single hammered session occupies at most one worker and cannot starve the
  others. At most ``max_waiters`` requests may wait for a session's lock; more are answered
  with ``429`` + ``Retry-After`` (the client is sending a burst for one session).

The context of the calling request (request id, session id for the structured logs) is copied
into the worker thread.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from tastegraph_api.problems import ProblemError

__all__ = ["ComputePool", "SessionLocks"]


class ComputePool:
    """A bounded thread pool for strategy calls; sheds with 503 when it is full."""

    def __init__(self, workers: int, queue: int) -> None:
        if workers < 1 or queue < 0:
            raise ValueError("workers must be >= 1 and queue >= 0")
        self.workers = workers
        self.capacity = workers + queue
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="strategy")
        self._admitted = 0
        self.peak = 0
        """Highest number of calls admitted at once (diagnostics / tests)."""

    @property
    def admitted(self) -> int:
        """Calls admitted and not finished (queued or running)."""
        return self._admitted

    def _release(self) -> None:
        self._admitted -= 1

    def _release_from_thread(self, loop: asyncio.AbstractEventLoop) -> None:
        with contextlib.suppress(RuntimeError):  # the loop closed first (shutdown)
            loop.call_soon_threadsafe(self._release)

    async def run[T](self, fn: Callable[..., T], *args: object) -> T:
        """Run ``fn(*args)`` on the pool and await its result.

        Raises:
            ProblemError: 503 ``unavailable`` with ``Retry-After: 1`` when ``capacity`` calls
                are already admitted.
        """
        if self._admitted >= self.capacity:
            raise ProblemError(
                503,
                "unavailable",
                "Service temporarily unavailable",
                "The server is busy computing other requests; retry shortly.",
                headers={"Retry-After": "1"},
            )
        loop = asyncio.get_running_loop()
        ctx = contextvars.copy_context()
        future = self._pool.submit(functools.partial(ctx.run, fn, *args))
        self._admitted += 1
        self.peak = max(self.peak, self._admitted)
        # Released when the thread finishes, not when the awaiting request goes away: a
        # cancelled request's call still occupies its worker until it returns.
        future.add_done_callback(lambda _: self._release_from_thread(loop))
        return await asyncio.wrap_future(future)

    def close(self) -> None:
        """Stop the pool (queued calls are cancelled)."""
        self._pool.shutdown(wait=False, cancel_futures=True)


@dataclass
class _Entry:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    holders: int = 0
    """Requests holding or waiting for the lock."""


class SessionLocks:
    """One ``asyncio.Lock`` per session id, created on demand and dropped when unused."""

    def __init__(self, max_waiters: int = 16) -> None:
        if max_waiters < 0:
            raise ValueError("max_waiters must be >= 0")
        self.max_waiters = max_waiters
        self._entries: dict[str, _Entry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    @asynccontextmanager
    async def hold(self, key: str) -> AsyncIterator[None]:
        """Hold ``key``'s lock for the duration of the block.

        Raises:
            ProblemError: 429 ``rate-limited`` with ``Retry-After: 1`` when ``max_waiters``
                requests are already waiting for this session.
        """
        entry = self._entries.get(key)
        if entry is None:
            entry = self._entries[key] = _Entry()
        if entry.holders > self.max_waiters:
            raise ProblemError(
                429,
                "rate-limited",
                "Too many requests",
                "Too many concurrent requests for this session; retry shortly.",
                headers={"Retry-After": "1"},
            )
        entry.holders += 1
        try:
            async with entry.lock:
                yield
        finally:
            entry.holders -= 1
            if entry.holders == 0 and self._entries.get(key) is entry:
                del self._entries[key]
