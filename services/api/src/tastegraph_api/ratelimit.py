"""In-process token-bucket rate limiter, one bucket per client key (IP).

This is deliberately simple: it protects a single API process from a runaway client. With more
than one replica, each replica limits independently (documented in ARCHITECTURE.md §4; a shared
store such as Redis would be needed for a global limit).
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

__all__ = ["RateDecision", "TokenBucketLimiter"]


@dataclass(frozen=True, slots=True)
class RateDecision:
    """Outcome of one :meth:`TokenBucketLimiter.hit`."""

    allowed: bool
    retry_after_s: int
    remaining: int


class TokenBucketLimiter:
    """Token buckets refilled at ``rate`` tokens/s up to ``burst``; the LRU keeps memory bounded.

    Not thread-safe by design: it runs on the single asyncio event loop of the process.
    """

    def __init__(
        self,
        rate: float,
        burst: int,
        *,
        max_keys: int = 50_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if rate <= 0 or burst < 1:
            raise ValueError("rate must be > 0 and burst >= 1")
        self.rate = float(rate)
        self.burst = float(burst)
        self.max_keys = max_keys
        self._clock = clock
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def hit(self, key: str, cost: float = 1.0) -> RateDecision:
        """Consume ``cost`` tokens for ``key`` if available."""
        now = self._clock()
        tokens, last = self._buckets.pop(key, (self.burst, now))
        tokens = min(self.burst, tokens + (now - last) * self.rate)
        allowed = tokens >= cost
        if allowed:
            tokens -= cost
        self._buckets[key] = (tokens, now)
        if len(self._buckets) > self.max_keys:
            self._buckets.popitem(last=False)
        retry = 0 if allowed else max(1, math.ceil((cost - tokens) / self.rate))
        return RateDecision(allowed=allowed, retry_after_s=retry, remaining=int(tokens))
