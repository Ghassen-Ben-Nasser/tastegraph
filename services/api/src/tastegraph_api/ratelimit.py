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
from contextvars import ContextVar
from dataclasses import dataclass

__all__ = ["RateDecision", "RequestCharge", "TokenBucketLimiter", "request_charge_var"]


@dataclass
class RequestCharge:
    """Extra rate-limit cost a handler reports for the current request (review SEC-P4-01).

    The rate-limit middleware puts one in :data:`request_charge_var` before calling the app and
    charges ``extra`` tokens to the client's bucket after the response: a request whose work
    grows with the session (``/profile``, ``/recommendations``, ``/next`` on a long log) costs
    more than one token, so the next requests of a heavy client are throttled sooner.
    """

    extra: float = 0.0

    def add(self, tokens: float) -> None:
        """Add ``tokens`` (>= 0) to the cost of this request."""
        if tokens > 0:
            self.extra += tokens


request_charge_var: ContextVar[RequestCharge | None] = ContextVar(
    "tastegraph_request_charge", default=None
)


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

    def _decide(self, tokens: float, cost: float) -> RateDecision:
        allowed = tokens >= cost
        left = tokens - cost if allowed else tokens
        retry = 0 if allowed else max(1, math.ceil((cost - tokens) / self.rate))
        return RateDecision(allowed=allowed, retry_after_s=retry, remaining=int(left))

    def peek(self, key: str, cost: float = 1.0) -> RateDecision:
        """What :meth:`hit` would answer, without consuming anything (review R3: a request that
        draws from several buckets checks them all before it takes a token from any)."""
        now = self._clock()
        tokens, last = self._buckets.get(key, (self.burst, now))
        return self._decide(min(self.burst, tokens + (now - last) * self.rate), cost)

    def hit(self, key: str, cost: float = 1.0) -> RateDecision:
        """Consume ``cost`` tokens for ``key`` if available."""
        now = self._clock()
        tokens, last = self._buckets.pop(key, (self.burst, now))
        tokens = min(self.burst, tokens + (now - last) * self.rate)
        decision = self._decide(tokens, cost)
        if decision.allowed:
            tokens -= cost
        self._buckets[key] = (tokens, now)
        if len(self._buckets) > self.max_keys:
            self._buckets.popitem(last=False)
        return decision

    def charge(self, key: str, cost: float) -> None:
        """Take ``cost`` tokens from ``key``'s bucket after the fact (the balance may go
        negative, down to ``-burst``): later :meth:`hit` calls wait until it refills."""
        if cost <= 0:
            return
        now = self._clock()
        tokens, last = self._buckets.pop(key, (self.burst, now))
        tokens = min(self.burst, tokens + (now - last) * self.rate)
        self._buckets[key] = (max(-self.burst, tokens - cost), now)
        if len(self._buckets) > self.max_keys:
            self._buckets.popitem(last=False)
