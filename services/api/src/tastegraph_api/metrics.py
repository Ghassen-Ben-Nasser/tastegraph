"""Prometheus metrics: HTTP latency per route and strategy-call latency per strategy.

Each app instance owns its own :class:`~prometheus_client.CollectorRegistry`, so tests can build
many apps in one process without "duplicated timeseries" errors.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

__all__ = ["Metrics", "StrategyTimer"]

# Request latencies of interest sit between ~1 ms and the 300 ms recommendation budget.
HTTP_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.12, 0.2, 0.3, 0.5, 1, 2.5)
STRATEGY_BUCKETS = (0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.3)


@dataclass
class StrategyTimer:
    """Mutable holder for the elapsed time of one timed strategy call."""

    ms: float = 0.0


@dataclass
class Metrics:
    """The API's metric families, registered on a private registry."""

    registry: CollectorRegistry = field(default_factory=CollectorRegistry)

    def __post_init__(self) -> None:
        self.http_duration = Histogram(
            "tastegraph_http_request_duration_seconds",
            "HTTP request latency",
            ("route", "method", "status"),
            buckets=HTTP_BUCKETS,
            registry=self.registry,
        )
        self.strategy_duration = Histogram(
            "tastegraph_strategy_call_duration_seconds",
            "Strategy call latency",
            ("strategy", "call"),
            buckets=STRATEGY_BUCKETS,
            registry=self.registry,
        )
        self.events_total = Counter(
            "tastegraph_events_total",
            "Session log rows appended",
            ("kind", "strategy"),
            registry=self.registry,
        )
        self.journey_events_total = Counter(
            "tastegraph_journey_events_total",
            "Funnel events appended to journey_events (early-results choice, example sessions)",
            ("kind",),
            registry=self.registry,
        )
        self.example_catalog_mismatch = Counter(
            "tastegraph_example_catalog_mismatch_total",
            "Example sessions cloned from a fixture made on another catalog version (review R4)",
            registry=self.registry,
        )
        self.idempotent_replays = Counter(
            "tastegraph_idempotent_replays_total",
            "Requests answered from the idempotency record",
            registry=self.registry,
        )
        self.version_conflicts = Counter(
            "tastegraph_version_conflicts_total",
            "Optimistic-concurrency conflicts (internal retries and 409s)",
            ("outcome",),
            registry=self.registry,
        )
        self.rate_limited = Counter(
            "tastegraph_rate_limited_total", "Requests rejected with 429", registry=self.registry
        )
        self.catalog_items = Gauge(
            "tastegraph_catalog_items",
            "Items in each loaded catalog view",
            ("embedding",),
            registry=self.registry,
        )

    @contextmanager
    def time_strategy(self, strategy: str, call: str) -> Iterator[StrategyTimer]:
        """Time a strategy call into the histogram; the elapsed ms is left in the timer."""
        timer = StrategyTimer()
        start = time.perf_counter()
        try:
            yield timer
        finally:
            elapsed = time.perf_counter() - start
            timer.ms = elapsed * 1000.0
            self.strategy_duration.labels(strategy=strategy, call=call).observe(elapsed)

    def render(self) -> bytes:
        """Prometheus text exposition of every family."""
        return generate_latest(self.registry)
