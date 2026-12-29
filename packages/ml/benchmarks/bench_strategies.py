"""Micro-benchmark: select_next / update / recommend of ``rocchio_mmr`` and ``popularity``.

Setup per (strategy, N, D): ``synthetic_catalog(n=N, dim=D, reduced_dim=min(64, D))`` (random
unit vectors, 4 clusters, 4 medoids), then a mid-session state built the way the API builds it:
``history`` rounds of "serve one swipe card, then like / dislike it" (alternating), all with
``served`` events, so the state is past the coverage phase.

What is timed (each call on a *cold* state object, i.e. a fresh copy whose derived caches are
empty, as after the API loads a state from Postgres; per-catalog caches are warm, as in a
long-running API process):

* ``select_next`` in ``swipe`` (k=1), ``pair`` (k=1) and ``grid`` (k=9) mode;
* ``update`` with one swipe event (the ledger append only: ``rocchio_mmr`` derives its taste
  vector lazily, so that cost shows up in the next ``select_next`` / ``recommend``);
* ``recommend`` with n=24 and diversity 0.3 (MMR on).

Usage::

    uv run python packages/ml/benchmarks/bench_strategies.py
    uv run python packages/ml/benchmarks/bench_strategies.py --sizes 1000 --dims 64 --json
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from tastegraph_ml import registry
from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.replay import serve_selection
from tastegraph_ml.testing import synthetic_catalog
from tastegraph_ml.types import InteractionMode, SwipeEvent, SwipeVerdict

STRATEGY_NAMES = ("rocchio_mmr", "popularity")


def session_state(name: str, catalog: CatalogView, history: int) -> Any:
    """A state after ``history`` served-and-answered swipe cards."""
    strategy = registry.create(name)
    state = strategy.init_state(catalog, 1234)
    for i in range(history):
        served = serve_selection(strategy, state, InteractionMode.SWIPE, 1)
        state = served.state
        (item_id,) = served.result.item_ids
        verdict = SwipeVerdict.LIKE if i % 2 == 0 else SwipeVerdict.DISLIKE
        state = strategy.update(state, SwipeEvent(item_id, verdict))
    return state


def _time(fn: Callable[[], object], repeats: int, warmup: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    times = np.empty(repeats)
    for i in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        times[i] = (time.perf_counter_ns() - t0) / 1e6
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def bench(
    name: str, n: int, d: int, *, history: int, repeats: int, warmup: int
) -> list[dict[str, Any]]:
    """Return one row per timed operation."""
    catalog = synthetic_catalog(n=n, dim=d, reduced_dim=min(64, d), seed=n + d)
    strategy = registry.create(name)
    state = session_state(name, catalog, history)
    unseen = next(i for i in catalog.item_ids if i not in state.ledger.excluded)
    event = SwipeEvent(unseen, SwipeVerdict.LIKE)

    def cold() -> Any:
        return replace(state)  # new object: lazily derived caches start empty

    ops: dict[str, Callable[[], object]] = {
        "select_next swipe k=1": lambda: strategy.select_next(cold(), InteractionMode.SWIPE, 1),
        "select_next pair k=1": lambda: strategy.select_next(cold(), InteractionMode.PAIR, 1),
        "select_next grid k=9": lambda: strategy.select_next(cold(), InteractionMode.GRID, 9),
        "update swipe": lambda: strategy.update(cold(), event),
        "recommend n=24 div=0.3": lambda: strategy.recommend(cold(), 24, 0.3),
    }
    rows = []
    for op, fn in ops.items():
        p50, p95 = _time(fn, repeats, warmup)
        rows.append(
            {
                "strategy": name,
                "n": n,
                "d": d,
                "history": history,
                "op": op,
                "repeats": repeats,
                "p50_ms": p50,
                "p95_ms": p95,
            }
        )
    return rows


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGY_NAMES))
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 5000, 10000])
    ap.add_argument("--dims", type=int, nargs="+", default=[768, 64])
    ap.add_argument("--history", type=int, default=30, help="answered swipe cards before timing")
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = ap.parse_args()

    results = [
        row
        for name in args.strategies
        for d in args.dims
        for n in args.sizes
        for row in bench(name, n, d, history=args.history, repeats=args.repeats, warmup=args.warmup)
    ]
    env = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "system": platform.system(),
    }
    if args.json:
        print(json.dumps({"env": env, "results": results}, indent=2))
        return
    print(" ".join(f"{k}={v}" for k, v in env.items()))
    print(f"{'strategy':<12} {'N':>6} {'D':>4} {'operation':<24} {'p50 ms':>8} {'p95 ms':>8}")
    for r in results:
        print(
            f"{r['strategy']:<12} {r['n']:>6} {r['d']:>4} {r['op']:<24} "
            f"{r['p50_ms']:>8.3f} {r['p95_ms']:>8.3f}"
        )


if __name__ == "__main__":
    main()
