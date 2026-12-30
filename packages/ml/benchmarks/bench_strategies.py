"""Micro-benchmark: ``select_next`` (every mode) / ``update`` / ``recommend`` of every strategy.

Setup per (strategy, N, D, d): ``synthetic_catalog(n=N, dim=D, reduced_dim=d)`` (random unit
vectors, 4 clusters, 4 medoids; ``reduced`` is the first ``d`` coordinates), then a mid-session
state built the way the API builds it, every selection served with a ``served`` event:

* 12 swipe cards, 10 pairs and 2 grids of 9 cells (24 interactions), answered by a hidden
  linear user (``u = x^T v`` for a fixed random ``v``: like if ``u > 0``, the better side of a
  pair, grid cells with ``u`` above the grid median), so the state is past Stage-1 coverage and
  has likes, dislikes, comparisons and implicit grid rows (``--history`` scales the counts).

What is timed (each call on a *cold* state object, i.e. a fresh copy whose derived caches
are empty, as after the API loads a state from Postgres; per-catalog caches are warm, as in a
long-running API process):

* ``select_next`` in ``swipe`` (k=1), ``pair`` (k=1), ``grid`` (k=9) and ``feed`` (k=4) mode;
* ``update`` with one swipe event (the ledger append only);
* ``update+refit``: the same plus deriving the model (Rocchio vector, Laplace posterior(s),
  facets): the per-interaction cost of the Bayesian strategies, which refit lazily;
* ``recommend`` with n=24 and diversity 0.3 (MMR on).

Usage (BLAS pinned to one thread, as the API runs per ADR-0006)::

    VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
        uv run python packages/ml/benchmarks/bench_strategies.py
    uv run python packages/ml/benchmarks/bench_strategies.py --sizes 1000 --configs 768x64 --json
"""

from __future__ import annotations

import argparse
import json
import os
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
from tastegraph_ml.types import (
    GridEvent,
    InteractionEvent,
    InteractionMode,
    PairEvent,
    PairOutcome,
    SwipeEvent,
    SwipeVerdict,
)

STRATEGY_NAMES = ("random", "popularity", "rocchio_mmr", "bayes_bt", "multifacet", "hybrid")
CONFIGS = ("768x64", "768x128", "1536x64", "1536x128")
"""``DxD_reduced``: SigLIP 2 / DINOv2 width 768, hybrid embedding 1,536 (ADR-0002)."""


def _answer(
    catalog: CatalogView,
    v: np.ndarray[Any, np.dtype[np.float64]],
    mode: InteractionMode,
    ids: tuple[str, ...],
) -> InteractionEvent:
    u = {i: float(catalog.embeddings[catalog.index_of(i)] @ v) for i in ids}
    if mode is InteractionMode.PAIR:
        a, b = ids[0], ids[1]
        return PairEvent(a, b, PairOutcome.LEFT if u[a] >= u[b] else PairOutcome.RIGHT)
    if mode is InteractionMode.GRID:
        cut = float(np.median(list(u.values())))
        return GridEvent(ids, tuple(i for i in ids if u[i] > cut))
    return SwipeEvent(ids[0], SwipeVerdict.LIKE if u[ids[0]] > 0 else SwipeVerdict.DISLIKE)


def session_state(name: str, catalog: CatalogView, history: int) -> Any:
    """A state after ``history`` interactions following the plan 12 swipes, 10 pairs, 2 grids."""
    strategy = registry.create(name)
    state = strategy.init_state(catalog, 1234)
    v = np.random.default_rng(7).standard_normal(catalog.dim)
    plan = (
        [(InteractionMode.SWIPE, 1)] * 12
        + [(InteractionMode.PAIR, 1)] * 10
        + [(InteractionMode.GRID, 9)] * 2
    )
    for mode, k in (plan * (history // len(plan) + 1))[:history]:
        served = serve_selection(strategy, state, mode, k)
        state = served.state
        ids = served.result.item_ids
        if not ids:
            break
        event: InteractionEvent = _answer(catalog, v, mode, ids)
        state = strategy.update(state, event)
    return state


def derive(state: Any) -> None:
    """Touch the lazily derived model of ``state`` (what ``update+refit`` times)."""
    for sub in (state, getattr(state, "bayes", None), getattr(state, "multifacet", None)):
        if sub is None:
            continue
        for attr in ("evidence", "posterior", "facets"):
            if hasattr(type(sub), attr):
                getattr(sub, attr)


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
    name: str, n: int, dim: int, red: int, *, history: int, repeats: int, warmup: int
) -> list[dict[str, Any]]:
    """Return one row per timed operation."""
    catalog = synthetic_catalog(n=n, dim=dim, reduced_dim=red, seed=n + dim + red)
    strategy = registry.create(name)
    state = session_state(name, catalog, history)
    unseen = next(i for i in catalog.item_ids if i not in state.ledger.excluded)
    event = SwipeEvent(unseen, SwipeVerdict.LIKE)

    def cold() -> Any:
        return replace(state)  # new object: lazily derived caches start empty

    def update_refit() -> None:
        derive(strategy.update(cold(), event))

    ops: dict[str, Callable[[], object]] = {
        "select_next swipe k=1": lambda: strategy.select_next(cold(), InteractionMode.SWIPE, 1),
        "select_next pair k=1": lambda: strategy.select_next(cold(), InteractionMode.PAIR, 1),
        "select_next grid k=9": lambda: strategy.select_next(cold(), InteractionMode.GRID, 9),
        "select_next feed k=4": lambda: strategy.select_next(cold(), InteractionMode.FEED, 4),
        "update swipe": lambda: strategy.update(cold(), event),
        "update+refit swipe": update_refit,
        "recommend n=24 div=0.3": lambda: strategy.recommend(cold(), 24, 0.3),
    }
    rows = []
    for op, fn in ops.items():
        p50, p95 = _time(fn, repeats, warmup)
        rows.append(
            {
                "strategy": name,
                "n": n,
                "dim": dim,
                "reduced_dim": red,
                "interactions": state.ledger.interaction_count,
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
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), help="DxD_reduced pairs")
    ap.add_argument("--history", type=int, default=24, help="interactions before timing")
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = ap.parse_args()

    configs = [tuple(int(v) for v in c.split("x")) for c in args.configs]
    results = [
        row
        for name in args.strategies
        for dim, red in configs
        for n in args.sizes
        for row in bench(
            name, n, dim, red, history=args.history, repeats=args.repeats, warmup=args.warmup
        )
    ]
    env = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "system": platform.system(),
        "blas_threads": os.environ.get("VECLIB_MAXIMUM_THREADS", "default"),
    }
    if args.json:
        print(json.dumps({"env": env, "results": results}, indent=2))
        return
    print(" ".join(f"{k}={v}" for k, v in env.items()))
    print(
        f"{'strategy':<12} {'N':>6} {'D':>5} {'d':>4} {'operation':<24} {'p50 ms':>8} {'p95 ms':>8}"
    )
    for r in results:
        print(
            f"{r['strategy']:<12} {r['n']:>6} {r['dim']:>5} {r['reduced_dim']:>4} "
            f"{r['op']:<24} {r['p50_ms']:>8.3f} {r['p95_ms']:>8.3f}"
        )


if __name__ == "__main__":
    main()
