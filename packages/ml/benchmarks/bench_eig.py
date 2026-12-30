"""EIG quadrature accuracy and cost (ADR-0004 "EIG quadrature vs Monte Carlo"; MLR-03).

For each Gauss-Hermite node count, the largest absolute error (bits) of
:func:`tastegraph_ml.strategies._posterior.expected_information_gain` over a grid of
``|m| <= m_max`` and ``sd <= sd_max`` against a Monte Carlo reference (fixed seed, antithetic
standard normals, ``--mc`` draws), plus the time to score one shortlist of ``--rows`` rows
(``rows * (rows - 1) / 2`` pairs, both triangles evaluated as in ``Posterior.pair_eig``).

Usage::

    uv run --frozen python packages/ml/benchmarks/bench_eig.py
    uv run --frozen python packages/ml/benchmarks/bench_eig.py --sd-max 8 --nodes 16 32 48 64
    uv run --frozen python packages/ml/benchmarks/bench_eig.py --json
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit

from tastegraph_ml.strategies._posterior import binary_entropy_bits, expected_information_gain

type F64 = NDArray[np.float64]


def monte_carlo_eig(mean: F64, sd: F64, draws: int, seed: int) -> F64:
    """BALD ``h(E sigma(f)) - E h(sigma(f))`` with ``f ~ N(m, sd^2)`` by Monte Carlo."""
    rng = np.random.default_rng(seed)
    half = rng.standard_normal(draws // 2)
    eps = np.concatenate([half, -half])  # antithetic: exact symmetry, lower variance
    out = np.empty(mean.shape, dtype=np.float64)
    for idx in np.ndindex(mean.shape):
        p = expit(mean[idx] + sd[idx] * eps)
        out[idx] = float(binary_entropy_bits(np.asarray(p.mean()))) - float(
            binary_entropy_bits(p).mean()
        )
    return np.maximum(out, 0.0)


def grid_points(m_max: float, sd_max: float, grid: int) -> tuple[F64, F64]:
    """The ``(m, sd)`` evaluation grid."""
    m, s = np.meshgrid(np.linspace(-m_max, m_max, grid), np.linspace(0.0, sd_max, grid))
    return m, s


def max_error(nodes: int, m: F64, s: F64, ref: F64) -> float:
    """Largest |quadrature - reference| over the grid, in bits."""
    est = expected_information_gain(m, s * s, nodes)
    return float(np.max(np.abs(est - ref)))


def shortlist_ms(nodes: int, rows: int, repeats: int) -> float:
    """Median ms of one ``(rows, rows)`` EIG evaluation (random means / variances)."""
    rng = np.random.default_rng(1)
    mean = rng.normal(0.0, 1.5, (rows, rows))
    var = rng.uniform(0.0, 4.0, (rows, rows))
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        expected_information_gain(mean, var, nodes)
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def run(
    nodes: Sequence[int],
    *,
    m_max: float,
    sd_max: float,
    grid: int,
    draws: int,
    rows: int,
    repeats: int,
) -> list[dict[str, float | int]]:
    """One record per node count."""
    pairs = rows * (rows - 1) // 2
    m, s = grid_points(m_max, sd_max, grid)
    ref = monte_carlo_eig(m, s, draws, seed=0)
    return [
        {
            "nodes": n,
            "max_error_bits": max_error(n, m, s, ref),
            "ms_per_shortlist": shortlist_ms(n, rows, repeats),
            "pairs": pairs,
        }
        for n in nodes
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--nodes", type=int, nargs="+", default=[16, 24, 32, 48])
    p.add_argument("--m-max", type=float, default=4.0)
    p.add_argument("--sd-max", type=float, default=4.0)
    p.add_argument("--grid", type=int, default=41, help="grid points per axis")
    p.add_argument("--mc", type=int, default=400_000, help="Monte Carlo draws per grid point")
    p.add_argument("--rows", type=int, default=48, help="shortlist rows")
    p.add_argument("--repeats", type=int, default=200)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    recs = run(
        a.nodes,
        m_max=a.m_max,
        sd_max=a.sd_max,
        grid=a.grid,
        draws=a.mc,
        rows=a.rows,
        repeats=a.repeats,
    )
    if a.json:
        print(json.dumps(recs, indent=1))
        return 0
    print(
        f"python={platform.python_version()} numpy={np.__version__} machine={platform.machine()} "
        f"|m|<={a.m_max} sd<={a.sd_max} grid={a.grid}x{a.grid} mc={a.mc}"
    )
    print(f"| nodes | max error (bits) | ms per {recs[0]['pairs']:,} pairs |")
    print("|---|---|---|")
    for r in recs:
        print(f"| {r['nodes']} | {r['max_error_bits']:.2e} | {r['ms_per_shortlist']:.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
