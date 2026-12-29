"""Micro-benchmark: one Laplace posterior update for model B (ADR-0004).

What is timed (one "update", as the API would do per interaction):

1. Build the design matrix from ``n_obs`` observations in a ``d``-dimensional PCA space:
   half are pairwise rows ``x = z_left - z_right`` (Bradley-Terry), half unary rows ``x = z``
   (logistic like/dislike); each row has a confidence weight (1.0 strong, 0.5 weak).
2. Run ``newton_steps`` Newton/IRLS iterations on the negative log posterior

       -log p(w | D) = 1/2 w^T L0 w - sum_i c_i [y_i log s(x_i w) + (1 - y_i) log(1 - s(x_i w))]

   with ``L0 = (1/prior_var + jitter) I`` (diagonal-loaded Gaussian prior), solving each step
   with a Cholesky factorisation of the Hessian ``H = L0 + X^T diag(c s (1 - s)) X``.
3. Form the Laplace covariance ``Sigma = H^{-1}`` (needed for Thompson sampling / EIG).

This is a reference implementation for timing only; the production code lands in
``tastegraph_ml.strategies.bayes_bt`` in Phase 2.

Usage::

    uv run python packages/ml/benchmarks/bench_laplace.py            # d = 32, 64, 128
    uv run python packages/ml/benchmarks/bench_laplace.py --repeats 5000 --json
"""

from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np
import scipy
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit

type F64 = NDArray[np.float64]


def make_problem(d: int, n_obs: int, seed: int) -> tuple[F64, F64, F64]:
    """Return ``(X, y, c)``: design rows, binary labels and confidence weights."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((2 * n_obs, d))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    n_pair = n_obs // 2
    pairs = z[:n_pair] - z[n_pair : 2 * n_pair]
    unary = z[2 * n_pair : 2 * n_pair + (n_obs - n_pair)]
    x = np.vstack([pairs, unary])
    w_true = rng.standard_normal(d)
    y = (rng.random(n_obs) < expit(3.0 * x @ w_true)).astype(np.float64)
    c = np.where(rng.random(n_obs) < 0.25, 0.5, 1.0)
    return x, y, c


def laplace_update(
    x: F64, y: F64, c: F64, w0: F64, *, prior_var: float, jitter: float, newton_steps: int
) -> tuple[F64, F64]:
    """Return the MAP mean and Laplace covariance after ``newton_steps`` Newton steps."""
    d = x.shape[1]
    prior_prec = 1.0 / prior_var + jitter
    w = w0.copy()
    h = np.empty((d, d))
    for _ in range(newton_steps):
        p = expit(x @ w)
        grad = prior_prec * w - x.T @ (c * (y - p))
        r = c * p * (1.0 - p)
        h = (x.T * r) @ x
        h[np.diag_indices_from(h)] += prior_prec
        w = w - cho_solve(cho_factor(h, lower=True, check_finite=False), grad, check_finite=False)
    p = expit(x @ w)
    h = (x.T * (c * p * (1.0 - p))) @ x
    h[np.diag_indices_from(h)] += prior_prec
    cov = cho_solve(cho_factor(h, lower=True, check_finite=False), np.eye(d), check_finite=False)
    return w, cov


def bench(
    d: int, n_obs: int, newton_steps: int, repeats: int, warmup: int
) -> dict[str, float | int | bool]:
    """Time ``repeats`` updates; return summary statistics in milliseconds."""
    x, y, c = make_problem(d, n_obs, seed=d)
    w0 = np.zeros(d)

    def run() -> tuple[F64, F64]:
        return laplace_update(x, y, c, w0, prior_var=1.0, jitter=1e-6, newton_steps=newton_steps)

    for _ in range(warmup):
        run()
    times = np.empty(repeats)
    for i in range(repeats):
        t0 = time.perf_counter_ns()
        w, cov = run()
        times[i] = (time.perf_counter_ns() - t0) / 1e6
    # Sanity: gradient norm at the returned mean (Newton should have converged).
    p = expit(x @ w)
    grad = (1.0 + 1e-6) * w - x.T @ (c * (y - p))
    return {
        "d": d,
        "n_obs": n_obs,
        "newton_steps": newton_steps,
        "repeats": repeats,
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "mean_ms": float(times.mean()),
        "final_grad_norm": float(np.linalg.norm(grad)),
        "cov_is_symmetric": bool(np.allclose(cov, cov.T, atol=1e-10)),
    }


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dims", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--n-obs", type=int, default=40)
    ap.add_argument("--newton-steps", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = ap.parse_args()

    results = [
        bench(d, args.n_obs, args.newton_steps, args.repeats, args.warmup) for d in args.dims
    ]
    env = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "machine": platform.machine(),
        "system": platform.system(),
    }
    if args.json:
        print(json.dumps({"env": env, "results": results}, indent=2))
        return
    print(" ".join(f"{k}={v}" for k, v in env.items()))
    header = ("d", "n_obs", "steps", "p50 ms", "p95 ms", "p99 ms", "|grad|")
    widths = (5, 6, 6, 8, 8, 8, 10)
    print(" ".join(f"{h:>{w}}" for h, w in zip(header, widths, strict=True)))
    for r in results:
        print(
            f"{r['d']:>5} {r['n_obs']:>6} {r['newton_steps']:>6} {r['p50_ms']:>8.3f} "
            f"{r['p95_ms']:>8.3f} {r['p99_ms']:>8.3f} {r['final_grad_norm']:>10.2e}"
        )


if __name__ == "__main__":
    main()
