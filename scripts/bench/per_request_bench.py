"""ADR-0006 micro-benchmark: per-request in-process work for the preference strategies.

Simulates (with synthetic data, numpy + scipy only, same deps as packages/ml) the hot path that
the API will run inside a request:

  score_topk        full-catalog scoring  Z(N x d) @ w  + exclusion mask + top-50
  thompson          Thompson sample from the Laplace posterior N(mu, H^-1) given the precision
                    H (Cholesky of H, triangular solve), then score_topk with the sample
  laplace_update    Bradley-Terry/logistic MAP refit: 5 Newton steps over n_events rows, Gaussian
                    prior, Hessian + Cholesky solve (the "update" call)
  posterior_var     predictive variance of every catalog item, diag(Z H^-1 Z^T)
  eig_200_pairs     expected information gain (BALD, 32 MC samples) for 200 candidate pairs
  mmr_24_of_500     MMR diversity re-rank: pick 24 of top-500 (lambda=0.7)
  next_pair_total   laplace_update + Cholesky inverse + UCB top-50 + 200 pairs EIG + argmax
  recs_total        thompson + top-500 + MMR 24 + "because you liked" nearest-liked lookup

Usage:
  uv run --no-project --with numpy --with scipy python -I scripts/bench/per_request_bench.py \
      --out scripts/bench/results/per_request.json
  # single BLAS thread (closer to a 1-vCPU host):
  VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run ... --label 1thread
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

K = 50


def pct(samples_ms: list[float]) -> dict[str, float]:
    a = np.asarray(samples_ms)
    return {
        "p50_ms": round(float(np.percentile(a, 50)), 4),
        "p95_ms": round(float(np.percentile(a, 95)), 4),
        "p99_ms": round(float(np.percentile(a, 99)), 4),
    }


def timeit(fn: Callable[[], object], iters: int, warmup: int = 30) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1e3)
    return pct(out)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def topk(scores: np.ndarray, excluded: np.ndarray, k: int) -> np.ndarray:
    s = np.where(excluded, -np.inf, scores)
    idx = np.argpartition(-s, k)[:k]
    return idx[np.argsort(-s[idx])]


def laplace_fit(
    x: np.ndarray, y: np.ndarray, prior_prec: float, w0: np.ndarray, steps: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """MAP + Hessian for logistic likelihood with N(0, prior_prec^-1 I) prior."""
    d = x.shape[1]
    w = w0.copy()
    h = np.eye(d)
    for _ in range(steps):
        p = sigmoid(x @ w)
        g = x.T @ (p - y) + prior_prec * w
        r = p * (1 - p)
        h = (x * r[:, None]).T @ x + prior_prec * np.eye(d)
        c = cho_factor(h)
        w = w - cho_solve(c, g)
    return w, h


def bald_eig(m: np.ndarray, s: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Mutual information I(y; w) for Bernoulli(sigmoid(f)), f ~ N(m, s), via MC samples eps."""

    def ent(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return -(p * np.log(p) + (1 - p) * np.log(1 - p))

    f = m[:, None] + np.sqrt(s)[:, None] * eps[None, :]
    p = sigmoid(f)
    return ent(p.mean(axis=1)) - ent(p).mean(axis=1)


def mmr(cand: np.ndarray, rel: np.ndarray, emb: np.ndarray, n: int, lam: float) -> list[int]:
    sims = emb[cand] @ emb[cand].T
    chosen: list[int] = [int(np.argmax(rel))]
    max_sim = sims[chosen[0]].copy()
    for _ in range(n - 1):
        score = lam * rel - (1 - lam) * max_sim
        score[chosen] = -np.inf
        j = int(np.argmax(score))
        chosen.append(j)
        np.maximum(max_sim, sims[j], out=max_sim)
    return [int(cand[c]) for c in chosen]


def run(n: int, d: int, n_events: int, iters: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, d)).astype(np.float64)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    z32 = z.astype(np.float32)
    excluded = np.zeros(n, dtype=bool)
    excluded[rng.choice(n, size=40, replace=False)] = True
    w_true = rng.standard_normal(d)
    a, b = rng.integers(0, n, n_events), rng.integers(0, n, n_events)
    xev = z[a] - z[b]
    yev = (rng.random(n_events) < sigmoid(4 * xev @ w_true)).astype(np.float64)
    mu, h = laplace_fit(xev, yev, 1.0, np.zeros(d))
    sigma = cho_solve(cho_factor(h), np.eye(d))
    eps = rng.standard_normal(32)
    liked = rng.choice(n, size=20, replace=False)
    pairs_i = rng.integers(0, K, 200)
    pairs_j = (pairs_i + rng.integers(1, K, 200)) % K

    def score_topk() -> object:
        return topk(z32 @ mu.astype(np.float32), excluded, K)

    def thompson() -> object:
        lh = np.linalg.cholesky(h)  # H = L L^T  -> sample = mu + L^-T eps
        w = mu + solve_triangular(lh.T, rng.standard_normal(d), lower=False)
        return topk(z32 @ w.astype(np.float32), excluded, K)

    def update() -> object:
        return laplace_fit(xev, yev, 1.0, mu)

    def post_var() -> object:
        return np.einsum("ij,ij->i", z @ sigma, z)

    def eig200() -> object:
        top = topk(z @ mu, excluded, K)
        x = z[top[pairs_i]] - z[top[pairs_j]]
        return bald_eig(x @ mu, np.einsum("ij,jk,ik->i", x, sigma, x), eps)

    def mmr24() -> object:
        s = z @ mu
        cand = topk(s, excluded, 500)
        return mmr(cand, s[cand], z, 24, 0.7)

    def next_pair_total() -> object:
        m2, h2 = laplace_fit(xev, yev, 1.0, mu)
        sig2 = cho_solve(cho_factor(h2), np.eye(d))
        ucb = z @ m2 + np.sqrt(np.einsum("ij,ij->i", z @ sig2, z))
        top = topk(ucb, excluded, K)
        x = z[top[pairs_i]] - z[top[pairs_j]]
        e = bald_eig(x @ m2, np.einsum("ij,jk,ik->i", x, sig2, x), eps)
        best = int(np.argmax(e))
        return top[pairs_i[best]], top[pairs_j[best]]

    def recs_total() -> object:
        lh = np.linalg.cholesky(h)
        w = mu + solve_triangular(lh.T, rng.standard_normal(d), lower=False)
        s = z @ w
        cand = topk(s, excluded, 500)
        picked = mmr(cand, s[cand], z, 24, 0.7)
        because = np.argsort(-(z[picked] @ z[liked].T), axis=1)[:, :2]
        return picked, because

    return {
        "n": n,
        "d": d,
        "n_events": n_events,
        "iters": iters,
        "score_topk": timeit(score_topk, iters),
        "thompson": timeit(thompson, iters),
        "laplace_update": timeit(update, iters),
        "posterior_var": timeit(post_var, iters),
        "eig_200_pairs": timeit(eig200, iters),
        "mmr_24_of_500": timeit(mmr24, iters),
        "next_pair_total": timeit(next_pair_total, iters),
        "recs_total": timeit(recs_total, iters),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="default-threads")
    ap.add_argument("--iters", type=int, default=1000)
    args = ap.parse_args()
    configs = [(10_000, 128, 40), (10_000, 128, 200), (10_000, 64, 40), (50_000, 128, 40)]
    res: dict[str, Any] = {
        "label": args.label,
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "blas_env": {
                k: os.environ.get(k)
                for k in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
            },
        },
        "runs": [],
    }
    for n, d, ne in configs:
        r = run(n, d, ne, args.iters, seed=7)
        print(json.dumps(r), flush=True)
        res["runs"].append(r)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
