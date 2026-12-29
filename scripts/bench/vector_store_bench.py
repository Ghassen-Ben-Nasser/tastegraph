"""ADR-0003 benchmark: numpy brute-force top-k vs pgvector HNSW.

Synthetic L2-normalised float32 vectors. Two distributions:
  * "uniform"   - isotropic Gaussian, normalised (worst case for ANN: no structure)
  * "clustered" - 64 Gaussian centres + noise, normalised (closer to real image embeddings)

For every (distribution, N, D) it measures:
  numpy: exact top-k (k=50) with an exclusion mask (simulates "already seen" items), p50/p95
  pgvector: HNSW (m=16, ef_construction=64) build time, index size, query p50/p95 at
            ef_search in {40, 100}, recall@50 vs exact, plus an exact seq-scan baseline and a
            filtered query (exclude 50 ids) with hnsw.iterative_scan.

Usage (needs the throwaway container from ADR-0003):
  docker run -d --rm --name tg-day1-bench -e POSTGRES_PASSWORD=tg -p 55433:5432 --shm-size=2g \
      pgvector/pgvector:pg16 postgres -c shared_buffers=1GB -c maintenance_work_mem=2GB
  uv run --with numpy --with 'psycopg[binary]' --with pgvector python -I \
      scripts/bench/vector_store_bench.py --out scripts/bench/results/vector_store.json
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

K = 50
DSN = "postgresql://postgres:tg@localhost:55433/postgres"


def make_vectors(rng: np.random.Generator, n: int, d: int, kind: str) -> np.ndarray:
    if kind == "uniform":
        x = rng.standard_normal((n, d), dtype=np.float32)
    else:
        centres = rng.standard_normal((64, d), dtype=np.float32)
        labels = rng.integers(0, 64, size=n)
        x = centres[labels] + 0.6 * rng.standard_normal((n, d), dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32)


def pct(samples_ms: list[float]) -> dict[str, float]:
    a = np.asarray(samples_ms)
    return {
        "p50_ms": round(float(np.percentile(a, 50)), 4),
        "p95_ms": round(float(np.percentile(a, 95)), 4),
        "mean_ms": round(float(a.mean()), 4),
    }


def exact_topk(emb: np.ndarray, q: np.ndarray, excluded: np.ndarray | None) -> np.ndarray:
    scores = emb @ q
    if excluded is not None:
        scores[excluded] = -np.inf
    idx = np.argpartition(-scores, K)[:K]
    return idx[np.argsort(-scores[idx])]


def bench_numpy(emb: np.ndarray, queries: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    n = emb.shape[0]
    times: list[float] = []
    for q in queries:
        excluded = np.zeros(n, dtype=bool)
        excluded[rng.choice(n, size=min(50, n // 10), replace=False)] = True
        t0 = time.perf_counter()
        exact_topk(emb, q, excluded)
        times.append((time.perf_counter() - t0) * 1e3)
    return {**pct(times), "matrix_mb": round(emb.nbytes / 2**20, 2), "queries": len(queries)}


def bench_pgvector(
    emb: np.ndarray, queries: np.ndarray, truth: list[np.ndarray], rng: np.random.Generator
) -> dict[str, Any]:
    n, d = emb.shape
    out: dict[str, Any] = {}
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        conn.execute("DROP TABLE IF EXISTS bench_items")
        conn.execute(f"CREATE TABLE bench_items (id int PRIMARY KEY, vec vector({d}) NOT NULL)")
        t0 = time.perf_counter()
        with conn.cursor().copy("COPY bench_items (id, vec) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["int4", "vector"])
            for i in range(n):
                cp.write_row((i, emb[i]))
        out["load_s"] = round(time.perf_counter() - t0, 3)
        conn.execute("VACUUM ANALYZE bench_items")
        out["table_mb"] = round(
            conn.execute("SELECT pg_total_relation_size('bench_items')").fetchone()[0] / 2**20, 2
        )

        # exact seq-scan baseline (no index yet)
        times = []
        for q in queries[:200]:
            t0 = time.perf_counter()
            conn.execute("SELECT id FROM bench_items ORDER BY vec <#> %s LIMIT 50", (q,)).fetchall()
            times.append((time.perf_counter() - t0) * 1e3)
        out["seqscan_exact"] = {**pct(times), "queries": len(times)}

        conn.execute("SET maintenance_work_mem = '2GB'")
        t0 = time.perf_counter()
        conn.execute(
            "CREATE INDEX bench_items_hnsw ON bench_items USING hnsw (vec vector_ip_ops) "
            "WITH (m = 16, ef_construction = 64)"
        )
        out["hnsw_build_s"] = round(time.perf_counter() - t0, 3)
        out["hnsw_index_mb"] = round(
            conn.execute("SELECT pg_relation_size('bench_items_hnsw')").fetchone()[0] / 2**20, 2
        )
        out["max_parallel_maintenance_workers"] = conn.execute(
            "SHOW max_parallel_maintenance_workers"
        ).fetchone()[0]

        for ef in (40, 100, 200):
            conn.execute(f"SET hnsw.ef_search = {ef}")
            conn.execute("SET hnsw.iterative_scan = off")
            for q in queries[:20]:  # warm-up
                conn.execute("SELECT id FROM bench_items ORDER BY vec <#> %s LIMIT 50", (q,))
            plan = "\n".join(
                r[0]
                for r in conn.execute(
                    "EXPLAIN SELECT id FROM bench_items ORDER BY vec <#> %s LIMIT 50", (queries[0],)
                ).fetchall()
            )
            times, recalls, nrows = [], [], []
            for q, t in zip(queries, truth, strict=True):
                t0 = time.perf_counter()
                rows = conn.execute(
                    "SELECT id FROM bench_items ORDER BY vec <#> %s LIMIT 50", (q,)
                ).fetchall()
                times.append((time.perf_counter() - t0) * 1e3)
                got = {r[0] for r in rows}
                nrows.append(len(rows))
                recalls.append(len(got & set(t.tolist())) / K)
            out[f"hnsw_ef{ef}"] = {
                **pct(times),
                "recall_at_50_mean": round(float(np.mean(recalls)), 4),
                "recall_at_50_min": round(float(np.min(recalls)), 4),
                "rows_returned_min": int(np.min(nrows)),
                "uses_hnsw_index": "bench_items_hnsw" in plan,
                "queries": len(times),
            }

        # filtered query: exclude 50 "seen" ids, iterative scan on (pgvector >= 0.8)
        conn.execute("SET hnsw.ef_search = 100")
        conn.execute("SET hnsw.iterative_scan = relaxed_order")
        times, recalls, short = [], [], 0
        for q in queries[:200]:
            excl = rng.choice(n, size=min(50, n // 10), replace=False)
            mask = np.zeros(n, dtype=bool)
            mask[excl] = True
            t_ex = set(exact_topk(emb, q, mask).tolist())
            t0 = time.perf_counter()
            rows = conn.execute(
                "SELECT id FROM bench_items WHERE NOT (id = ANY(%s)) ORDER BY vec <#> %s LIMIT 50",
                (excl.tolist(), q),
            ).fetchall()
            times.append((time.perf_counter() - t0) * 1e3)
            if len(rows) < K:
                short += 1
            recalls.append(len({r[0] for r in rows} & t_ex) / K)
        out["hnsw_ef100_filtered_excl50"] = {
            **pct(times),
            "recall_at_50_mean": round(float(np.mean(recalls)), 4),
            "short_results": short,
            "queries": len(times),
        }
        conn.execute("DROP TABLE bench_items")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ns", default="1000,5000,10000,50000")
    ap.add_argument("--ds", default="768,1024")
    ap.add_argument("--kinds", default="uniform,clustered")
    ap.add_argument("--queries", type=int, default=500)
    ap.add_argument("--skip-pg", action="store_true")
    args = ap.parse_args()

    results: dict[str, Any] = {
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "k": K,
        "runs": [],
    }
    for kind in args.kinds.split(","):
        for d in map(int, args.ds.split(",")):
            for n in map(int, args.ns.split(",")):
                rng = np.random.default_rng(1234 + n + d)
                emb = make_vectors(rng, n, d, kind)
                queries = make_vectors(rng, args.queries, d, kind)
                truth = [exact_topk(emb, q, None) for q in queries]
                run: dict[str, Any] = {"kind": kind, "n": n, "d": d}
                run["numpy"] = bench_numpy(emb, queries, rng)
                if not args.skip_pg:
                    run["pgvector"] = bench_pgvector(emb, queries, truth, rng)
                print(json.dumps(run), flush=True)
                results["runs"].append(run)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
