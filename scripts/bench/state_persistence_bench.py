"""ADR-0005: JSONB size and optimistic-write latency of a synthetic Bayes-like strategy state.

The state has the frozen envelope (strategy, schema_version, catalog_fingerprint, seed, rng,
payload),
with a payload holding a mean (d) and a d x d float64 matrix encoded by
``tastegraph_ml.encode_array``. This is an upper-bound shape for ``bayes_bt``, not a real state.

Needs a migrated Postgres reachable at ``TASTEGRAPH_DATABASE_URL`` (see scripts/bench/README.md).
Creates one session, writes ``--writes`` sequential ``UPDATE ... WHERE version = :v``
transactions per dimension, and deletes the session afterwards.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import statistics
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import text

from tastegraph_api.db import create_engine, database_url_from_env
from tastegraph_ml import RngState, encode_array


def synthetic_state(d: int, rng: np.random.Generator) -> dict[str, Any]:
    return {
        "strategy": "bayes_bt",
        "schema_version": 1,
        "catalog_fingerprint": "0" * 64,
        "seed": "0",
        "rng": RngState.from_seed(0).to_dict(),
        "payload": {
            "mean": encode_array(rng.normal(size=d)),
            "cov": encode_array(rng.normal(size=(d, d))),
        },
    }


def pct(sorted_ms: list[float], q: float) -> float:
    return sorted_ms[max(0, int(q * len(sorted_ms)) - 1)]


async def run(dims: list[int], writes: int) -> list[dict[str, Any]]:
    eng = create_engine()
    rng = np.random.default_rng(0)
    out: list[dict[str, Any]] = []
    async with eng.begin() as c:
        sid = (
            await c.execute(
                text(
                    "INSERT INTO sessions (resume_token_hash, strategy, embedding_model,"
                    " embedding_model_version, seed) VALUES (:h, 'bayes_bt', 'm', 'v', 0)"
                    " RETURNING id"
                ),
                {"h": hashlib.sha256(uuid.uuid4().bytes).digest()},
            )
        ).scalar_one()
    try:
        for d in dims:
            payload = json.dumps(synthetic_state(d, rng))
            strat = f"bayes_bt_d{d}"
            async with eng.begin() as c:
                await c.execute(
                    text(
                        "INSERT INTO strategy_states (session_id, strategy, schema_version, state)"
                        " VALUES (:s, :st, 1, CAST(:j AS jsonb))"
                    ),
                    {"s": sid, "st": strat, "j": payload},
                )
            times: list[float] = []
            for i in range(writes):
                t0 = time.perf_counter()
                async with eng.begin() as c:
                    r = await c.execute(
                        text(
                            "UPDATE strategy_states SET state = CAST(:j AS jsonb),"
                            " version = version + 1, updated_at = now()"
                            " WHERE session_id = :s AND strategy = :st AND version = :v"
                        ),
                        {"j": payload, "s": sid, "st": strat, "v": i + 1},
                    )
                    if r.rowcount != 1:
                        raise RuntimeError("optimistic write did not match exactly one row")
                times.append((time.perf_counter() - t0) * 1000)
            async with eng.connect() as c:
                size = (
                    await c.execute(
                        text(
                            "SELECT pg_column_size(state) FROM strategy_states"
                            " WHERE session_id = :s AND strategy = :st"
                        ),
                        {"s": sid, "st": strat},
                    )
                ).scalar_one()
            times.sort()
            row = {
                "d": d,
                "json_text_bytes": len(payload),
                "pg_column_size": int(size),
                "writes": writes,
                "write_txn_ms_p50": round(statistics.median(times), 2),
                "write_txn_ms_p95": round(pct(times, 0.95), 2),
            }
            print(json.dumps(row))
            out.append(row)
    finally:
        async with eng.begin() as c:
            await c.execute(text("DELETE FROM sessions WHERE id = :s"), {"s": sid})
        await eng.dispose()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dims", type=int, nargs="+", default=[64, 128])
    ap.add_argument("--writes", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = asyncio.run(run(args.dims, args.writes))
    url = database_url_from_env()
    result = {
        "script": "scripts/bench/state_persistence_bench.py",
        "database_host": url.rsplit("@", 1)[-1],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "results": rows,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
