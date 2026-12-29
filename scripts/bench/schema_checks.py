"""ADR-0005: functional checks of migration 0001 against a throwaway, migrated Postgres.

Reads ``TASTEGRAPH_DATABASE_URL``. Prints one ``ok``/``FAIL`` line per check, writes a JSON
summary with ``--out`` and exits non-zero on any failure. Leaves no rows behind except the 300
synthetic items/embeddings (use a throwaway database).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import sys
from pathlib import Path

from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm.exc import StaleDataError

from tastegraph_api.db import (
    Embedding,
    Event,
    Item,
    StrategyState,
    UserSession,
    create_engine,
    create_session_factory,
)
from tastegraph_api.db.vector import (
    ensure_hnsw_index,
    format_vector,
    hnsw_index_name,
    knn_statement,
)

RESULTS: list[dict[str, object]] = []


def record(label: str, ok: bool, detail: str = "") -> None:
    RESULTS.append({"check": label, "ok": ok, "detail": detail})
    print(f"{'ok  ' if ok else 'FAIL'} {label}{': ' + detail if detail else ''}")


def unit(v: list[float]) -> list[float]:
    n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v]


async def expect_fail(
    sf: async_sessionmaker[AsyncSession], sql: str, label: str, params: dict[str, object]
) -> None:
    async with sf() as s:
        try:
            await s.execute(text(sql), params)
            await s.commit()
            record(label, False, "statement succeeded")
        except (IntegrityError, DBAPIError) as e:
            record(label, True, f"rejected ({type(getattr(e, 'orig', e)).__name__})")


async def expect_ok(
    sf: async_sessionmaker[AsyncSession], sql: str, label: str, params: dict[str, object]
) -> None:
    async with sf() as s:
        try:
            await s.execute(text(sql), params)
            await s.commit()
            record(label, True)
        except (IntegrityError, DBAPIError) as e:
            record(label, False, f"rejected ({type(getattr(e, 'orig', e)).__name__})")


INSERT_EVENT = (
    "INSERT INTO events (session_id, seq, mode, kind, payload, strategy, idempotency_key,"
    " request_hash) VALUES (:sid, :seq, :mode, :kind, CAST(:payload AS jsonb), 'x', :key,"
    " '\\x00')"
)


async def main() -> int:
    eng = create_engine()
    sf = create_session_factory(eng)
    rng = random.Random(0)
    async with sf() as s:
        s.add_all([Item(id=f"I{i:04d}", title=f"item {i}", category="chair") for i in range(300)])
        await s.flush()
        for i in range(300):
            s.add(
                Embedding(
                    item_id=f"I{i:04d}",
                    model="m-a",
                    model_version="v1",
                    dim=8,
                    vec=unit([rng.gauss(0, 1) for _ in range(8)]),
                )
            )
            s.add(
                Embedding(
                    item_id=f"I{i:04d}",
                    model="m-b",
                    model_version="v1",
                    dim=5,
                    vec=unit([rng.gauss(0, 1) for _ in range(5)]),
                )
            )
        await s.commit()
    record("insert 300 items x 2 embedding spaces (dims 8 and 5)", True)

    async with eng.begin() as c:
        a = await ensure_hnsw_index(c, "m-a", "v1", 8)
        b = await ensure_hnsw_index(c, "m-b", "v1", 5)
        a2 = await ensure_hnsw_index(c, "m-a", "v1", 8)
    names_match = a == hnsw_index_name("m-a", "v1") and b == hnsw_index_name("m-b", "v1")
    record("partial HNSW indexes: python name == SQL name", names_match, f"{a}, {b}")
    record("ensure_hnsw_index is idempotent", a == a2)

    q = format_vector(unit([rng.gauss(0, 1) for _ in range(8)]))
    params = {"q": q, "model": "m-a", "model_version": "v1", "k": 10}
    async with eng.begin() as c:
        await c.execute(text("SET LOCAL enable_seqscan = off"))
        plan = (await c.execute(text("EXPLAIN " + knn_statement(8).text), params)).scalars().all()
        rows = (await c.execute(knn_statement(8), params)).all()
    record(
        "knn_statement(8) uses its partial HNSW index (enable_seqscan=off)",
        len(rows) == 10 and any(a in p for p in plan),
        " | ".join(p.strip() for p in plan[:2]),
    )

    await expect_fail(
        sf,
        "INSERT INTO embeddings (item_id, model, model_version, dim, vec)"
        " VALUES ('I0000', 'm-c', 'v1', 3, '[1,0,0,0]')",
        "dim mismatch rejected",
        {},
    )
    await expect_fail(
        sf,
        "INSERT INTO embeddings (item_id, model, model_version, dim, vec)"
        " VALUES ('I0000', 'm-a', 'v1', 8, '[1,0,0,0,0,0,0,0]')",
        "duplicate (item, model, version) rejected",
        {},
    )

    async with sf() as s:
        us = UserSession(
            resume_token_hash=hashlib.sha256(b"token").digest(),
            strategy="rocchio_mmr",
            embedding_model="m-a",
            embedding_model_version="v1",
            seed=42,
        )
        s.add(us)
        await s.flush()
        sid = us.id
        s.add(
            StrategyState(session_id=sid, strategy="rocchio_mmr", schema_version=1, state={"v": 1})
        )
        s.add(
            Event(
                session_id=sid,
                seq=1,
                mode="swipe",
                kind="swipe",
                payload={"kind": "swipe", "item_id": "I0001", "verdict": "like"},
                strategy="rocchio_mmr",
                idempotency_key="k1",
                request_hash=hashlib.sha256(b"p").digest(),
                latency_ms=1.5,
            )
        )
        s.add(
            Event(
                session_id=sid,
                seq=2,
                mode=None,
                kind="mute_facet",
                payload={"kind": "mute_facet", "facet_id": "f1"},
                strategy="rocchio_mmr",
                idempotency_key="k2",
                request_hash=hashlib.sha256(b"q").digest(),
            )
        )
        await s.commit()
    record("session + state + 2 events inserted via ORM", True)

    ev = {"sid": sid}
    await expect_fail(
        sf, "UPDATE events SET payload = '{}'::jsonb WHERE seq = 1", "UPDATE on events rejected", {}
    )
    await expect_fail(
        sf,
        INSERT_EVENT,
        "reused idempotency key rejected",
        ev | {"seq": 3, "mode": "swipe", "kind": "swipe", "payload": "{}", "key": "k1"},
    )
    await expect_fail(
        sf,
        INSERT_EVENT,
        "mode/kind mismatch rejected",
        ev | {"seq": 3, "mode": "pair", "kind": "swipe", "payload": "{}", "key": "k3"},
    )
    await expect_fail(
        sf,
        INSERT_EVENT,
        "unknown kind rejected",
        ev | {"seq": 3, "mode": None, "kind": "teleport", "payload": "{}", "key": "k4"},
    )
    await expect_fail(
        sf,
        INSERT_EVENT,
        "undo with a mode rejected",
        ev | {"seq": 3, "mode": "swipe", "kind": "undo", "payload": "{}", "key": "k5"},
    )
    await expect_ok(
        sf,
        INSERT_EVENT,
        "unmute_facet accepted (mode NULL)",
        ev
        | {
            "seq": 3,
            "mode": None,
            "kind": "unmute_facet",
            "payload": json.dumps({"kind": "unmute_facet", "facet_id": "f1"}),
            "key": "k6",
        },
    )
    await expect_ok(
        sf,
        INSERT_EVENT,
        "undo accepted (mode NULL)",
        ev
        | {
            "seq": 4,
            "mode": None,
            "kind": "undo",
            "payload": json.dumps({"kind": "undo", "target_seq": 1}),
            "key": "k7",
        },
    )

    served = {
        "kind": "served",
        "call": "select_next",
        "mode": "pair",
        "strategy": "random",
        "item_ids": ["I0001", "I0002"],
        "k": 1,
        "diversity": None,
    }
    await expect_ok(
        sf,
        INSERT_EVENT,
        "served accepted (mode = served mode)",
        ev
        | {"seq": 5, "mode": "pair", "kind": "served", "payload": json.dumps(served), "key": "k8"},
    )
    await expect_fail(
        sf,
        INSERT_EVENT,
        "served without a mode rejected",
        ev | {"seq": 6, "mode": None, "kind": "served", "payload": json.dumps(served), "key": "k9"},
    )

    await expect_fail(
        sf,
        INSERT_EVENT,
        "interaction kind with a NULL mode rejected",
        ev | {"seq": 6, "mode": None, "kind": "swipe", "payload": "{}", "key": "k10"},
    )

    async with sf() as s1, sf() as s2:
        r1 = (
            await s1.execute(select(StrategyState).where(StrategyState.session_id == sid))
        ).scalar_one()
        r2 = (
            await s2.execute(select(StrategyState).where(StrategyState.session_id == sid))
        ).scalar_one()
        r1.state = {"v": 2}
        await s1.commit()
        r2.state = {"v": 3}
        try:
            await s2.commit()
            record("optimistic concurrency: stale write rejected", False, "accepted")
        except StaleDataError:
            record("optimistic concurrency: stale write rejected", True, "StaleDataError")
    async with sf() as s:
        v = (
            await s.execute(select(StrategyState.version).where(StrategyState.session_id == sid))
        ).scalar_one()
    record("strategy_states.version == 2 after one successful write", v == 2, f"version={v}")

    async with sf() as s:
        await s.execute(text("DELETE FROM sessions WHERE id = :i"), {"i": sid})
        await s.commit()
        n = (await s.execute(text("SELECT count(*) FROM events"))).scalar_one()
    record("session delete cascades to events", n == 0, f"remaining events={n}")
    await eng.dispose()
    return 0 if all(r["ok"] for r in RESULTS) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    code = asyncio.run(main())
    args.out.write_text(
        json.dumps({"script": "scripts/bench/schema_checks.py", "checks": RESULTS}, indent=2) + "\n"
    )
    sys.exit(code)
