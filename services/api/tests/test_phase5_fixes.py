"""Regression tests for the Phase 4 review findings owned by the API (docs/review/findings.md).

COR-01 version flip without restart, COR-02 deactivated items, COR-03 the Lab's active entry,
SEC-P4-01 event-loop safety and work caps, SEC-P4-02 served checks for swipe / feed, SEC-P4-03
the ops surface, UX4-01 the family cap. COR-07 (contract bounds) is covered by
``test_openapi_equivalence.py``.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import threading
import time
import uuid
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from sqlalchemy import text

from tastegraph_api import service as service_module
from tastegraph_api.catalog_store import LoadedCatalog, family_key
from tastegraph_api.compute import ComputePool, SessionLocks
from tastegraph_api.dev_seed import seed_embedding_version
from tastegraph_api.problems import ProblemError
from tastegraph_api.ratelimit import TokenBucketLimiter
from tastegraph_api.schemas import EmbeddingModelName
from tastegraph_api.serving import FAMILY_CAP, recommend_page
from tastegraph_ml import (
    CatalogView,
    LoggedEvent,
    Scored,
    SelectionSlot,
    TastegraphMLError,
    event_from_dict,
    load_state,
    replay,
)
from tastegraph_ml.strategies.random_baseline import RandomStrategy
from tastegraph_ml.testing import synthetic_catalog

pytestmark = pytest.mark.anyio

METRICS_AUTH = {"Authorization": "Bearer test-metrics-token"}  # conftest METRICS_TOKEN


# ------------------------------------------------------------------------------- helpers


def _cat(api: Any) -> LoadedCatalog:
    cat = api.runtime.catalogs.get(EmbeddingModelName.SIGLIP2_BASE)
    assert cat is not None
    return cat


async def _sql(api: Any, sql: str, **params: Any) -> list[Any]:
    async with api.runtime.engine.begin() as conn:
        result = await conn.execute(text(sql), params)
        return list(result.all()) if result.returns_rows else []


async def _post(api: Any, sid: str, auth: dict[str, str], event: dict[str, Any]) -> Any:
    return await api.http.post(
        f"/v1/sessions/{sid}/events",
        json={"event": event},
        headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
    )


async def _swipe_served(
    api: Any, sid: str, auth: dict[str, str], n: int, verdict: str = "like"
) -> list[str]:
    """Swipe ``n`` served cards (like); returns their ids."""
    done: list[str] = []
    while len(done) < n:
        sel = await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)
        assert sel.status_code == 200, sel.text
        item = sel.json()["items"][0]["item"]["id"]
        resp = await _post(api, sid, auth, {"kind": "swipe", "item_id": item, "verdict": verdict})
        assert resp.status_code == 201, resp.text
        done.append(item)
    return done


async def _answer_pair(api: Any, sid: str, auth: dict[str, str]) -> None:
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=pair", headers=auth)).json()
    left, right = (i["item"]["id"] for i in sel["items"][:2])
    event = {"kind": "pair", "left_id": left, "right_id": right, "outcome": "left"}
    assert (await _post(api, sid, auth, event)).status_code == 201


async def _answer_grid(api: Any, sid: str, auth: dict[str, str]) -> None:
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=grid&k=6", headers=auth)).json()
    shown = [i["item"]["id"] for i in sel["items"]]
    event = {"kind": "grid", "shown_ids": shown, "picked_ids": shown[:2]}
    assert (await _post(api, sid, auth, event)).status_code == 201


async def _stored_equals_replay(api: Any, sid: str, strategy: str) -> bool:
    rows = await _sql(
        api,
        "SELECT state FROM strategy_states WHERE session_id = :sid AND strategy = :s",
        sid=uuid.UUID(sid),
        s=strategy,
    )
    log = await _sql(
        api,
        "SELECT seq, payload FROM events WHERE session_id = :sid ORDER BY seq",
        sid=uuid.UUID(sid),
    )
    sess = await _sql(api, "SELECT seed FROM sessions WHERE id = :sid", sid=uuid.UUID(sid))
    view = _cat(api).view
    stored = load_state(rows[0].state, view)
    events = [LoggedEvent(int(r.seq), event_from_dict(r.payload)) for r in log]
    rebuilt = replay(api.runtime.service.strategy(strategy), view, int(sess[0].seed), events)
    return bool(rebuilt.to_dict() == stored.to_dict())


def _version_two(n: int = 60, *, drop: tuple[str, ...] = ()) -> CatalogView:
    """A re-embedding of the synthetic catalog: same item ids, new vectors, version ``v2``."""
    base = synthetic_catalog(n=n, seed=1)
    keep = [i for i, item in enumerate(base.item_ids) if item not in drop]
    return CatalogView.from_arrays(
        item_ids=[base.item_ids[i] for i in keep],
        embeddings=base.embeddings[keep],
        reduced=base.reduced[keep],
        umap_xy=base.umap_xy[keep],
        cluster_labels=base.cluster_labels[keep],
        medoid_indices=[i for i, k in enumerate(keep) if k < 4],
        categories=[base.categories[i] for i in keep],
        embedding_model=base.embedding_model,
        embedding_model_version="v2",
        projection_version="synthetic-p2",
    )


# -------------------------------------------------------------------- COR-01: version flip


async def test_cor01_session_survives_a_version_flip_without_restart(
    make_client: Any, fresh_database: Any
) -> None:
    url = await fresh_database()
    api = await make_client(
        database_url=url,
        default_strategy="bayes_bt",
        strict_served_check=True,
        catalog_refresh_s=0.05,
    )
    sid, auth = await api.new_session(seed=11)
    liked = await _swipe_served(api, sid, auth, 4)
    await _answer_pair(api, sid, auth)
    assert _cat(api).model_version == "v1"

    await seed_embedding_version(api.runtime.engine, _version_two())
    await asyncio.sleep(0.1)
    # The periodic check runs on a request: it starts the reload in the background, the swap
    # is atomic. No restart.
    assert (await api.http.get("/v1/health")).status_code == 200
    assert (await api.http.get("/v1/catalog/map")).status_code == 200
    await api.runtime.catalogs.wait_for_reload()
    assert _cat(api).model_version == "v2"

    session = await api.http.get(f"/v1/sessions/{sid}", headers=auth)
    assert session.status_code == 200, session.text
    assert session.json()["embedding"]["model_version"] == "v2"
    row = await _sql(
        api, "SELECT embedding_model_version FROM sessions WHERE id = :sid", sid=uuid.UUID(sid)
    )
    assert row[0].embedding_model_version == "v2"  # migrated
    profile = await api.http.get(f"/v1/sessions/{sid}/profile", headers=auth)
    assert profile.status_code == 200, profile.text
    reacted = {r["item_id"] for r in profile.json()["reactions"]}
    assert set(liked) <= reacted  # old evidence replayed into the new version
    for path in ("next?mode=swipe", "recommendations?n=12"):
        resp = await api.http.get(f"/v1/sessions/{sid}/{path}", headers=auth)
        assert resp.status_code == 200, (path, resp.text)
    assert await _swipe_served(api, sid, auth, 1)
    assert await _stored_equals_replay(api, sid, "bayes_bt")


async def test_cor01_a_stale_replica_does_not_migrate_a_session_back(
    make_client: Any, fresh_database: Any
) -> None:
    url = await fresh_database()
    fresh = await make_client(database_url=url, catalog_refresh_s=0.05)
    stale = await make_client(database_url=url, catalog_refresh_s=0)  # never checks by itself
    sid, auth = await fresh.new_session(seed=5)
    assert (await stale.http.get(f"/v1/sessions/{sid}", headers=auth)).status_code == 200
    await seed_embedding_version(fresh.runtime.engine, _version_two())
    await asyncio.sleep(0.1)
    assert (await fresh.http.get("/v1/catalog/map")).status_code == 200  # starts the reload
    await fresh.runtime.catalogs.wait_for_reload()
    assert _cat(fresh).model_version == "v2"
    assert _cat(stale).model_version == "v1"
    assert (await fresh.http.get(f"/v1/sessions/{sid}", headers=auth)).status_code == 200

    resp = await stale.http.get(f"/v1/sessions/{sid}", headers=auth)
    assert resp.status_code == 503, resp.text
    assert resp.headers["retry-after"] == "1"
    row = await _sql(
        fresh, "SELECT embedding_model_version FROM sessions WHERE id = :sid", sid=uuid.UUID(sid)
    )
    assert row[0].embedding_model_version == "v2"  # not moved back to v1
    await stale.runtime.catalogs.wait_for_reload()  # the 503 started the reload
    resp = await stale.http.get(f"/v1/sessions/{sid}", headers=auth)
    assert resp.status_code == 200, resp.text
    assert resp.json()["embedding"]["model_version"] == "v2"


async def test_cor01_items_missing_from_the_new_version_are_dropped_from_the_replay(
    make_client: Any, fresh_database: Any
) -> None:
    url = await fresh_database()
    api = await make_client(database_url=url, default_strategy="rocchio_mmr", catalog_refresh_s=0)
    sid, auth = await api.new_session(seed=3)
    view = _cat(api).view
    gone, kept = view.item_ids[10], view.item_ids[11]
    for item in (gone, kept):
        assert (await api.swipe(sid, auth, item)).status_code == 201
    undo = await api.http.patch(  # an undo of an event that the new version cannot replay
        f"/v1/sessions/{sid}/profile",
        json={"edits": [{"kind": "remove_item", "item_id": gone}]},
        headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
    )
    assert undo.status_code == 200, undo.text
    undo = await api.http.patch(
        f"/v1/sessions/{sid}/profile",
        json={"edits": [{"kind": "undo", "target_seq": 3}]},
        headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
    )
    assert undo.status_code == 200, undo.text
    await seed_embedding_version(api.runtime.engine, _version_two(drop=(gone,)))
    assert await api.runtime.catalogs.refresh(api.runtime.engine)
    profile = await api.http.get(f"/v1/sessions/{sid}/profile", headers=auth)
    assert profile.status_code == 200, profile.text
    reacted = {r["item_id"] for r in profile.json()["reactions"]}
    assert kept in reacted
    assert gone not in reacted


async def test_cor01_refresh_is_a_no_op_while_nothing_changed(api: Any) -> None:
    store = api.runtime.catalogs
    before = store.reloads
    assert not await store.refresh(api.runtime.engine)
    assert store.reloads == before


# ------------------------------------------------------------------ COR-02: inactive items


async def test_cor02_deactivated_items_replay_but_are_never_served(
    make_client: Any, fresh_database: Any
) -> None:
    url = await fresh_database()
    api = await make_client(
        database_url=url,
        default_strategy="bayes_bt",
        strict_served_check=True,
        catalog_refresh_s=0,
    )
    sid, auth = await api.new_session(seed=5)
    liked = await _swipe_served(api, sid, auth, 5)
    await _answer_pair(api, sid, auth)
    await _answer_grid(api, sid, auth)
    view_ids = list(_cat(api).view.item_ids)
    inactive = {liked[0], *[i for i in view_ids if i not in liked][:20]}
    await _sql(api, "UPDATE items SET is_active = false WHERE id = ANY(:ids)", ids=sorted(inactive))

    restarted = await make_client(
        database_url=url,
        default_strategy="bayes_bt",
        strict_served_check=True,
        catalog_refresh_s=0,
    )
    assert _cat(restarted).inactive == frozenset(inactive)
    session = await restarted.http.get(f"/v1/sessions/{sid}", headers=auth)
    assert session.status_code == 200, session.text
    profile = await restarted.http.get(f"/v1/sessions/{sid}/profile", headers=auth)
    assert profile.status_code == 200, profile.text
    assert liked[0] in {r["item_id"] for r in profile.json()["reactions"]}  # evidence kept
    served: set[str] = set()
    for mode, k in (("swipe", 3), ("pair", 3), ("grid", 12), ("feed", 12)):
        resp = await restarted.http.get(f"/v1/sessions/{sid}/next?mode={mode}&k={k}", headers=auth)
        assert resp.status_code == 200, (mode, resp.text)
        items = resp.json()["items"]
        assert items, mode
        served |= {i["item"]["id"] for i in items}
    recs = await restarted.http.get(f"/v1/sessions/{sid}/recommendations?n=30", headers=auth)
    assert recs.status_code == 200, recs.text
    assert len(recs.json()["items"]) == 30
    served |= {i["item"]["id"] for i in recs.json()["items"]}
    lab = await restarted.http.post(f"/v1/sessions/{sid}/lab", json={"n": 30}, headers=auth)
    assert lab.status_code == 200, lab.text
    for entry in lab.json()["results"]:
        served |= {i["item"]["id"] for i in entry["items"]}
    assert not served & inactive
    cmap = (await restarted.http.get("/v1/catalog/map")).json()
    assert not set(cmap["item_ids"]) & inactive
    assert len(cmap["item_ids"]) == len(view_ids) - len(inactive)
    assert await _stored_equals_replay(restarted, sid, "bayes_bt")


async def test_cor02_hot_deactivation_drops_inactive_items_from_memoised_pages(
    make_client: Any, fresh_database: Any
) -> None:
    url = await fresh_database()
    api = await make_client(database_url=url, catalog_refresh_s=0)
    sid, auth = await api.new_session(seed=9)
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
    recs = (await api.http.get(f"/v1/sessions/{sid}/recommendations?n=12", headers=auth)).json()
    off = {sel["items"][0]["item"]["id"], recs["items"][0]["item"]["id"]}
    await _sql(api, "UPDATE items SET is_active = false WHERE id = ANY(:ids)", ids=sorted(off))
    assert await api.runtime.catalogs.refresh(api.runtime.engine)  # no restart
    again = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
    assert not {i["item"]["id"] for i in again["items"]} & off
    page = (await api.http.get(f"/v1/sessions/{sid}/recommendations?n=12", headers=auth)).json()
    assert not {i["item"]["id"] for i in page["items"]} & off


async def test_cor02_get_session_reports_an_unrebuildable_state_like_the_other_endpoints(
    api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sid, auth = await api.new_session()
    assert (await api.swipe(sid, auth, _cat(api).view.item_ids[0])).status_code == 201
    await _sql(
        api,
        "UPDATE strategy_states SET state = CAST(:bad AS jsonb) WHERE session_id = :sid",
        bad=json.dumps({"schema": "unusable"}),
        sid=uuid.UUID(sid),
    )

    def broken(*_: Any) -> Any:
        raise TastegraphMLError("log cannot be replayed")

    monkeypatch.setattr(service_module, "replay_log", broken)
    for path in ("", "/profile"):
        resp = await api.http.get(f"/v1/sessions/{sid}{path}", headers=auth)
        assert resp.status_code == 503, (path, resp.text)
        assert resp.json()["type"].endswith(":unavailable")


async def test_cor02_read_requests_repair_the_snapshot_once(api: Any) -> None:
    sid, auth = await api.new_session()
    assert (await api.swipe(sid, auth, _cat(api).view.item_ids[0])).status_code == 201
    await _sql(
        api,
        "UPDATE strategy_states SET state = CAST(:bad AS jsonb) WHERE session_id = :sid",
        bad=json.dumps({"schema": "unusable"}),
        sid=uuid.UUID(sid),
    )
    before = (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).json()["state_version"]
    assert (await api.http.get(f"/v1/sessions/{sid}/profile", headers=auth)).status_code == 200
    assert await _stored_equals_replay(api, sid, "random")  # written back
    after = (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).json()["state_version"]
    assert after == before  # a repair is not a new state version


# ------------------------------------------------------------- COR-03: the Lab active entry


@pytest.mark.parametrize("seed", [7, 8, 9])
async def test_cor03_lab_active_entry_is_the_served_page(make_client: Any, seed: int) -> None:
    api = await make_client(default_strategy="bayes_bt")
    sid, auth = await api.new_session(seed=seed)
    for item in _cat(api).view.item_ids[:6]:
        assert (await api.swipe(sid, auth, item)).status_code == 201
    recs = await api.http.get(
        f"/v1/sessions/{sid}/recommendations?n=12&diversity=0.3000004", headers=auth
    )
    assert recs.status_code == 200
    assert recs.json()["diversity"] == 0.3  # quantized like the Lab's key
    served = [i["item"]["id"] for i in recs.json()["items"]]
    lab = await api.http.post(
        f"/v1/sessions/{sid}/lab", json={"n": 12, "diversity": 0.3}, headers=auth
    )
    assert lab.status_code == 200, lab.text
    results = {r["strategy"]: r for r in lab.json()["results"]}
    active = results["bayes_bt"]
    assert active["active"]
    assert [i["item"]["id"] for i in active["items"]] == served
    assert active["overlap_with_active"] == 1.0
    for name, entry in results.items():
        ids = {i["item"]["id"] for i in entry["items"]}
        expected = round(len(ids & set(served)) / len(ids), 6) if ids else 0.0
        assert entry["overlap_with_active"] == expected, name
    # a smaller page is the prefix of the same memoised page
    lab6 = await api.http.post(
        f"/v1/sessions/{sid}/lab", json={"n": 6, "diversity": 0.3}, headers=auth
    )
    assert [i["item"]["id"] for i in lab6.json()["results"][0]["items"]] == served[:6]


# -------------------------------------------------------------- SEC-P4-01: event-loop safety


class _BlockingRandom(RandomStrategy):
    """The random baseline whose ``profile`` / ``recommend`` block for 150 ms (a heavy session)."""

    def profile(self, state: Any) -> Any:
        time.sleep(0.15)
        return super().profile(state)

    def recommend(self, state: Any, n: int, diversity: float) -> Any:
        time.sleep(0.15)
        return super().recommend(state, n, diversity)


async def test_sec_p4_01_a_hammered_session_does_not_block_the_event_loop(
    make_client: Any,
) -> None:
    api = await make_client(strategy_workers=2, strategy_queue=8)
    svc = api.runtime.service
    svc._strategies["random"] = _BlockingRandom()
    svc._vocab_of["random"] = None
    sid, auth = await api.new_session()
    other, other_auth = await api.new_session()
    stop = asyncio.Event()

    async def hammer() -> None:
        while not stop.is_set():
            await api.http.get(f"/v1/sessions/{sid}/profile", headers=auth)

    async def probe(path: str, headers: dict[str, str]) -> list[float]:
        samples: list[float] = []
        await asyncio.sleep(0.05)
        while not stop.is_set():
            start = time.perf_counter()
            resp = await api.http.get(path, headers=headers)
            samples.append((time.perf_counter() - start) * 1000)
            assert resp.status_code == 200
            await asyncio.sleep(0.01)
        return samples

    hammers = [asyncio.create_task(hammer()) for _ in range(3)]
    health = asyncio.create_task(probe("/v1/health", {}))
    session = asyncio.create_task(probe(f"/v1/sessions/{other}/next?mode=swipe", other_auth))
    await asyncio.sleep(1.5)
    stop.set()
    await asyncio.gather(*hammers)
    health_ms, session_ms = await health, await session
    p95 = statistics.quantiles(health_ms, n=20)[-1]
    # Inline (before the fix) every /health waited for a 150 ms profile call: p95 >= 150 ms.
    assert p95 < 50, (p95, len(health_ms))
    # The hammered session holds at most one worker (session lock): the other session is served.
    assert len(session_ms) >= 5
    assert statistics.median(session_ms) < 100, session_ms
    assert svc.pool.peak <= 2 + 8


async def test_sec_p4_01_requests_of_one_session_compute_one_at_a_time(make_client: Any) -> None:
    api = await make_client(strategy_workers=4, strategy_queue=8)
    svc = api.runtime.service
    svc._strategies["random"] = _BlockingRandom()
    svc._vocab_of["random"] = None
    sid, auth = await api.new_session()
    svc.pool.peak = 0
    url = f"/v1/sessions/{sid}/profile"
    responses = await asyncio.gather(*(api.http.get(url, headers=auth) for _ in range(3)))
    assert [r.status_code for r in responses] == [200, 200, 200]
    assert svc.pool.peak == 1  # serialised by the session lock, never 3 workers at once
    other, other_auth = await api.new_session()
    svc.pool.peak = 0
    both = await asyncio.gather(
        api.http.get(url, headers=auth),
        api.http.get(f"/v1/sessions/{other}/profile", headers=other_auth),
    )
    assert [r.status_code for r in both] == [200, 200]
    assert svc.pool.peak == 2  # two sessions do run in parallel


async def test_sec_p4_01_pool_sheds_with_503_when_full() -> None:
    pool = ComputePool(workers=1, queue=0)
    release = threading.Event()
    loop = asyncio.get_running_loop()
    started = asyncio.Event()

    def block() -> int:
        loop.call_soon_threadsafe(started.set)
        release.wait(5)
        return 1

    first = asyncio.create_task(pool.run(block))
    try:
        await started.wait()
        with pytest.raises(ProblemError) as exc:
            await asyncio.wait_for(pool.run(lambda: 2), timeout=1)
        assert exc.value.status == 503
        assert exc.value.headers == {"Retry-After": "1"}
    finally:
        release.set()
    assert await first == 1
    await asyncio.sleep(0.01)
    assert pool.admitted == 0
    assert await pool.run(lambda: 3) == 3
    pool.close()


async def test_sec_p4_01_session_lock_serialises_and_caps_waiters() -> None:
    locks = SessionLocks(max_waiters=1)
    order: list[str] = []
    gate = asyncio.Event()

    async def first() -> None:
        async with locks.hold("s"):
            order.append("first-in")
            await gate.wait()
            order.append("first-out")

    async def second() -> None:
        async with locks.hold("s"):
            order.append("second-in")

    t1 = asyncio.create_task(first())
    await asyncio.sleep(0)
    t2 = asyncio.create_task(second())
    await asyncio.sleep(0)

    async def third() -> None:
        async with locks.hold("s"):
            pass  # pragma: no cover

    with pytest.raises(ProblemError) as exc:
        await asyncio.wait_for(third(), timeout=1)
    assert exc.value.status == 429
    async with locks.hold("other"):  # another session is never blocked
        order.append("other")
    gate.set()
    await asyncio.gather(t1, t2)
    assert order == ["first-in", "other", "first-out", "second-in"]
    assert len(locks) == 0


async def test_sec_p4_01_grid_k_and_shown_ids_are_capped_at_12(api: Any) -> None:
    sid, auth = await api.new_session()
    assert (
        await api.http.get(f"/v1/sessions/{sid}/next?mode=grid&k=12", headers=auth)
    ).status_code == 200
    resp = await api.http.get(f"/v1/sessions/{sid}/next?mode=grid&k=13", headers=auth)
    assert resp.status_code == 422
    ids = list(_cat(api).view.item_ids[:13])
    resp = await _post(api, sid, auth, {"kind": "grid", "shown_ids": ids, "picked_ids": ids[:1]})
    assert resp.status_code == 422
    assert resp.json()["type"].endswith(":validation")  # schema bound, not "not served"
    assert "shown_ids" in json.dumps(resp.json()["errors"])


async def test_sec_p4_01_evidence_cap(make_client: Any) -> None:
    api = await make_client(max_session_evidence=10)
    sid, auth = await api.new_session()
    ids = _cat(api).view.item_ids
    for item in ids[:10]:
        assert (await api.swipe(sid, auth, item)).status_code == 201
    resp = await api.swipe(sid, auth, ids[10])
    assert resp.status_code == 422
    assert resp.json()["type"].endswith(":session-event-limit")
    # reads still work on a full session
    assert (await api.http.get(f"/v1/sessions/{sid}/profile", headers=auth)).status_code == 200


async def test_sec_p4_01_state_reads_cost_rate_limit_tokens_in_proportion_to_the_log(
    make_client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = await make_client(rate_limit_per_s=0.001, rate_limit_burst=1000)
    sid, auth = await api.new_session()
    for item in _cat(api).view.item_ids[:10]:
        assert (await api.swipe(sid, auth, item)).status_code == 201
    monkeypatch.setattr(service_module, "WORK_EVENTS_PER_TOKEN", 1)
    buckets = api.runtime.limiter._buckets

    def tokens() -> float:
        return float(next(iter(buckets.values()))[0])

    before = tokens()
    assert (await api.http.get("/v1/health")).status_code == 200  # exempt: free
    assert (await api.http.get(f"/v1/items/{_cat(api).view.item_ids[0]}")).status_code == 200
    plain = before - tokens()
    before = tokens()
    assert (await api.http.get(f"/v1/sessions/{sid}/profile", headers=auth)).status_code == 200
    heavy = before - tokens()
    assert plain == pytest.approx(1.0, abs=0.01)
    assert heavy == pytest.approx(1.0 + 10.0, abs=0.01)  # 1 + 10 logged events / 1


def test_sec_p4_01_charge_lets_the_bucket_go_negative() -> None:
    now = [0.0]
    limiter = TokenBucketLimiter(1.0, 5, clock=lambda: now[0])
    assert limiter.hit("k").allowed
    limiter.charge("k", 20)
    assert not limiter.hit("k").allowed  # -5 (floored at -burst)
    now[0] = 6.5  # -5 + 6.5 tokens
    assert limiter.hit("k").allowed


# ---------------------------------------------------------- SEC-P4-02: served swipe / feed


async def test_sec_p4_02_swipes_must_answer_a_served_card_once(make_client: Any) -> None:
    api = await make_client(strict_served_check=True)
    sid, auth = await api.new_session()
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
    served = [i["item"]["id"] for i in sel["items"]]
    unserved = next(i for i in _cat(api).view.item_ids if i not in served)
    like = {"kind": "swipe", "item_id": served[0], "verdict": "like"}
    first = await _post(api, sid, auth, like)
    assert first.status_code == 201
    again = await _post(api, sid, auth, like)
    assert again.status_code == 422
    assert again.json()["type"].endswith(":not-served")
    stranger = await _post(api, sid, auth, {**like, "item_id": unserved})
    assert stranger.status_code == 422
    # undo, then answer again: allowed
    undo = await api.http.patch(
        f"/v1/sessions/{sid}/profile",
        json={"edits": [{"kind": "undo", "target_seq": first.json()["seq"]}]},
        headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
    )
    assert undo.status_code == 200, undo.text
    assert (await _post(api, sid, auth, {**like, "verdict": "dislike"})).status_code == 201
    progress = (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).json()["progress"]
    assert progress["stages"][0]["completed"] == 1


async def test_sec_p4_02_feed_events_must_answer_a_recommended_item(make_client: Any) -> None:
    api = await make_client(strict_served_check=True)
    sid, auth = await api.new_session()
    # n=24: the whole memoised (served) page, so `never` really was never recommended
    recs = (await api.http.get(f"/v1/sessions/{sid}/recommendations?n=24", headers=auth)).json()
    rec_ids = [i["item"]["id"] for i in recs["items"]]
    never = next(i for i in _cat(api).view.item_ids if i not in rec_ids)
    assert (
        await _post(api, sid, auth, {"kind": "feed", "item_id": never, "verdict": "save"})
    ).status_code == 422
    like = {"kind": "feed", "item_id": rec_ids[0], "verdict": "like"}
    assert (await _post(api, sid, auth, like)).status_code == 201
    assert (
        await _post(api, sid, auth, {**like, "verdict": "save"})
    ).status_code == 201  # like -> save
    repeat = await _post(api, sid, auth, like)
    assert repeat.status_code == 422
    # a swipe on a recommended item is not a served swipe card
    swipe = {"kind": "swipe", "item_id": rec_ids[1], "verdict": "like"}
    assert (await _post(api, sid, auth, swipe)).status_code == 422


# ------------------------------------------------------------------ SEC-P4-03: ops surface


async def test_sec_p4_03_metrics_need_the_token(make_client: Any) -> None:
    api = await make_client()
    assert (await api.http.get("/metrics")).status_code == 404
    bad = {"Authorization": "Bearer nope"}
    assert (await api.http.get("/metrics", headers=bad)).status_code == 404
    ok = await api.http.get("/metrics", headers=METRICS_AUTH)
    assert ok.status_code == 200
    assert "tastegraph_http_request_duration_seconds" in ok.text
    unset = await make_client(metrics_token=None)
    assert (await unset.http.get("/metrics", headers=METRICS_AUTH)).status_code == 404


async def test_sec_p4_03_docs_pages_are_opt_in(make_client: Any) -> None:
    api = await make_client()
    for path in ("/docs", "/redoc"):
        assert (await api.http.get(path)).status_code == 404, path
    assert (await api.http.get("/openapi.json")).status_code == 200
    shown = await make_client(expose_docs=True)
    for path in ("/docs", "/redoc"):
        assert (await shown.http.get(path)).status_code == 200, path


async def test_sec_p4_03_readiness_is_cached(
    make_client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = await make_client(readiness_cache_s=60)
    rt = api.runtime
    calls = 0
    real = rt._check_readiness

    async def counted() -> Any:
        nonlocal calls
        calls += 1
        return await real()

    monkeypatch.setattr(rt, "_check_readiness", counted)
    for _ in range(20):
        assert (await api.http.get("/v1/ready")).status_code == 200
    assert calls == 1


# ----------------------------------------------------------------- UX4-01: product families


def test_ux4_01_family_key() -> None:
    assert family_key("Solimo", "12-inch Wall Clock") == "solimo|12 inch wall clock"
    assert family_key("Solimo", "12-inch Wall Clock") == family_key("SOLIMO ", "12-Inch wall clock")
    assert family_key("X", "Decatur Stool - Black") == family_key("X", "Decatur Stool - Oak")
    assert family_key("X", "Decatur Stool") != family_key("Y", "Decatur Stool")
    assert family_key(None, "- Black") == "|black"


class _Ranked(RandomStrategy):
    """Returns a fixed ranking (the first ``n``): a stand-in that floods one family."""

    def __init__(self, ranking: list[str]) -> None:
        self.ranking = ranking
        self.asked: list[int] = []

    def recommend(self, state: Any, n: int, diversity: float) -> Any:
        self.asked.append(n)
        return [
            Scored(item_id=i, score=float(-r), reasoning="r", slot=SelectionSlot.EXPLOIT)
            for r, i in enumerate(self.ranking[:n])
        ], state


def _families_catalog(n: int, family_of: dict[str, str]) -> LoadedCatalog:
    view = synthetic_catalog(n=n)
    families = {i: family_of.get(i, f"own|{i}") for i in view.item_ids}
    return LoadedCatalog(
        name=EmbeddingModelName.SIGLIP2_BASE, view=view, summaries={}, families=families
    )


def test_ux4_01_recommendation_pages_hold_at_most_two_of_a_family_per_24() -> None:
    view = synthetic_catalog(n=80)
    clocks = list(view.item_ids[:30])
    cat = _families_catalog(80, {i: "solimo|12 inch wall clock" for i in clocks})
    strategy = _Ranked(list(view.item_ids))
    state = strategy.init_state(view, 0)
    page = recommend_page(strategy, state, 24, 0.3, cat)
    ids = [r.item_id for r in page]
    assert len(ids) == 24
    assert sum(i in clocks for i in ids) == FAMILY_CAP
    assert ids[:2] == clocks[:2]  # rank order kept, back-filled from the next ranks
    assert ids[2:] == list(view.item_ids[30:52])
    page48 = recommend_page(strategy, state, 48, 0.3, cat)
    assert sum(r.item_id in clocks for r in page48) == 2 * FAMILY_CAP
    assert strategy.asked[0] == 24  # first call unchanged; refills only when something was cut


def test_ux4_01_without_families_the_strategy_is_called_once_with_n() -> None:
    view = synthetic_catalog(n=40)
    cat = _families_catalog(40, {})
    strategy = _Ranked(list(view.item_ids))
    page = recommend_page(strategy, strategy.init_state(view, 0), 24, 0.3, cat)
    assert [r.item_id for r in page] == list(view.item_ids[:24])
    assert strategy.asked == [24]


async def test_ux4_01_family_cap_end_to_end_and_medoids_avoid_big_families(
    make_client: Any, fresh_database: Any
) -> None:
    url = await fresh_database()
    api = await make_client(database_url=url, catalog_refresh_s=0)
    ids = list(_cat(api).view.item_ids)
    clocks = ids[:30]  # includes the 4 synthetic medoids item-0000..0003
    await _sql(
        api,
        "UPDATE items SET title = '12-inch Wall Clock', brand = 'Solimo' WHERE id = ANY(:ids)",
        ids=clocks,
    )
    restarted = await make_client(database_url=url, catalog_refresh_s=0)
    cat = _cat(restarted)
    medoids = [cat.view.item_ids[int(m)] for m in cat.view.medoid_indices]
    assert medoids
    assert not set(medoids) & set(clocks)
    assert len({int(cat.view.cluster_labels[int(m)]) for m in cat.view.medoid_indices}) == len(
        medoids
    )
    sid, auth = await restarted.new_session()
    recs = await restarted.http.get(f"/v1/sessions/{sid}/recommendations?n=24", headers=auth)
    page = [i["item"]["id"] for i in recs.json()["items"]]
    assert len(page) == 24
    assert sum(i in clocks for i in page) <= FAMILY_CAP


def test_family_keys_are_unused_by_the_view_fingerprint() -> None:
    """The family cap and medoid swap never change the persisted-state fingerprint inputs."""
    view = synthetic_catalog(n=20)
    swapped = replace(view, medoid_indices=np.array([5, 6], dtype=np.int64))
    assert swapped.fingerprint == view.fingerprint


def test_ux4_01_an_exhausted_catalog_fills_the_page_with_capped_items() -> None:
    view = synthetic_catalog(n=10)
    cat = _families_catalog(10, {i: "one|family" for i in view.item_ids[:8]})
    strategy = _Ranked(list(view.item_ids))
    page = recommend_page(strategy, strategy.init_state(view, 0), 24, 0.3, cat)
    assert [r.item_id for r in page][:4] == [*view.item_ids[:2], *view.item_ids[8:10]]
    assert len(page) == 10


async def test_sec_p4_03_an_empty_metrics_token_means_disabled(make_client: Any) -> None:
    api = await make_client(metrics_token="  ")  # noqa: S106 - blank on purpose
    assert api.runtime.settings.metrics_token is None
    assert (await api.http.get("/metrics", headers={"Authorization": "Bearer "})).status_code == 404
