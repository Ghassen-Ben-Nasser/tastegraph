"""Regression tests of the Phase 2 review fixes in the API area.

* P2-COR-01: the Lab comparison reads its cache once (an eviction between the range choice
  and the worker must not turn into a 503 or a wrong ranking).
* P2-COR-02: the Lab log tail is bounded by the active state's ``event_count``.
* P2-COR-03: evidence landing exactly on the event cap with ``next_mode`` is accepted.
* SEC-P2-01: ``diversity`` quantization, the Lab rate bucket and load shedding of the Lab pool.
"""

from __future__ import annotations

import asyncio
import threading
import uuid
from typing import Any

import pytest
from sqlalchemy import text

from tastegraph_api.insights import quantize_diversity
from tastegraph_api.schemas import EmbeddingModelName

pytestmark = pytest.mark.anyio


async def _swipe_served(api: Any, sid: str, auth: dict[str, str], n: int) -> None:
    for _ in range(n):
        sel = await api.http.get(
            f"/v1/sessions/{sid}/next", params={"mode": "swipe", "k": 1}, headers=auth
        )
        assert sel.status_code == 200, sel.text
        item = sel.json()["items"][0]["item"]["id"]
        resp = await api.swipe(sid, auth, item)
        assert resp.status_code == 201, resp.text


async def _log_len(api: Any, sid: str) -> int:
    async with api.runtime.engine.connect() as conn:
        return int(
            (
                await conn.execute(
                    text("SELECT count(*) FROM events WHERE session_id = :s"),
                    {"s": uuid.UUID(sid)},
                )
            ).scalar_one()
        )


def _ids(result: dict[str, Any]) -> list[str]:
    return [i["item"]["id"] for i in result["items"]]


# ------------------------------------------------------------------------------ P2-COR-01


async def test_lab_compare_survives_a_cache_eviction_between_phases(api: Any) -> None:
    sid, auth = await api.new_session(strategy="random")
    await _swipe_served(api, sid, auth, 3)
    url = f"/v1/sessions/{sid}/lab"
    body = {"strategies": ["rocchio_mmr"], "n": 6}
    assert (await api.http.post(url, json=body, headers=auth)).status_code == 200
    await _swipe_served(api, sid, auth, 3)

    ins = api.runtime.insights
    real_state = ins.cache.state
    calls = {"n": 0}

    def evicted_after_first_read(key: tuple[str, ...]) -> Any:
        calls["n"] += 1
        return real_state(key) if calls["n"] == 1 else None

    ins.cache.state = evicted_after_first_read
    try:
        warm = await api.http.post(url, json=body, headers=auth)
    finally:
        ins.cache.state = real_state
    assert warm.status_code == 200, warm.text
    assert warm.json()["results"][0]["replayed_events"] == 6  # caught up, not replayed

    ins.cache = type(ins.cache)(256)  # cold cache: the ground truth
    cold = await api.http.post(url, json=body, headers=auth)
    assert cold.status_code == 200, cold.text
    assert cold.json()["results"][0]["replayed_events"] == cold.json()["event_count"]
    assert _ids(warm.json()["results"][0]) == _ids(cold.json()["results"][0])


# ------------------------------------------------------------------------------ P2-COR-02


async def test_lab_compare_ignores_log_rows_newer_than_the_active_state(make_client: Any) -> None:
    # The racing writer is a second app on the same database (another worker process): within
    # one process the per-session lock (SEC-P4-01) serialises the two requests.
    api = await make_client()
    other = await make_client()
    sid, auth = await api.new_session(strategy="random")
    await _swipe_served(api, sid, auth, 3)
    url = f"/v1/sessions/{sid}/lab"
    body = {"strategies": ["rocchio_mmr"], "n": 6}
    assert (await api.http.post(url, json=body, headers=auth)).status_code == 200
    await _swipe_served(api, sid, auth, 1)

    svc = api.runtime.service
    real_decode = svc._decode
    items = list(api.runtime.catalogs.get(EmbeddingModelName.SIGLIP2_BASE).view.item_ids)

    async def decode_then_race(*args: Any, **kwargs: Any) -> Any:
        svc._decode = real_decode  # once: the racing writer decodes normally
        state = await real_decode(*args, **kwargs)
        # a POST /events commits after lab_compare read the active state
        for item in items[-2:]:
            assert (await other.swipe(sid, auth, item)).status_code == 201
        return state

    svc._decode = decode_then_race
    try:
        resp = await api.http.post(url, json=body, headers=auth)
    finally:
        svc._decode = real_decode
    assert resp.status_code == 200, resp.text
    count = resp.json()["event_count"]
    assert await _log_len(api, sid) == count + 2
    cached = api.runtime.insights.cache.state((sid, "rocchio_mmr", _version(api)))
    assert cached is not None
    assert cached.event_count == count


def _version(api: Any) -> str:
    cat = api.runtime.catalogs.get(EmbeddingModelName.SIGLIP2_BASE)
    assert cat is not None
    version: str = cat.model_version
    return version


# ------------------------------------------------------------------------------ P2-COR-03


async def test_evidence_on_the_cap_with_next_mode_is_accepted(make_client: Any) -> None:
    api = await make_client(max_session_events=10)
    sid, auth = await api.new_session()
    cat = api.runtime.catalogs.get(EmbeddingModelName.SIGLIP2_BASE)
    ids = list(cat.view.item_ids)
    for item in ids[:9]:
        assert (await api.swipe(sid, auth, item)).status_code == 201
    resp = await api.http.post(
        f"/v1/sessions/{sid}/events",
        json={"event": {"kind": "swipe", "item_id": ids[9], "verdict": "like"}},
        params={"next_mode": "swipe"},
        headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
    )
    assert resp.status_code == 201, resp.text
    assert resp.json()["seq"] == 10
    assert resp.json()["next"] is None
    assert await _log_len(api, sid) == 10
    # below the cap, next_mode still serves
    sid2, auth2 = await api.new_session()
    resp2 = await api.http.post(
        f"/v1/sessions/{sid2}/events",
        json={"event": {"kind": "swipe", "item_id": ids[0], "verdict": "like"}},
        params={"next_mode": "swipe"},
        headers={**auth2, "Idempotency-Key": str(uuid.uuid4())},
    )
    assert resp2.status_code == 201
    assert resp2.json()["next"] is not None


# ------------------------------------------------------------------------------ SEC-P2-02


async def test_full_session_still_reads_recommendations(make_client: Any) -> None:
    api = await make_client(max_session_events=10)
    sid, auth = await api.new_session()
    cat = api.runtime.catalogs.get(EmbeddingModelName.SIGLIP2_BASE)
    ids = list(cat.view.item_ids)
    for i, item in enumerate(ids[:10]):
        verdict = "like" if i % 2 == 0 else "dislike"
        assert (await api.swipe(sid, auth, item, verdict)).status_code == 201
    assert await _log_len(api, sid) == 10
    url = f"/v1/sessions/{sid}/recommendations"
    first = await api.http.get(url, params={"n": 6}, headers=auth)
    assert first.status_code == 200, first.text
    body = first.json()
    assert len(body["items"]) == 6
    # Nothing appended, nothing saved: same page and state_version on repeat.
    assert await _log_len(api, sid) == 10
    again = await api.http.get(url, params={"n": 6}, headers=auth)
    assert again.status_code == 200
    rest = {k: v for k, v in again.json().items() if k != "latency_ms"}
    assert rest == {k: v for k, v in body.items() if k != "latency_ms"}
    # A different (n, diversity) is served too; appends (swipes) stay refused.
    other = await api.http.get(url, params={"n": 4, "diversity": 0.5}, headers=auth)
    assert other.status_code == 200
    assert len(other.json()["items"]) == 4
    assert await _log_len(api, sid) == 10
    refused = await api.swipe(sid, auth, ids[11])
    assert refused.status_code == 422
    assert refused.json()["type"] == "urn:tastegraph:problem:session-event-limit"


# ------------------------------------------------------------------------------ SEC-P2-01


def test_quantize_diversity() -> None:
    assert quantize_diversity(0.3100001) == 0.31
    assert quantize_diversity(0.305) == 0.31
    assert quantize_diversity(0.0) == 0.0
    assert quantize_diversity(1.0) == 1.0


async def test_lab_compare_quantizes_diversity_for_the_cache(api: Any) -> None:
    sid, auth = await api.new_session()
    await _swipe_served(api, sid, auth, 2)
    url = f"/v1/sessions/{sid}/lab"
    first = await api.http.post(
        url, json={"strategies": ["rocchio_mmr"], "diversity": 0.31}, headers=auth
    )
    assert first.status_code == 200
    assert first.json()["diversity"] == 0.31
    again = await api.http.post(
        url, json={"strategies": ["rocchio_mmr"], "diversity": 0.3100001}, headers=auth
    )
    assert again.status_code == 200
    assert again.json()["diversity"] == 0.31
    assert again.json()["results"][0]["cached"] is True


async def test_lab_bucket_limits_compares_and_switches(make_client: Any) -> None:
    api = await make_client(lab_rate_per_s=0.01, lab_rate_burst=2)
    sid, auth = await api.new_session()
    url = f"/v1/sessions/{sid}/lab"
    for d in (0.11, 0.12):
        resp = await api.http.post(url, json={"diversity": d, "n": 4}, headers=auth)
        assert resp.status_code == 200, resp.text
    limited = await api.http.post(url, json={"diversity": 0.13, "n": 4}, headers=auth)
    assert limited.status_code == 429
    assert limited.json()["type"] == "urn:tastegraph:problem:rate-limited"
    assert int(limited.headers["Retry-After"]) >= 1
    switch = await api.http.put(
        f"/v1/sessions/{sid}/strategy", json={"strategy": "rocchio_mmr"}, headers=auth
    )
    assert switch.status_code == 429
    # cheap reads are not charged to the Lab bucket
    assert (await api.http.get(url, headers=auth)).status_code == 200
    assert (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).status_code == 200


async def test_saturated_lab_pool_sheds_with_503(make_client: Any) -> None:
    api = await make_client(lab_workers=1)  # 1 thread, 2 slots
    sid, auth = await api.new_session()
    await _swipe_served(api, sid, auth, 1)
    ins = api.runtime.insights
    real_compute = ins._compute
    release = threading.Event()

    def blocking_compute(job: Any, name: str) -> Any:
        release.wait(timeout=30)
        return real_compute(job, name)

    ins._compute = blocking_compute
    url = f"/v1/sessions/{sid}/lab"
    try:
        inflight = [
            asyncio.create_task(
                api.http.post(
                    url, json={"strategies": ["rocchio_mmr"], "diversity": d}, headers=auth
                )
            )
            for d in (0.21, 0.22)
        ]
        for _ in range(500):
            if ins._slots.locked():
                break
            await asyncio.sleep(0.01)
        assert ins._slots.locked()
        shed = await api.http.post(
            url, json={"strategies": ["rocchio_mmr"], "diversity": 0.23}, headers=auth
        )
        assert shed.status_code == 503
        assert shed.json()["type"] == "urn:tastegraph:problem:unavailable"
        assert shed.headers["Retry-After"] == "1"
        # a strategy switch does not wait behind the Lab pool
        switch = await asyncio.wait_for(
            api.http.put(
                f"/v1/sessions/{sid}/strategy", json={"strategy": "rocchio_mmr"}, headers=auth
            ),
            timeout=10,
        )
        assert switch.status_code == 200, switch.text
    finally:
        release.set()
    done = await asyncio.gather(*inflight)
    assert [r.status_code for r in done] == [200, 200]
