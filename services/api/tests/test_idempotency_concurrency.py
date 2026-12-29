"""ADR-0005 decisions 1-3 against a real Postgres: idempotency, double-tap, version conflicts,
and bit-for-bit replay of the stored log."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from sqlalchemy import text

from tastegraph_ml import LoggedEvent, create, event_from_dict, replay

pytestmark = pytest.mark.anyio


async def _count(api: Any, sid: str, kind: str | None = None) -> int:
    sql = "SELECT count(*) FROM events WHERE session_id = :sid"
    if kind:
        sql += " AND kind = :kind"
    async with api.runtime.engine.connect() as conn:
        return int((await conn.execute(text(sql), {"sid": sid, "kind": kind})).scalar_one())


async def _first_item(api: Any, sid: str, auth: dict[str, str]) -> tuple[str, dict[str, Any]]:
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
    return sel["items"][0]["item"]["id"], sel


async def test_idempotent_replay_returns_original_result(api: Any) -> None:
    sid, auth = await api.new_session(seed=21)
    item, _ = await _first_item(api, sid, auth)
    first = await api.swipe(sid, auth, item, key="tap-1")
    assert first.status_code == 201
    assert "idempotency-replayed" not in first.headers
    again = await api.swipe(sid, auth, item, key="tap-1")
    assert again.status_code == 200
    assert again.headers["idempotency-replayed"] == "true"
    body, orig = again.json(), first.json()
    assert body["replayed"] is True
    for field in ("event_id", "seq", "kind", "strategy", "state_version", "latency_ms"):
        assert body[field] == orig[field]
    assert await _count(api, sid, "swipe") == 1
    session = (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).json()
    assert session["stats"]["interactions_total"] == 1
    assert session["state_version"] == orig["state_version"]


async def test_replay_with_next_returns_the_pending_selection(api: Any) -> None:
    sid, auth = await api.new_session(seed=22)
    item, _ = await _first_item(api, sid, auth)
    url = f"/v1/sessions/{sid}/events?next_mode=swipe&next_k=3"
    body = {"event": {"kind": "swipe", "item_id": item, "verdict": "dislike"}}
    headers = {**auth, "Idempotency-Key": "tap-next"}
    first = await api.http.post(url, json=body, headers=headers)
    again = await api.http.post(url, json=body, headers=headers)
    assert first.status_code == 201
    assert again.status_code == 200
    assert again.json()["next"]["selection_id"] == first.json()["next"]["selection_id"]
    assert await _count(api, sid, "served") == 2  # GET /next + the one with the first POST


async def test_same_key_different_body_is_422(api: Any) -> None:
    sid, auth = await api.new_session(seed=23)
    item, _ = await _first_item(api, sid, auth)
    assert (await api.swipe(sid, auth, item, "like", key="k")).status_code == 201
    resp = await api.swipe(sid, auth, item, "dislike", key="k")
    assert resp.status_code == 422
    assert resp.headers["content-type"] == "application/problem+json"
    assert resp.json()["type"] == "urn:tastegraph:problem:idempotency-key-reused"
    assert await _count(api, sid, "swipe") == 1


async def test_missing_idempotency_key_is_400(api: Any) -> None:
    sid, auth = await api.new_session()
    item, _ = await _first_item(api, sid, auth)
    resp = await api.http.post(
        f"/v1/sessions/{sid}/events",
        json={"event": {"kind": "swipe", "item_id": item, "verdict": "like"}},
        headers=auth,
    )
    assert resp.status_code == 400
    assert resp.json()["type"] == "urn:tastegraph:problem:missing-idempotency-key"


async def test_double_tap_concurrent_requests_count_once(api: Any) -> None:
    sid, auth = await api.new_session(seed=24)
    item, _ = await _first_item(api, sid, auth)
    responses = await asyncio.gather(
        *(api.swipe(sid, auth, item, key="double-tap") for _ in range(5))
    )
    statuses = sorted(r.status_code for r in responses)
    assert statuses.count(201) == 1, [r.text for r in responses]
    assert set(statuses) <= {200, 201, 409}
    assert await _count(api, sid, "swipe") == 1
    accepted = [r.json() for r in responses if r.status_code in (200, 201)]
    assert len({a["event_id"] for a in accepted}) == 1


async def test_concurrent_distinct_events_are_serialised(api: Any) -> None:
    sid, auth = await api.new_session(seed=25)
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
    ids = [i["item"]["id"] for i in sel["items"]]
    responses = await asyncio.gather(*(api.swipe(sid, auth, i) for i in ids))
    assert all(r.status_code == 201 for r in responses), [r.text for r in responses]
    seqs = sorted(r.json()["seq"] for r in responses)
    assert seqs == [2, 3, 4]  # gap-free after the served row (seq 1)
    versions = sorted(r.json()["state_version"] for r in responses)
    assert versions == [3, 4, 5]


async def test_stale_expected_state_version_is_409(api: Any) -> None:
    sid, auth = await api.new_session(seed=26)
    item, sel = await _first_item(api, sid, auth)
    stale = sel["state_version"]
    assert (await api.swipe(sid, auth, item, expected_state_version=stale)).status_code == 201
    other = sel["items"][1]["item"]["id"]
    resp = await api.swipe(sid, auth, other, expected_state_version=stale)
    assert resp.status_code == 409
    problem = resp.json()
    assert problem["type"] == "urn:tastegraph:problem:version-conflict"
    assert problem["current_state_version"] == stale + 1
    assert problem["status"] == 409
    assert problem["request_id"] == resp.headers["x-request-id"]
    assert await _count(api, sid, "swipe") == 1


async def test_stored_state_equals_replay_of_the_log(api: Any) -> None:
    """ADR-0005 decision 1: the persisted snapshot is exactly fold(update, events)."""
    sid, auth = await api.new_session(seed=27)
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
    ids = [i["item"]["id"] for i in sel["items"]]
    await api.swipe(sid, auth, ids[0], "like")
    await api.swipe(sid, auth, ids[1], "dislike")
    await api.http.get(f"/v1/sessions/{sid}/next?mode=pair&k=2", headers=auth)
    await api.http.get(f"/v1/sessions/{sid}/recommendations?n=5&diversity=0.5", headers=auth)
    await api.swipe(sid, auth, ids[2], "skip")
    async with api.runtime.engine.connect() as conn:
        rows = (
            await conn.execute(
                text("SELECT seq, payload FROM events WHERE session_id = :sid ORDER BY seq"),
                {"sid": sid},
            )
        ).all()
        stored = (
            await conn.execute(
                text("SELECT state FROM strategy_states WHERE session_id = :sid"), {"sid": sid}
            )
        ).scalar_one()
        seed = (
            await conn.execute(text("SELECT seed FROM sessions WHERE id = :sid"), {"sid": sid})
        ).scalar_one()
    log = [LoggedEvent(r.seq, event_from_dict(r.payload)) for r in rows]
    assert [r.seq for r in rows] == list(range(1, len(rows) + 1))
    view = api.runtime.catalogs.get(api.runtime.service.default_embedding).view
    rebuilt = replay(create("random"), view, int(seed), log)
    assert rebuilt.to_dict() == stored
