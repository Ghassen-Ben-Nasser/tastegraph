"""End-to-end session flow against a real Postgres: create, resume, next, events, recs, profile."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from sqlalchemy import text

from tastegraph_ml import available

pytestmark = pytest.mark.anyio


async def _events(api: Any, sid: str) -> list[Any]:
    async with api.runtime.engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT seq, kind, mode, strategy, latency_ms, state_version, payload "
                "FROM events WHERE session_id = :sid ORDER BY seq"
            ),
            {"sid": sid},
        )
        return list(rows.all())


async def test_create_session_returns_token_once_and_location(api: Any) -> None:
    resp = await api.http.post("/v1/sessions", json={"seed": 7})
    assert resp.status_code == 201
    body = resp.json()
    sid = body["session"]["id"]
    assert resp.headers["location"] == f"/v1/sessions/{sid}"
    assert resp.headers["cache-control"] == "no-store"
    assert len(body["resume_token"]) >= 32
    session = body["session"]
    assert session["strategy"] == "random"
    assert session["state_version"] == 1
    assert session["embedding"]["name"] == "siglip2-base"
    assert session["embedding"]["model"] == "synthetic/random-unit"
    assert session["suggested_mode"] == "swipe"
    assert session["progress"]["current_stage"] == 1
    assert [s["target"] for s in session["progress"]["stages"]] == [10, 12, 1]
    # the token is never stored in clear and never returned again
    resumed = await api.http.get(
        f"/v1/sessions/{sid}", headers={"Authorization": f"Bearer {body['resume_token']}"}
    )
    assert resumed.status_code == 200
    assert "resume_token" not in resumed.json()
    assert resumed.json()["id"] == sid


async def test_create_session_without_body_uses_default_strategy(api: Any) -> None:
    resp = await api.http.post("/v1/sessions")
    assert resp.status_code == 201
    assert resp.json()["session"]["strategy"] == "random"


async def test_resume_requires_the_right_token(api: Any) -> None:
    sid, _auth = await api.new_session()
    missing = await api.http.get(f"/v1/sessions/{sid}")
    assert missing.status_code == 401
    assert missing.headers["www-authenticate"].startswith("Bearer")
    wrong = await api.http.get(
        f"/v1/sessions/{sid}", headers={"Authorization": "Bearer tg_rt_" + "x" * 43}
    )
    assert wrong.status_code == 401
    assert wrong.json()["type"] == "urn:tastegraph:problem:unauthorized"
    # SEC-07: an unknown (well-formed) id answers exactly like a wrong token, so the API is no
    # oracle for which session ids exist; only malformed ids are 404.
    unknown = await api.http.get(
        f"/v1/sessions/{uuid.uuid4()}", headers={"Authorization": "Bearer tg_rt_" + "x" * 43}
    )
    assert unknown.status_code == 401
    assert unknown.json()["type"] == wrong.json()["type"]
    assert unknown.headers["www-authenticate"] == wrong.headers["www-authenticate"]
    malformed = await api.http.get("/v1/sessions/not-a-uuid", headers={"Authorization": "Bearer x"})
    assert malformed.status_code == 404


async def test_next_is_repeatable_and_appends_one_served_event(api: Any) -> None:
    sid, auth = await api.new_session(seed=1)
    first = await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)
    assert first.status_code == 200, first.text
    sel = first.json()
    assert len(sel["items"]) == 3
    assert sel["served_seq"] == 1
    assert sel["state_version"] == 2
    assert sel["items"][0]["item"]["image"]["url"].startswith("http://localhost:8000/media/img/")
    again = await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)
    assert again.json() == sel
    rows = await _events(api, sid)
    assert [(r.seq, r.kind, r.mode) for r in rows] == [(1, "served", "swipe")]
    assert rows[0].strategy == "random"
    assert rows[0].latency_ms is not None
    assert rows[0].latency_ms >= 0
    assert rows[0].payload["item_ids"] == [i["item"]["id"] for i in sel["items"]]
    # a different (mode, k) is a new selection with its own served row
    pair = await api.http.get(f"/v1/sessions/{sid}/next?mode=pair", headers=auth)
    assert pair.status_code == 200
    assert pair.json()["k"] == 1
    assert len(pair.json()["items"]) == 2
    assert [r.kind for r in await _events(api, sid)] == ["served", "served"]


async def test_pair_k_above_three_is_rejected(api: Any) -> None:
    sid, auth = await api.new_session()
    resp = await api.http.get(f"/v1/sessions/{sid}/next?mode=pair&k=4", headers=auth)
    assert resp.status_code == 422
    assert resp.json()["errors"][0]["loc"] == ["query", "k"]


async def test_event_with_next_and_strategy_latency_recorded(api: Any) -> None:
    sid, auth = await api.new_session(seed=2)
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe", headers=auth)).json()
    item = sel["items"][0]["item"]["id"]
    resp = await api.http.post(
        f"/v1/sessions/{sid}/events?next_mode=swipe&next_k=3",
        json={
            "event": {"kind": "swipe", "item_id": item, "verdict": "like", "dwell_ms": 900},
            "selection_id": sel["selection_id"],
            "expected_state_version": sel["state_version"],
            "client_ts": "2026-12-29T10:00:00Z",
        },
        headers={**auth, "Idempotency-Key": "k-1"},
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["seq"] == 2
    assert body["replayed"] is False
    assert body["kind"] == "swipe"
    assert body["state_version"] == sel["state_version"] + 1
    assert body["next"]["served_seq"] == 3
    assert body["next"]["state_version"] == body["state_version"]
    assert item not in [i["item"]["id"] for i in body["next"]["items"]]
    assert body["next"]["progress"]["stages"][0]["completed"] == 1
    rows = await _events(api, sid)
    assert [(r.seq, r.kind) for r in rows] == [(1, "served"), (2, "swipe"), (3, "served")]
    swipe = rows[1]
    assert swipe.mode == "swipe"
    assert swipe.strategy == "random"
    assert swipe.latency_ms is not None
    assert swipe.payload == {"kind": "swipe", "item_id": item, "verdict": "like", "dwell_ms": 900}
    # the pending selection served with the event is what GET /next returns now
    nxt = await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)
    assert nxt.json()["selection_id"] == body["next"]["selection_id"]


async def test_session_progress_counts_evidence(api: Any) -> None:
    sid, auth = await api.new_session(seed=3)
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
    for it in sel["items"]:
        assert (await api.swipe(sid, auth, it["item"]["id"])).status_code == 201
    session = (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).json()
    assert session["stats"]["interactions_total"] == 3
    assert session["stats"]["by_mode"]["swipe"] == 3
    assert session["progress"]["stages"][0]["completed"] == 3
    assert session["state_version"] == 5


async def test_recommendations_after_likes_are_memoised_and_logged(api: Any) -> None:
    sid, auth = await api.new_session(seed=4)
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
    liked = [i["item"]["id"] for i in sel["items"]]
    for item in liked:
        assert (await api.swipe(sid, auth, item)).status_code == 201
    recs = await api.http.get(f"/v1/sessions/{sid}/recommendations?n=10", headers=auth)
    assert recs.status_code == 200, recs.text
    body = recs.json()
    assert body["n"] == 10
    assert body["diversity"] == 0.3
    assert len(body["items"]) == 10
    assert [r["rank"] for r in body["items"]] == list(range(1, 11))
    assert not set(liked) & {r["item"]["id"] for r in body["items"]}
    again = await api.http.get(f"/v1/sessions/{sid}/recommendations?n=10", headers=auth)
    assert again.json() == body
    kinds = [(r.kind, r.mode) for r in await _events(api, sid)]
    assert kinds.count(("served", "feed")) == 1
    served = (await _events(api, sid))[-1]
    assert served.payload["call"] == "recommend"
    # QA3: the page is drawn for max(n, 24) and memoised, so every view shows one draw.
    assert served.payload["k"] == 24
    shorter = await api.http.get(f"/v1/sessions/{sid}/recommendations?n=6", headers=auth)
    assert [r["item"]["id"] for r in shorter.json()["items"]] == [
        r["item"]["id"] for r in body["items"][:6]
    ]
    assert [(r.kind, r.mode) for r in await _events(api, sid)].count(("served", "feed")) == 1
    # a new client event invalidates the memo
    assert (await api.swipe(sid, auth, body["items"][0]["item"]["id"])).status_code == 201
    third = await api.http.get(f"/v1/sessions/{sid}/recommendations?n=10", headers=auth)
    assert third.json()["state_version"] > body["state_version"]
    kinds = [(r.kind, r.mode) for r in await _events(api, sid)]
    assert kinds.count(("served", "feed")) == 2


async def test_profile_reflects_likes_and_dislikes(api: Any) -> None:
    sid, auth = await api.new_session(seed=5)
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
    ids = [i["item"]["id"] for i in sel["items"]]
    await api.swipe(sid, auth, ids[0], "like")
    await api.swipe(sid, auth, ids[1], "dislike")
    resp = await api.http.get(f"/v1/sessions/{sid}/profile", headers=auth)
    assert resp.status_code == 200
    prof = resp.json()
    assert prof["interaction_count"] == 2
    assert {"item_id": ids[0], "reaction": "liked"} in prof["reactions"]
    assert {"item_id": ids[1], "reaction": "disliked"} in prof["reactions"]
    assert prof["label_disclaimer"].startswith("Labels are our best guess")
    assert prof["strategy"] == "random"


async def test_unknown_item_in_event_is_422(api: Any) -> None:
    sid, auth = await api.new_session()
    resp = await api.swipe(sid, auth, "not-in-catalog")
    assert resp.status_code == 422
    assert resp.json()["type"] == "urn:tastegraph:problem:unknown-item"
    assert await _events(api, sid) == []


async def test_get_item_detail_and_etag(api: Any) -> None:
    resp = await api.http.get("/v1/items/item-0001")
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == "item-0001"
    assert body["source"] == "abo"
    assert body["attribution"].startswith("Amazon Berkeley Objects")
    assert {v["format"] for v in body["image"]["variants"]} == {"webp", "avif"}
    assert resp.headers["cache-control"] == "public, max-age=3600"
    cached = await api.http.get(
        "/v1/items/item-0001", headers={"If-None-Match": resp.headers["etag"]}
    )
    assert cached.status_code == 304
    missing = await api.http.get("/v1/items/nope")
    assert missing.status_code == 404
    assert missing.headers["content-type"] == "application/problem+json"


@pytest.mark.skipif("rocchio_mmr" not in available(), reason="rocchio_mmr not registered yet")
async def test_default_slice_strategy_rocchio_end_to_end(make_client: Any) -> None:
    api = await make_client(default_strategy="rocchio_mmr")
    sid, auth = await api.new_session(seed=11)
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
    assert sel["strategy"] == "rocchio_mmr"
    for it in sel["items"]:
        resp = await api.swipe(sid, auth, it["item"]["id"], "like")
        assert resp.status_code == 201, resp.text
    recs = await api.http.get(f"/v1/sessions/{sid}/recommendations?n=12", headers=auth)
    assert recs.status_code == 200, recs.text
    assert recs.json()["strategy"] == "rocchio_mmr"
    assert len(recs.json()["items"]) == 12
