"""Regression tests for the Phase 1 review findings (docs/review/phase1-findings.md).

Each test names the finding it pins down. They run against the same throwaway Postgres as the
rest of the API suite (see ``conftest.py``).
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import httpx
import pytest
from sqlalchemy import text

from tastegraph_api.main import create_app
from tastegraph_api.middleware import client_key
from tastegraph_api.settings import Settings
from tastegraph_ml import LoggedEvent, create, event_from_dict, replay

pytestmark = pytest.mark.anyio


async def _rows(api: Any, sid: str) -> list[Any]:
    async with api.runtime.engine.connect() as conn:
        return list(
            (
                await conn.execute(
                    text(
                        "SELECT seq, kind, mode, idempotency_key, payload FROM events "
                        "WHERE session_id = :sid ORDER BY seq"
                    ),
                    {"sid": sid},
                )
            ).all()
        )


async def _stored_equals_replay(api: Any, sid: str, strategy: str) -> bool:
    rows = await _rows(api, sid)
    async with api.runtime.engine.connect() as conn:
        stored = (
            await conn.execute(
                text("SELECT state FROM strategy_states WHERE session_id = :sid"), {"sid": sid}
            )
        ).scalar_one()
        seed = (
            await conn.execute(text("SELECT seed FROM sessions WHERE id = :sid"), {"sid": sid})
        ).scalar_one()
    assert [r.seq for r in rows] == list(range(1, len(rows) + 1))
    log = [LoggedEvent(r.seq, event_from_dict(r.payload)) for r in rows]
    view = api.runtime.catalogs.get(api.runtime.service.default_embedding).view
    rebuilt = replay(create(strategy), view, int(seed), log)
    return bool(rebuilt.to_dict() == stored)


def _patch(api: Any, sid: str, auth: dict[str, str], edits: list[Any], key: str) -> Any:
    return api.http.patch(
        f"/v1/sessions/{sid}/profile",
        json={"edits": edits},
        headers={**auth, "Idempotency-Key": key},
    )


# ------------------------------------------------------------------ C2 / UX-02: PATCH profile


async def test_c2_undo_last_swipe_retracts_it_and_replays_exactly(api: Any) -> None:
    sid, auth = await api.new_session(seed=101)
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
    ids = [i["item"]["id"] for i in sel["items"]]
    first = (await api.swipe(sid, auth, ids[0], "like")).json()
    await api.swipe(sid, auth, ids[1], "dislike")
    before = (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).json()
    assert before["stats"]["interactions_total"] == 2

    resp = await _patch(api, sid, auth, [{"kind": "undo", "target_seq": first["seq"]}], "u-1")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["replayed"] is False
    assert len(body["seqs"]) == len(body["event_ids"]) == 1
    assert body["profile"]["state_version"] == before["state_version"] + 1
    assert ids[0] not in {r["item_id"] for r in body["profile"]["reactions"]}

    after = (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).json()
    assert after["stats"]["interactions_total"] == 1
    assert after["progress"]["stages"][0]["completed"] == 1
    rows = await _rows(api, sid)
    undo_row = rows[-1]
    assert (undo_row.kind, undo_row.mode, undo_row.idempotency_key) == ("undo", None, "u-1")
    assert await _stored_equals_replay(api, sid, "random")


async def test_c2_profile_patch_is_idempotent_and_clears_pending(api: Any) -> None:
    sid, auth = await api.new_session(seed=102)
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
    await api.http.get(f"/v1/sessions/{sid}/recommendations?n=5", headers=auth)
    edits = [
        {"kind": "set_exploration", "value": 0.8},
        {"kind": "remove_item", "item_id": "item-0002"},
    ]
    first = await _patch(api, sid, auth, edits, "edit-1")
    again = await _patch(api, sid, auth, edits, "edit-1")
    assert first.status_code == again.status_code == 200
    assert "idempotency-replayed" not in first.headers
    assert again.headers["idempotency-replayed"] == "true"
    assert again.json()["replayed"] is True
    assert again.json()["seqs"] == first.json()["seqs"]
    assert again.json()["event_ids"] == first.json()["event_ids"]
    profile = first.json()["profile"]
    assert profile["exploration"] == pytest.approx(0.8)
    assert profile["removed_item_ids"] == ["item-0002"]
    rows = await _rows(api, sid)
    assert [r.kind for r in rows].count("set_exploration") == 1
    assert rows[-1].idempotency_key.startswith("edit:")  # 2nd edit of the batch
    # Edits clear the pending selection: the next GET serves a fresh one.
    nxt = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
    assert nxt["selection_id"] != sel["selection_id"]
    # Same key, different body -> 422; an event key cannot be reused for edits.
    other = await _patch(api, sid, auth, [{"kind": "set_exploration", "value": 0.1}], "edit-1")
    assert other.json()["type"] == "urn:tastegraph:problem:idempotency-key-reused"
    await api.swipe(sid, auth, nxt["items"][0]["item"]["id"], key="ev-1")
    cross = await _patch(api, sid, auth, edits, "ev-1")
    assert cross.status_code == 422
    assert await _stored_equals_replay(api, sid, "random")


async def test_c2_invalid_undo_and_unknown_facet_append_nothing(api: Any) -> None:
    sid, auth = await api.new_session(seed=103)
    await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)  # served, seq 1
    count = len(await _rows(api, sid))
    served = await _patch(api, sid, auth, [{"kind": "undo", "target_seq": 1}], "bad-undo")
    assert served.status_code == 422
    assert served.json()["type"] == "urn:tastegraph:problem:invalid-undo"
    later = await _patch(api, sid, auth, [{"kind": "undo", "target_seq": 99}], "bad-undo-2")
    assert later.json()["type"] == "urn:tastegraph:problem:invalid-undo"
    facet = await _patch(api, sid, auth, [{"kind": "mute_facet", "facet_id": "nope"}], "bad-f")
    assert facet.status_code == 422
    assert facet.json()["type"] == "urn:tastegraph:problem:unknown-facet"
    item = await _patch(api, sid, auth, [{"kind": "remove_item", "item_id": "zzz"}], "bad-i")
    assert item.json()["type"] == "urn:tastegraph:problem:unknown-item"
    # Atomic: a valid edit before an invalid one is not applied either.
    mixed = await _patch(
        api,
        sid,
        auth,
        [{"kind": "set_exploration", "value": 0.2}, {"kind": "undo", "target_seq": 1}],
        "mixed",
    )
    assert mixed.status_code == 422
    assert len(await _rows(api, sid)) == count
    missing = await api.http.patch(
        f"/v1/sessions/{sid}/profile",
        json={"edits": [{"kind": "undo", "target_seq": 1}]},
        headers=auth,
    )
    assert missing.status_code == 400
    assert missing.json()["type"] == "urn:tastegraph:problem:missing-idempotency-key"
    stale = await api.http.patch(
        f"/v1/sessions/{sid}/profile",
        json={"edits": [{"kind": "set_exploration", "value": 0.2}], "expected_state_version": 1},
        headers={**auth, "Idempotency-Key": "stale"},
    )
    assert stale.status_code == 409


# ------------------------------------------------------------------ C6 / SEC-05: key namespace


async def test_sec05_client_cannot_write_into_server_key_namespaces(api: Any) -> None:
    sid, auth = await api.new_session(seed=104)
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
    item = sel["items"][0]["item"]["id"]
    for key in ("served:evil:3", "edit:abc:1"):
        resp = await api.swipe(sid, auth, item, key=key)
        assert resp.status_code == 422, resp.text
        assert resp.json()["errors"][0]["loc"] == ["header", "Idempotency-Key"]
        patch = await _patch(api, sid, auth, [{"kind": "set_exploration", "value": 0.5}], key)
        assert patch.status_code == 422


async def test_c6_served_keys_do_not_derive_from_the_client_request_id(api: Any) -> None:
    """The probe of SEC-05: a fixed X-Request-ID no longer decides the served row's key."""
    sid, auth = await api.new_session(seed=105)
    headers = {**auth, "X-Request-ID": "evil"}
    for mode in ("grid", "swipe", "pair"):
        resp = await api.http.get(f"/v1/sessions/{sid}/next?mode={mode}", headers=headers)
        assert resp.status_code == 200, resp.text
    recs = await api.http.get(f"/v1/sessions/{sid}/recommendations", headers=headers)
    assert recs.status_code == 200
    keys = [r.idempotency_key for r in await _rows(api, sid) if r.kind == "served"]
    assert len(keys) == 4
    assert all(k.startswith("served:") and "evil" not in k for k in keys)


# ------------------------------------------------------------------ C3: retry backoff


async def test_c3_state_serving_gets_never_409_under_contention(make_client: Any) -> None:
    """Bursts of 3 swipes (with ``next_mode``) + 4 ``GET /next`` + 1 ``GET /recommendations``.

    Before the fix (immediate retries, 4 attempts for every recipe) the GETs in such bursts
    returned 409 to callers that never sent ``expected_state_version``.
    """
    api = await make_client(default_strategy="rocchio_mmr")
    statuses: list[int] = []
    for round_ in range(16):
        sid, auth = await api.new_session(seed=200 + round_)
        sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
        url = f"/v1/sessions/{sid}/events?next_mode=swipe"
        calls = [
            api.http.post(
                url,
                json={"event": {"kind": "swipe", "item_id": it["item"]["id"], "verdict": "like"}},
                headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
            )
            for it in sel["items"]
        ]
        calls.append(api.http.get(f"/v1/sessions/{sid}/recommendations", headers=auth))
        calls += [
            api.http.get(f"/v1/sessions/{sid}/next?mode=grid", headers=auth) for _ in range(4)
        ]
        responses = await asyncio.gather(*calls)
        # The POSTs keep ADR-0005's budget (3 internal retries, then 409); the GETs must not
        # surface a race to a caller that never asked for a version check.
        statuses += [r.status_code for r in responses[len(sel["items"]) :]]
        assert all(r.status_code in (200, 201, 409) for r in responses)
        assert await _stored_equals_replay(api, sid, "rocchio_mmr")
    assert 409 not in statuses, str(statuses)


# ------------------------------------------------------------------ C4: unloadable snapshot


async def test_c4_snapshot_with_missing_params_key_is_rebuilt_from_the_log(api: Any) -> None:
    sid, auth = await api.new_session(seed=106, strategy="rocchio_mmr")
    sel = (await api.http.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)).json()
    await api.swipe(sid, auth, sel["items"][0]["item"]["id"], "like")
    good = (await api.http.get(f"/v1/sessions/{sid}/profile", headers=auth)).json()
    async with api.runtime.engine.begin() as conn:
        state = (
            await conn.execute(
                text("SELECT state FROM strategy_states WHERE session_id = :sid"), {"sid": sid}
            )
        ).scalar_one()
        params = state["payload"]["params"]
        params.pop(sorted(params)[0])
        await conn.execute(
            text("UPDATE strategy_states SET state = CAST(:s AS jsonb) WHERE session_id = :sid"),
            {"s": json.dumps(state), "sid": sid},
        )
    resp = await api.http.get(f"/v1/sessions/{sid}/profile", headers=auth)
    assert resp.status_code == 200, resp.text
    assert resp.json()["reactions"] == good["reactions"]


# ------------------------------------------------------------------ C5: database unavailable


async def test_c5_unreachable_database_is_503_with_retry_after(tmp_path: Any) -> None:
    settings = Settings(
        database_url="postgresql+asyncpg://x:y@127.0.0.1:9/none",
        media_root=tmp_path / "media",
        catalog_retry_s=0.0,
    )
    app = create_app(settings)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://t"
    ) as client:
        sid = uuid.uuid4()
        resp = await client.get(f"/v1/sessions/{sid}", headers={"Authorization": "Bearer x"})
    assert resp.status_code == 503, resp.text
    assert resp.json()["type"] == "urn:tastegraph:problem:unavailable"
    assert resp.headers["retry-after"] == "1"
    assert resp.json()["request_id"] == resp.headers["x-request-id"]


# ------------------------------------------------------------------ SEC-02: body size limit


async def test_sec02_oversized_bodies_are_413_before_parsing(make_client: Any) -> None:
    api = await make_client(max_body_bytes=64 * 1024)
    sid, auth = await api.new_session()
    big = b'{"event": {"kind": "swipe", "item_id": "item-0001", "verdict": "like"}}' + (
        b" " * (65 * 1024)
    )
    declared = await api.http.post(
        f"/v1/sessions/{sid}/events",
        content=big,
        headers={**auth, "Idempotency-Key": "big", "Content-Type": "application/json"},
    )
    assert declared.status_code == 413
    assert declared.json()["type"] == "urn:tastegraph:problem:payload-too-large"
    assert declared.json()["request_id"] == declared.headers["x-request-id"]

    async def chunks() -> Any:
        for i in range(0, len(big), 8192):
            yield big[i : i + 8192]

    chunked = await api.http.post(
        "/v1/sessions", content=chunks(), headers={"Content-Type": "application/json"}
    )
    assert "content-length" not in chunked.request.headers
    assert chunked.status_code == 413
    small = await api.swipe(sid, auth, "item-0001")  # within the limit: unchanged behaviour
    assert small.status_code == 201


# ------------------------------------------------------------------ SEC-03 / SEC-04: rate limit


def _scope(peer: str, xff: list[str]) -> dict[str, Any]:
    return {
        "type": "http",
        "client": (peer, 1234),
        "headers": [(b"x-forwarded-for", v.encode()) for v in xff],
    }


def test_sec03_client_key_uses_the_trusted_hop_from_the_right() -> None:
    spoofed = _scope("10.0.0.1", ["1.2.3.4, 198.51.100.7"])  # client wrote 1.2.3.4
    assert client_key(spoofed, 0) == "10.0.0.1"
    assert client_key(spoofed, 1) == "198.51.100.7"
    assert client_key(spoofed, 2) == "1.2.3.4"
    assert client_key(_scope("10.0.0.1", []), 1) == "10.0.0.1"
    assert client_key(_scope("10.0.0.1", ["9.9.9.9", "198.51.100.7"]), 1) == "198.51.100.7"


async def test_sec03_rotating_leftmost_xff_does_not_escape_the_limit(make_client: Any) -> None:
    api = await make_client(rate_limit_per_s=0.01, rate_limit_burst=3, trusted_proxy_hops=1)
    statuses = [
        (
            await api.http.get(
                "/v1/items/item-0001",
                headers={"X-Forwarded-For": f"10.0.0.{i}, 203.0.113.9"},
            )
        ).status_code
        for i in range(6)
    ]
    assert statuses == [200, 200, 200, 429, 429, 429]


async def test_sec04_session_creation_has_its_own_stricter_bucket(make_client: Any) -> None:
    api = await make_client(session_rate_per_s=0.01, session_rate_burst=2)
    created = [(await api.http.post("/v1/sessions")).status_code for _ in range(3)]
    assert created == [201, 201, 429]
    assert (await api.http.get("/v1/items/item-0001")).status_code == 200


# ------------------------------------------------------------------ SEC-06 / SEC-08: edge


async def test_sec06_unhandled_500_carries_the_request_id(
    api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(api.runtime.service, "create_session", boom)
    resp = await api.http.post("/v1/sessions", headers={"X-Request-ID": "trace-500"})
    assert resp.status_code == 500
    body = resp.json()
    assert body["type"] == "urn:tastegraph:problem:internal"
    assert body["request_id"] == "trace-500" == resp.headers["x-request-id"]
    assert "boom" not in resp.text


async def test_sec08_every_response_is_nosniff(api: Any) -> None:
    for path in ("/v1/health", "/v1/nope", "/v1/items/item-0001"):
        assert (await api.http.get(path)).headers["x-content-type-options"] == "nosniff"
