"""Phase 2 endpoints and rules: stages, pair / grid validation, event cap, profile facets,
explanation, strategy switch, Lab state / comparison, catalog map, eval report, item variants,
retention purge and the C7 loader rule."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text

from tastegraph_api.catalog_store import CatalogLoadError, load_catalog
from tastegraph_api.purge import main as purge_main
from tastegraph_api.purge import purge_idle_sessions
from tastegraph_api.schemas import EmbeddingModelName
from tastegraph_api.service import SessionService
from tastegraph_ml import (
    LoggedEvent,
    available,
    create,
    event_from_dict,
    load_state,
    replay,
)

pytestmark = pytest.mark.anyio

SYNTHETIC = "synthetic/random-unit"


# ------------------------------------------------------------------------------- helpers


async def post(
    api: Any, sid: str, auth: dict[str, str], event: dict[str, Any], **params: Any
) -> Any:
    return await api.http.post(
        f"/v1/sessions/{sid}/events",
        json={"event": event},
        params=params or None,
        headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
    )


async def patch(api: Any, sid: str, auth: dict[str, str], *edits: dict[str, Any]) -> Any:
    return await api.http.patch(
        f"/v1/sessions/{sid}/profile",
        json={"edits": list(edits)},
        headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
    )


async def next_items(api: Any, sid: str, auth: dict[str, str], mode: str, k: int) -> Any:
    resp = await api.http.get(
        f"/v1/sessions/{sid}/next", params={"mode": mode, "k": k}, headers=auth
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


async def log_of(api: Any, sid: str) -> list[LoggedEvent]:
    async with api.runtime.engine.connect() as conn:
        rows = (
            await conn.execute(
                text("SELECT seq, payload FROM events WHERE session_id = :s ORDER BY seq"),
                {"s": uuid.UUID(sid)},
            )
        ).all()
    return [LoggedEvent(int(r.seq), event_from_dict(r.payload)) for r in rows]


async def stored(api: Any, sid: str, strategy: str) -> dict[str, Any]:
    async with api.runtime.engine.connect() as conn:
        row = (
            await conn.execute(
                text("SELECT state FROM strategy_states WHERE session_id = :s AND strategy = :n"),
                {"s": uuid.UUID(sid), "n": strategy},
            )
        ).one()
    state: dict[str, Any] = row.state
    return state


async def seed_of(api: Any, sid: str) -> int:
    async with api.runtime.engine.connect() as conn:
        return int(
            (
                await conn.execute(
                    text("SELECT seed FROM sessions WHERE id = :s"), {"s": uuid.UUID(sid)}
                )
            ).scalar_one()
        )


def view_of(api: Any) -> Any:
    cat = api.runtime.catalogs.get(EmbeddingModelName.SIGLIP2_BASE)
    assert cat is not None
    return cat.view


async def assert_state_is_replay(api: Any, sid: str, strategy: str) -> None:
    """The stored state of ``strategy`` equals a replay of the full log (bit for bit)."""
    log = await log_of(api, sid)
    rebuilt = replay(create(strategy), view_of(api), await seed_of(api, sid), log)
    assert rebuilt.to_dict() == await stored(api, sid, strategy)


async def swipe_served(api: Any, sid: str, auth: dict[str, str], n: int, verdict: str) -> None:
    for _ in range(n):
        sel = await next_items(api, sid, auth, "swipe", 1)
        resp = await post(
            api,
            sid,
            auth,
            {"kind": "swipe", "item_id": sel["items"][0]["item"]["id"], "verdict": verdict},
        )
        assert resp.status_code == 201, resp.text


# ------------------------------------------------------------------- stage orchestration


async def test_stage_orchestration_swipe_pair_grid_feed(make_client: Any) -> None:
    api = await make_client(stage_targets="swipe=2,pair=2,grid=1")
    sid, auth = await api.new_session()
    session = (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).json()
    assert (session["suggested_mode"], session["progress"]["current_stage"]) == ("swipe", 1)

    await swipe_served(api, sid, auth, 2, "like")
    session = (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).json()
    assert (session["suggested_mode"], session["progress"]["current_stage"]) == ("pair", 2)

    sel = await next_items(api, sid, auth, "pair", 2)
    assert sel["mode"] == "pair"
    assert len(sel["items"]) == 4  # l0, r0, l1, r1
    ids = [i["item"]["id"] for i in sel["items"]]
    outcomes = ["left", "neither"]
    for j, outcome in enumerate(outcomes):
        resp = await post(
            api,
            sid,
            auth,
            {"kind": "pair", "left_id": ids[2 * j], "right_id": ids[2 * j + 1], "outcome": outcome},
        )
        assert resp.status_code == 201, resp.text  # pair 2 of a k=2 selection is still valid
    session = (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).json()
    assert (session["suggested_mode"], session["progress"]["current_stage"]) == ("grid", 3)

    grid = await next_items(api, sid, auth, "grid", 9)
    assert len(grid["items"]) == 9
    assert all(
        i["slot"] in {"coverage", "uncertainty", "exploit", "explore"} for i in grid["items"]
    )
    shown = [i["item"]["id"] for i in grid["items"]]
    resp = await post(api, sid, auth, {"kind": "grid", "shown_ids": shown, "picked_ids": shown[:2]})
    assert resp.status_code == 201, resp.text
    session = (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).json()
    assert session["progress"]["current_stage"] == 4
    assert session["suggested_mode"] == "feed"
    assert session["stats"]["by_mode"] == {"swipe": 2, "pair": 2, "grid": 1, "feed": 0}

    recs = (await api.http.get(f"/v1/sessions/{sid}/recommendations", headers=auth)).json()
    item = recs["items"][0]["item"]["id"]
    resp = await post(api, sid, auth, {"kind": "feed", "item_id": item, "verdict": "save"})
    assert resp.status_code == 201, resp.text
    session = (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).json()
    assert session["stats"]["by_mode"]["feed"] == 1
    await assert_state_is_replay(api, sid, "random")


# ---------------------------------------------------------------- pair / grid validation


async def test_pair_events_must_answer_a_served_pair_once(api: Any) -> None:
    sid, auth = await api.new_session()
    sel = await next_items(api, sid, auth, "pair", 1)
    left, right = (i["item"]["id"] for i in sel["items"])
    other = next(i for i in view_of(api).item_ids if i not in {left, right})

    async def pair(lft: str, rgt: str, outcome: str = "left") -> Any:
        return await post(
            api, sid, auth, {"kind": "pair", "left_id": lft, "right_id": rgt, "outcome": outcome}
        )

    before = len(await log_of(api, sid))
    for lft, rgt in ((left, other), (right, left), (other, right)):
        resp = await pair(lft, rgt)
        assert resp.status_code == 422, resp.text
        assert resp.json()["type"] == "urn:tastegraph:problem:not-served"
    assert len(await log_of(api, sid)) == before  # nothing appended

    first = await pair(left, right, "both")
    assert first.status_code == 201, first.text
    again = await pair(left, right, "right")
    assert again.status_code == 422
    assert "already answered" in again.json()["detail"]

    undo = await patch(api, sid, auth, {"kind": "undo", "target_seq": first.json()["seq"]})
    assert undo.status_code == 200, undo.text
    redo = await pair(left, right, "right")  # undone: answering again is allowed
    assert redo.status_code == 201, redo.text
    await assert_state_is_replay(api, sid, "random")


async def test_grid_events_must_answer_a_served_grid_once(api: Any) -> None:
    sid, auth = await api.new_session()
    grid = await next_items(api, sid, auth, "grid", 9)
    shown = [i["item"]["id"] for i in grid["items"]]
    for bad in (shown[:8], [*shown[:8], next(i for i in view_of(api).item_ids if i not in shown)]):
        resp = await post(api, sid, auth, {"kind": "grid", "shown_ids": bad, "picked_ids": []})
        assert resp.status_code == 422, resp.text
        assert resp.json()["type"] == "urn:tastegraph:problem:not-served"
    reordered = list(reversed(shown))  # same set, any order
    ok = await post(
        api, sid, auth, {"kind": "grid", "shown_ids": reordered, "picked_ids": [shown[0]]}
    )
    assert ok.status_code == 201, ok.text
    twice = await post(api, sid, auth, {"kind": "grid", "shown_ids": shown, "picked_ids": []})
    assert twice.status_code == 422


# ----------------------------------------------------------------------------- event cap


async def test_event_cap_rejects_appends_but_still_serves_pending(make_client: Any) -> None:
    api = await make_client(max_session_events=10)
    sid, auth = await api.new_session()
    ids = list(view_of(api).item_ids)
    statuses = []
    for item in ids[:12]:
        resp = await api.swipe(sid, auth, item)
        statuses.append(resp.status_code)
        if resp.status_code == 422:
            assert resp.json()["type"] == "urn:tastegraph:problem:session-event-limit"
    assert statuses[:10] == [201] * 10
    assert statuses[10:] == [422, 422]
    assert len(await log_of(api, sid)) == 10
    # GET .../next would append a served row: refused too, with the same problem type
    resp = await api.http.get(f"/v1/sessions/{sid}/next", params={"mode": "swipe"}, headers=auth)
    assert resp.status_code == 422
    assert resp.json()["type"] == "urn:tastegraph:problem:session-event-limit"


async def test_event_cap_keeps_a_pending_selection_repeatable(make_client: Any) -> None:
    api = await make_client(max_session_events=10)
    sid, auth = await api.new_session()
    for item in list(view_of(api).item_ids)[:9]:
        assert (await api.swipe(sid, auth, item)).status_code == 201
    first = await next_items(api, sid, auth, "swipe", 2)  # seq 10: the last allowed row
    assert first["served_seq"] == 10
    again = await next_items(api, sid, auth, "swipe", 2)
    assert again == first


# -------------------------------------------------------------- default strategy fallback


async def test_default_strategy_falls_back_when_not_registered(api: Any) -> None:
    svc: SessionService = api.runtime.service
    original = svc.default_strategy
    try:
        svc.default_strategy = "hybrid"
        expected = "hybrid" if "hybrid" in available() else "rocchio_mmr"
        assert svc.resolve_default_strategy() == expected
        svc.default_strategy = "not-a-strategy"
        assert svc.resolve_default_strategy() == "rocchio_mmr"
    finally:
        svc.default_strategy = original


async def test_sessions_get_the_configured_or_fallback_default(make_client: Any) -> None:
    api = await make_client(default_strategy="hybrid")
    resp = await api.http.post("/v1/sessions", json={})
    assert resp.status_code == 201, resp.text
    expected = "hybrid" if "hybrid" in available() else "rocchio_mmr"
    assert resp.json()["session"]["strategy"] == expected


# --------------------------------------------------------------------- profile + facets


async def test_profile_facet_edits_on_a_multi_facet_strategy(api: Any, facet_double: Any) -> None:
    sid, auth = await api.new_session(strategy="multifacet")
    ids = list(view_of(api).item_ids)
    for item in ids[:4]:
        assert (await api.swipe(sid, auth, item)).status_code == 201
    prof = (await api.http.get(f"/v1/sessions/{sid}/profile", headers=auth)).json()
    assert prof["strategy"] == "multifacet"
    facets = {f["id"]: f for f in prof["facets"]}
    assert set(facets) == {"f1", "f2"}
    assert all(f["region"] is not None and f["representative_items"] for f in facets.values())
    assert {r["reaction"] for r in prof["reactions"]} == {"liked"}

    edit = await patch(
        api,
        sid,
        auth,
        {"kind": "mute_facet", "facet_id": "f2"},
        {"kind": "boost_facet", "facet_id": "f1", "factor": 2.0},
        {"kind": "set_exploration", "value": 0.8},
    )
    assert edit.status_code == 200, edit.text
    body = edit.json()
    facets = {f["id"]: f for f in body["profile"]["facets"]}
    assert facets["f2"]["muted"] is True
    assert facets["f1"]["boost"] == 2.0
    assert body["profile"]["exploration"] == 0.8

    unknown = await patch(api, sid, auth, {"kind": "mute_facet", "facet_id": "f9"})
    assert unknown.status_code == 422
    assert unknown.json()["type"] == "urn:tastegraph:problem:unknown-facet"

    mute_seq = body["seqs"][0]
    undone = await patch(api, sid, auth, {"kind": "undo", "target_seq": mute_seq})
    facets = {f["id"]: f for f in undone.json()["profile"]["facets"]}
    assert facets["f2"]["muted"] is False
    assert facets["f1"]["boost"] == 2.0

    removed = await patch(api, sid, auth, {"kind": "remove_item", "item_id": ids[0]})
    prof = removed.json()["profile"]
    assert prof["removed_item_ids"] == [ids[0]]
    assert ids[0] not in {r["item_id"] for r in prof["reactions"]}
    await assert_state_is_replay(api, sid, "multifacet")


async def test_profile_reactions_cover_every_evidence_kind(api: Any) -> None:
    sid, auth = await api.new_session()
    sel = await next_items(api, sid, auth, "pair", 1)
    left, right = (i["item"]["id"] for i in sel["items"])
    await post(
        api, sid, auth, {"kind": "pair", "left_id": left, "right_id": right, "outcome": "right"}
    )
    grid = await next_items(api, sid, auth, "grid", 3)
    shown = [i["item"]["id"] for i in grid["items"]]
    await post(api, sid, auth, {"kind": "grid", "shown_ids": shown, "picked_ids": [shown[1]]})
    swipe = await next_items(api, sid, auth, "swipe", 1)
    swiped = swipe["items"][0]["item"]["id"]
    await post(api, sid, auth, {"kind": "swipe", "item_id": swiped, "verdict": "dislike"})
    recs = (await api.http.get(f"/v1/sessions/{sid}/recommendations", headers=auth)).json()
    saved = recs["items"][0]["item"]["id"]
    await post(api, sid, auth, {"kind": "feed", "item_id": saved, "verdict": "save"})

    prof = (await api.http.get(f"/v1/sessions/{sid}/profile", headers=auth)).json()
    got = {r["item_id"]: r["reaction"] for r in prof["reactions"]}
    assert got == {
        left: "pair_lost",
        right: "pair_won",
        shown[0]: "grid_passed",
        shown[1]: "grid_picked",
        shown[2]: "grid_passed",
        swiped: "disliked",
        saved: "saved",
    }


# --------------------------------------------------------------------------- explanation


async def test_explanation_of_a_recommended_item(api: Any, facet_double: Any) -> None:
    sid, auth = await api.new_session(strategy="multifacet")
    view = view_of(api)
    liked = list(view.item_ids[:3])
    for item in liked:
        await api.swipe(sid, auth, item)
    recs = (await api.http.get(f"/v1/sessions/{sid}/recommendations", headers=auth)).json()
    rec = recs["items"][0]
    item = rec["item"]["id"]
    resp = await api.http.get(f"/v1/sessions/{sid}/items/{item}/explanation", headers=auth)
    assert resp.status_code == 200, resp.text
    exp = resp.json()
    assert exp["item"]["id"] == item
    assert exp["strategy"] == "multifacet"
    assert exp["reasoning"] == rec["reasoning"]
    assert exp["score"] == rec["score"]
    assert exp["score_parts"] == {"similarity": 0.75, "exploration": 0.25}
    assert exp["facet"]["id"] == rec["facet_id"]
    assert exp["facet"]["label"] == f"test facet {rec['facet_id']}"
    because = [b["item"]["id"] for b in exp["because"]]
    assert set(because) == set(liked)
    # the strategy's own "because" items first, then by similarity
    assert because[:2] == list(rec["because_item_ids"][:2]) or set(because[:2]) == set(
        rec["because_item_ids"][:2]
    )
    target = view.embeddings[view.index_of(item)]
    sims = {b["item"]["id"]: b["similarity"] for b in exp["because"]}
    for b in exp["because"]:
        expected = float(view.embeddings[view.index_of(b["item"]["id"])] @ target)
        assert b["similarity"] == pytest.approx(expected, abs=1e-5)
        assert b["reaction"] == "liked"
        assert b["event_seq"] >= 1
    rest = because[2:]
    assert [sims[i] for i in rest] == sorted((sims[i] for i in rest), reverse=True)


async def test_explanation_of_any_item_and_errors(api: Any) -> None:
    sid, auth = await api.new_session()
    view = view_of(api)
    empty = await api.http.get(
        f"/v1/sessions/{sid}/items/{view.item_ids[5]}/explanation", headers=auth
    )
    assert empty.status_code == 200
    assert empty.json()["because"] == []
    assert empty.json()["score"] is None
    await api.swipe(sid, auth, view.item_ids[0])
    await api.swipe(sid, auth, view.item_ids[1])
    exp = (
        await api.http.get(f"/v1/sessions/{sid}/items/{view.item_ids[7]}/explanation", headers=auth)
    ).json()
    assert exp["reasoning"] == "Because you liked these 2 pieces."
    assert [b["similarity"] for b in exp["because"]] == sorted(
        (b["similarity"] for b in exp["because"]), reverse=True
    )
    for bad in ("not-in-catalog", "bad id!"):
        resp = await api.http.get(f"/v1/sessions/{sid}/items/{bad}/explanation", headers=auth)
        assert resp.status_code == 404
    resp = await api.http.get(f"/v1/sessions/{sid}/items/{view.item_ids[7]}/explanation")
    assert resp.status_code == 401


# ------------------------------------------------------------------------ strategy switch


async def test_strategy_switch_replays_and_catches_up_exactly(api: Any) -> None:
    sid, auth = await api.new_session()
    await swipe_served(api, sid, auth, 3, "like")
    await api.http.get(f"/v1/sessions/{sid}/recommendations", headers=auth)
    n_log = len(await log_of(api, sid))

    resp = await api.http.put(
        f"/v1/sessions/{sid}/strategy", json={"strategy": "rocchio_mmr"}, headers=auth
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["previous_strategy"] == "random"
    assert body["replayed_events"] == n_log  # no stored state yet: the whole log
    assert body["session"]["strategy"] == "rocchio_mmr"
    assert body["session"]["stats"]["by_mode"]["swipe"] == 3
    await assert_state_is_replay(api, sid, "rocchio_mmr")

    await swipe_served(api, sid, auth, 2, "dislike")  # 4 more rows, applied to rocchio
    await assert_state_is_replay(api, sid, "rocchio_mmr")
    n_now = len(await log_of(api, sid))

    back = await api.http.put(
        f"/v1/sessions/{sid}/strategy", json={"strategy": "random"}, headers=auth
    )
    assert back.json()["replayed_events"] == n_now - n_log  # caught up with the tail only
    await assert_state_is_replay(api, sid, "random")
    same = await api.http.put(
        f"/v1/sessions/{sid}/strategy", json={"strategy": "random"}, headers=auth
    )
    assert same.json()["replayed_events"] == 0
    assert same.json()["previous_strategy"] == "random"

    # switching clears the target's stale pending selection
    sel = await next_items(api, sid, auth, "swipe", 2)
    assert sel["strategy"] == "random"
    assert sel["served_seq"] == n_now + 1


async def test_strategy_switch_rejects_unknown_or_unavailable(api: Any) -> None:
    sid, auth = await api.new_session()
    resp = await api.http.put(
        f"/v1/sessions/{sid}/strategy", json={"strategy": "nope"}, headers=auth
    )
    assert resp.status_code == 422
    missing = [n for n in ("bayes_bt", "multifacet", "hybrid") if n not in available()]
    if missing:
        resp = await api.http.put(
            f"/v1/sessions/{sid}/strategy", json={"strategy": missing[0]}, headers=auth
        )
        assert resp.status_code == 422
    resp = await api.http.put(f"/v1/sessions/{sid}/strategy", json={"strategy": "random"})
    assert resp.status_code == 401


async def test_unloadable_stored_target_state_is_replayed(api: Any) -> None:
    sid, auth = await api.new_session()
    await swipe_served(api, sid, auth, 2, "like")
    await api.http.put(
        f"/v1/sessions/{sid}/strategy", json={"strategy": "rocchio_mmr"}, headers=auth
    )
    await api.http.put(f"/v1/sessions/{sid}/strategy", json={"strategy": "random"}, headers=auth)
    async with api.runtime.engine.begin() as conn:
        await conn.execute(
            text(
                'UPDATE strategy_states SET state = \'{"strategy": "rocchio_mmr"}\'::jsonb '
                "WHERE session_id = :s AND strategy = 'rocchio_mmr'"
            ),
            {"s": uuid.UUID(sid)},
        )
    resp = await api.http.put(
        f"/v1/sessions/{sid}/strategy", json={"strategy": "rocchio_mmr"}, headers=auth
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["replayed_events"] == len(await log_of(api, sid))
    await assert_state_is_replay(api, sid, "rocchio_mmr")


async def test_concurrent_switches_and_events_keep_the_log_replayable(make_client: Any) -> None:
    # Two apps on one database (two worker processes): requests of one session are serialised
    # within a process (SEC-P4-01 session lock), so the database-level races need two.
    api = await make_client(session_max_waiters=64)
    other = await make_client(session_max_waiters=64)
    sid, auth = await api.new_session()
    ids = list(view_of(api).item_ids)

    async def switch(client: Any, name: str) -> int:
        resp = await client.http.put(
            f"/v1/sessions/{sid}/strategy", json={"strategy": name}, headers=auth
        )
        return int(resp.status_code)

    jobs = [(api if i % 2 else other).swipe(sid, auth, item) for i, item in enumerate(ids[:8])]
    jobs += [
        switch(api if i % 2 else other, n)
        for i, n in enumerate(("rocchio_mmr", "random", "rocchio_mmr", "random"))
    ]
    results = await asyncio.gather(*jobs)
    codes = [r if isinstance(r, int) else r.status_code for r in results]
    assert all(c in {200, 201, 409} for c in codes), codes
    session = (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).json()
    await assert_state_is_replay(api, sid, session["strategy"])
    log = await log_of(api, sid)
    assert [e.seq for e in log] == list(range(1, len(log) + 1))


# ----------------------------------------------------------------------------------- lab


async def test_lab_state_reports_diagnostics_selection_and_latencies(api: Any) -> None:
    sid, auth = await api.new_session()
    sel = await next_items(api, sid, auth, "swipe", 2)
    await post(
        api,
        sid,
        auth,
        {"kind": "swipe", "item_id": sel["items"][0]["item"]["id"], "verdict": "like"},
    )
    resp = await api.http.get(f"/v1/sessions/{sid}/lab", headers=auth)
    assert resp.status_code == 200, resp.text
    lab = resp.json()
    assert lab["strategy"] == "random"
    assert lab["state_summary"]["model"] == "none (uniform random)"
    assert lab["state_summary"]["interaction_count"] == 1
    assert {s["name"] for s in lab["available_strategies"]} >= {"random", "rocchio_mmr"}
    assert all(s["description"] for s in lab["available_strategies"])
    assert lab["state_size_bytes"] > 0
    # the pending selection was cleared by the event, the Lab still shows it with reasoning
    assert lab["last_selection"]["selection_id"] == sel["selection_id"]
    assert lab["last_selection"]["items"][0]["reasoning"]
    calls = [s["call"] for s in lab["recent_latencies"]]
    assert calls == ["update", "select_next"]
    assert lab["latency_by_call"]["update"]["count"] == 1
    assert lab["latency_by_call"]["select_next"]["p50_ms"] is not None
    assert (await api.http.get(f"/v1/sessions/{sid}/lab")).status_code == 401


async def test_lab_compare_equals_switch_then_recommend_and_writes_nothing(api: Any) -> None:
    sid, auth = await api.new_session()
    await swipe_served(api, sid, auth, 3, "like")
    n_log = len(await log_of(api, sid))
    body = {"strategies": ["random", "rocchio_mmr"], "n": 6, "diversity": 0.4}
    resp = await api.http.post(f"/v1/sessions/{sid}/lab", json=body, headers=auth)
    assert resp.status_code == 200, resp.text
    cmp = resp.json()
    assert cmp["active_strategy"] == "random"
    assert cmp["event_count"] == n_log
    by = {r["strategy"]: r for r in cmp["results"]}
    assert by["random"]["active"] is True
    assert by["random"]["overlap_with_active"] == 1.0
    assert by["rocchio_mmr"]["replayed_events"] == n_log
    assert by["rocchio_mmr"]["cached"] is False
    assert by["rocchio_mmr"]["state_summary"]["model"].startswith("Rocchio")
    assert len(await log_of(api, sid)) == n_log  # read-only

    # the active strategy's entry is what GET .../recommendations serves now
    recs = (
        await api.http.get(
            f"/v1/sessions/{sid}/recommendations", params={"n": 6, "diversity": 0.4}, headers=auth
        )
    ).json()
    assert [i["item"]["id"] for i in recs["items"]] == [
        i["item"]["id"] for i in by["random"]["items"]
    ]

    # cached until the log grows; then caught up with the tail only
    cmp2 = (await api.http.post(f"/v1/sessions/{sid}/lab", json=body, headers=auth)).json()
    by2 = {r["strategy"]: r for r in cmp2["results"]}
    assert by2["rocchio_mmr"]["replayed_events"] == 1  # the served row of the GET above
    await swipe_served(api, sid, auth, 1, "dislike")
    cmp3 = (await api.http.post(f"/v1/sessions/{sid}/lab", json=body, headers=auth)).json()
    assert {r["strategy"]: r["replayed_events"] for r in cmp3["results"]}["rocchio_mmr"] == 2
    cmp4 = (await api.http.post(f"/v1/sessions/{sid}/lab", json=body, headers=auth)).json()
    assert all(r["cached"] for r in cmp4["results"])
    rocchio_now = {r["strategy"]: r for r in cmp4["results"]}["rocchio_mmr"]

    # what rocchio would recommend == what it recommends after a real switch
    await api.http.put(
        f"/v1/sessions/{sid}/strategy", json={"strategy": "rocchio_mmr"}, headers=auth
    )
    switched = (
        await api.http.get(
            f"/v1/sessions/{sid}/recommendations", params={"n": 6, "diversity": 0.4}, headers=auth
        )
    ).json()
    assert [i["item"]["id"] for i in switched["items"]] == [
        i["item"]["id"] for i in rocchio_now["items"]
    ]
    assert [i["score"] for i in switched["items"]] == [i["score"] for i in rocchio_now["items"]]


async def test_lab_compare_validation(api: Any) -> None:
    sid, auth = await api.new_session()
    url = f"/v1/sessions/{sid}/lab"
    default = await api.http.post(url, headers=auth)
    assert default.status_code == 200
    names = [r["strategy"] for r in default.json()["results"]]
    assert names[0] == "random"
    assert set(names) == {
        n
        for n in available()
        if n in {"random", "popularity", "rocchio_mmr", "bayes_bt", "multifacet", "hybrid"}
    }
    only_other = (
        await api.http.post(url, json={"strategies": ["rocchio_mmr"]}, headers=auth)
    ).json()
    assert [r["strategy"] for r in only_other["results"]] == ["rocchio_mmr"]
    for bad in ({"strategies": []}, {"strategies": ["random", "random"]}, {"n": 0}, {"x": 1}):
        resp = await api.http.post(url, json=bad, headers=auth)
        assert resp.status_code == 422, bad
    missing = [n for n in ("bayes_bt", "multifacet", "hybrid") if n not in available()]
    if missing:
        resp = await api.http.post(url, json={"strategies": [missing[0]]}, headers=auth)
        assert resp.status_code == 422


# ------------------------------------------------------------------------------- catalog


async def test_catalog_map_is_columnar_cacheable_and_gzip(api: Any) -> None:
    resp = await api.http.get("/v1/catalog/map")
    assert resp.status_code == 200, resp.text
    assert resp.headers["cache-control"].startswith("public")
    etag = resp.headers["etag"]
    body = resp.json()
    view = view_of(api)
    n = view.size
    for column in ("item_ids", "x", "y", "cluster", "category_index", "thumbnail_urls"):
        assert len(body[column]) == n, column
    assert body["item_ids"] == list(view.item_ids)
    assert body["x"][3] == pytest.approx(float(view.umap_xy[3, 0]), abs=1e-4)
    assert body["categories"] == sorted(set(view.categories))
    assert [body["categories"][i] for i in body["category_index"]] == list(view.categories)
    assert sum(c["size"] for c in body["clusters"]) == n
    medoids = {view.item_ids[int(m)] for m in view.medoid_indices}
    assert {c["medoid_item_id"] for c in body["clusters"]} <= medoids | {None}
    assert body["thumbnail_urls"][0].endswith("256.webp")
    assert body["projection_version"].startswith("umap2d=")
    assert "thumbnail_url_template" not in body

    cached = await api.http.get("/v1/catalog/map", headers={"If-None-Match": etag})
    assert cached.status_code == 304
    assert cached.headers["etag"] == etag
    listed = await api.http.get("/v1/catalog/map", headers={"If-None-Match": f'"x", W/{etag}'})
    assert listed.status_code == 304
    gz = await api.http.get("/v1/catalog/map", headers={"Accept-Encoding": "gzip"})
    assert gz.headers["content-encoding"] == "gzip"
    assert gz.json() == body  # httpx decodes
    plain = await api.http.get("/v1/catalog/map", headers={"Accept-Encoding": "identity"})
    assert "content-encoding" not in plain.headers
    assert (
        await api.http.get("/v1/catalog/map", params={"embedding_model": "x"})
    ).status_code == 422
    missing = await api.http.get("/v1/catalog/map", params={"embedding_model": "dinov2-base"})
    assert missing.status_code == 404
    assert missing.headers["content-type"].startswith("application/problem+json")


async def test_item_detail_lists_larger_variants(api: Any) -> None:
    item = view_of(api).item_ids[11]
    variants = [
        {"format": "webp", "width": 256, "height": 256, "key": f"img/{item}/256.webp"},
        {"format": "avif", "width": 512, "height": 512, "key": f"img/{item}/512.avif"},
        {"format": "webp", "width": 512, "height": 512, "key": f"img/{item}/512.webp"},
        {"format": "webp", "width": 1024, "height": 1024, "key": f"img/{item}/1024.webp"},
    ]
    async with api.runtime.engine.begin() as conn:
        old = (
            await conn.execute(
                text("SELECT variants FROM item_images WHERE item_id = :i AND role = 'main'"),
                {"i": item},
            )
        ).scalar_one()
        await conn.execute(
            text("UPDATE item_images SET variants = CAST(:v AS jsonb) WHERE item_id = :i"),
            {"v": json.dumps(variants), "i": item},
        )
    try:
        resp = await api.http.get(f"/v1/items/{item}")
        assert resp.status_code == 200
        image = resp.json()["image"]
        assert sorted(v["width"] for v in image["variants"]) == [256, 512, 512, 1024]
        assert image["url"].endswith("/1024.webp")
        assert image["width"] == 1024
    finally:
        async with api.runtime.engine.begin() as conn:
            await conn.execute(
                text("UPDATE item_images SET variants = CAST(:v AS jsonb) WHERE item_id = :i"),
                {"v": json.dumps(old), "i": item},
            )


async def test_loader_refuses_several_active_versions(api: Any) -> None:
    async with api.runtime.engine.begin() as conn:
        pid = (
            await conn.execute(
                text(
                    "INSERT INTO projections (model, model_version, kind, version, n_items, "
                    "is_active) VALUES (:m, 'other-version', 'pca', 'p-other', 0, true) "
                    "RETURNING id"
                ),
                {"m": SYNTHETIC},
            )
        ).scalar_one()
    try:
        async with api.runtime.engine.connect() as conn:
            with pytest.raises(CatalogLoadError, match="several model versions"):
                await load_catalog(conn, EmbeddingModelName.SIGLIP2_BASE, SYNTHETIC, "http://m")
    finally:
        async with api.runtime.engine.begin() as conn:
            await conn.execute(text("DELETE FROM projections WHERE id = :i"), {"i": pid})


# ---------------------------------------------------------------------------------- eval


async def test_eval_report_404_then_200_with_etag(make_client: Any, tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    api = await make_client(eval_report_path=path)
    missing = await api.http.get("/v1/eval/report")
    assert missing.status_code == 404
    assert missing.json()["type"] == "urn:tastegraph:problem:not-found"
    report = {
        "schema_version": 1,
        "generated_at": "2026-12-29T12:00:00Z",
        "command": "make eval",
        "git_sha": None,
        "strategies": {"random": {"p_at_10": None}},
    }
    path.write_text(json.dumps(report))
    resp = await api.http.get("/v1/eval/report")
    assert resp.status_code == 200
    assert resp.json() == report  # verbatim, extra members kept
    etag = resp.headers["etag"]
    assert (
        await api.http.get("/v1/eval/report", headers={"If-None-Match": etag})
    ).status_code == 304
    path.write_text(json.dumps({**report, "command": "make eval-smoke"}))
    changed = await api.http.get("/v1/eval/report", headers={"If-None-Match": etag})
    assert changed.status_code == 200
    assert changed.headers["etag"] != etag
    path.write_text("not json")
    assert (await api.http.get("/v1/eval/report")).status_code == 404


async def test_eval_report_default_candidates(make_settings: Any) -> None:
    settings = make_settings()
    names = [p.name for p in settings.eval_report_candidates]
    assert names == ["report.json", "results.json"]
    assert all(p.parent.name == "eval" for p in settings.eval_report_candidates)


# --------------------------------------------------------------------------------- purge


async def test_purge_deletes_idle_sessions_with_their_log(
    api: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], database_url: str
) -> None:
    old_sid, old_auth = await api.new_session()
    await api.swipe(old_sid, old_auth, view_of(api).item_ids[0])
    fresh_sid, _ = await api.new_session()
    engine = api.runtime.engine
    async with engine.begin() as conn:
        await conn.execute(
            text(
                "UPDATE sessions SET last_seen_at = now() - make_interval(days => :d) WHERE id = :s"
            ),
            {"d": 40, "s": uuid.UUID(old_sid)},
        )
    dry = await purge_idle_sessions(engine, 30, dry_run=True)
    assert dry.dry_run is True
    assert dry.sessions >= 1
    assert dry.events >= 1
    assert await log_of(api, old_sid)  # dry run deleted nothing

    monkeypatch.setenv("TASTEGRAPH_DATABASE_URL", database_url)
    await asyncio.to_thread(purge_main, ["--idle-days", "30", "--batch", "1"])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["sessions"] >= 1
    assert out["dry_run"] is False
    assert await log_of(api, old_sid) == []
    async with engine.connect() as conn:
        left = (
            await conn.execute(
                text("SELECT id FROM sessions WHERE id = ANY(:ids)"),
                {"ids": [uuid.UUID(old_sid), uuid.UUID(fresh_sid)]},
            )
        ).all()
        states = (
            await conn.execute(
                text("SELECT count(*) FROM strategy_states WHERE session_id = :s"),
                {"s": uuid.UUID(old_sid)},
            )
        ).scalar_one()
    assert [str(r.id) for r in left] == [fresh_sid]
    assert states == 0
    with pytest.raises(ValueError, match="idle_days"):
        await purge_idle_sessions(engine, 0)
    with pytest.raises(ValueError, match="batch"):
        await purge_idle_sessions(engine, 1, batch=0)
    assert (await purge_idle_sessions(engine, 30)).sessions == 0


# ------------------------------------------------------------------------- state loading


async def test_load_state_roundtrip_of_switched_state(api: Any) -> None:
    sid, auth = await api.new_session()
    await swipe_served(api, sid, auth, 1, "like")
    await api.http.put(
        f"/v1/sessions/{sid}/strategy", json={"strategy": "rocchio_mmr"}, headers=auth
    )
    state = load_state(await stored(api, sid, "rocchio_mmr"), view_of(api))
    assert state.event_count == len(await log_of(api, sid))


# ------------------------------------------------------------- every registered strategy


@pytest.mark.parametrize(
    "strategy", ["random", "popularity", "rocchio_mmr", "bayes_bt", "multifacet", "hybrid"]
)
async def test_full_journey_on_every_registered_strategy(api: Any, strategy: str) -> None:
    if strategy not in available():
        pytest.skip(f"{strategy} is not registered in tastegraph_ml yet")
    sid, auth = await api.new_session(strategy=strategy)
    await swipe_served(api, sid, auth, 3, "like")
    await swipe_served(api, sid, auth, 1, "dislike")
    pair = await next_items(api, sid, auth, "pair", 1)
    assert len(pair["items"]) == 2
    left, right = (i["item"]["id"] for i in pair["items"])
    resp = await post(
        api, sid, auth, {"kind": "pair", "left_id": left, "right_id": right, "outcome": "both"}
    )
    assert resp.status_code == 201, resp.text
    grid = await next_items(api, sid, auth, "grid", 9)
    assert len(grid["items"]) == 9
    shown = [i["item"]["id"] for i in grid["items"]]
    resp = await post(api, sid, auth, {"kind": "grid", "shown_ids": shown, "picked_ids": shown[:3]})
    assert resp.status_code == 201, resp.text
    recs = (await api.http.get(f"/v1/sessions/{sid}/recommendations", headers=auth)).json()
    assert recs["strategy"] == strategy
    assert recs["items"]
    item = recs["items"][0]["item"]["id"]
    exp = await api.http.get(f"/v1/sessions/{sid}/items/{item}/explanation", headers=auth)
    assert exp.status_code == 200, exp.text
    assert exp.json()["reasoning"] == recs["items"][0]["reasoning"]
    prof = await api.http.get(f"/v1/sessions/{sid}/profile", headers=auth)
    assert prof.status_code == 200, prof.text
    for facet in prof.json()["facets"][:1]:
        edit = await patch(
            api, sid, auth, {"kind": "boost_facet", "facet_id": facet["id"], "factor": 1.5}
        )
        assert edit.status_code == 200, edit.text
    lab = await api.http.get(f"/v1/sessions/{sid}/lab", headers=auth)
    assert lab.status_code == 200, lab.text
    assert lab.json()["state_summary"]
    await assert_state_is_replay(api, sid, strategy)
    target = "rocchio_mmr" if strategy != "rocchio_mmr" else "random"
    cmp = await api.http.post(
        f"/v1/sessions/{sid}/lab", json={"strategies": [strategy, target], "n": 8}, headers=auth
    )
    assert cmp.status_code == 200, cmp.text
    switched = await api.http.put(
        f"/v1/sessions/{sid}/strategy", json={"strategy": target}, headers=auth
    )
    assert switched.status_code == 200, switched.text
    await assert_state_is_replay(api, sid, target)
    back = await api.http.put(
        f"/v1/sessions/{sid}/strategy", json={"strategy": strategy}, headers=auth
    )
    assert back.json()["replayed_events"] == 0  # nothing happened on the other strategy
    await assert_state_is_replay(api, sid, strategy)
