"""Example sessions (``POST /v1/sessions/example``) and journey events (``POST .../journey``).

Landing "See an example result" clones a fresh session per visitor from a committed fixture;
the early-results screen after stage 1 logs the visitor's choice. Both are logged in
``journey_events``, which is never replayed (ADR-0005 amendment 2026-12-31).
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import text

from tastegraph_api import example
from tastegraph_api.db.models import JOURNEY_KINDS
from tastegraph_api.schemas import JourneyEventKind
from tastegraph_ml import LoggedEvent, create, event_from_dict, event_to_dict, replay
from tastegraph_ml.testing import synthetic_catalog
from tastegraph_ml.types import GridEvent, PairEvent, SwipeEvent

pytestmark = pytest.mark.anyio

IDS = [f"item-{i:04d}" for i in range(60)]


def _fixture(tmp_path: Path, ids: list[str] = IDS, name: str = "fx.json") -> Path:
    """A small fixture on synthetic ids: 12 swipes, 3 pairs, one grid of 9."""
    reactions: list[Any] = [
        SwipeEvent(ids[i], "like" if i % 3 else "dislike", 900) for i in range(12)
    ]
    reactions += [PairEvent(ids[12 + 2 * i], ids[13 + 2 * i], "left", 1500) for i in range(3)]
    reactions.append(GridEvent(tuple(ids[20:29]), (ids[21], ids[24]), 5000))
    path = tmp_path / name
    path.write_text(
        json.dumps(
            {
                "id": "test-fixture",
                "catalog": "synthetic",
                "seed": 4242,
                "reactions": [event_to_dict(e) for e in reactions],
            }
        )
    )
    return path


async def _example(api: Any, **body: Any) -> Any:
    return await api.http.post("/v1/sessions/example", json=body or None)


async def _log(api: Any, sid: str) -> list[Any]:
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


async def _journey_rows(api: Any, sid: str) -> list[Any]:
    async with api.runtime.engine.connect() as conn:
        return list(
            (
                await conn.execute(
                    text(
                        "SELECT kind, payload, client_ts FROM journey_events "
                        "WHERE session_id = :sid ORDER BY id"
                    ),
                    {"sid": sid},
                )
            ).all()
        )


async def _stored_state(api: Any, sid: str) -> tuple[dict[str, Any], int, str]:
    async with api.runtime.engine.connect() as conn:
        row = (
            await conn.execute(
                text(
                    "SELECT st.state, st.version, s.seed, s.strategy FROM strategy_states st "
                    "JOIN sessions s ON s.id = st.session_id WHERE st.session_id = :sid"
                ),
                {"sid": sid},
            )
        ).one()
    return row.state, int(row.seed), row.strategy


# ------------------------------------------------------------------------------ the fixture


def test_committed_fixture_is_valid_and_small() -> None:
    fixture = example.load_fixture()
    assert fixture.catalog == "pv2-af83dde02a35"
    assert 0 < len(fixture.reactions) <= example.MAX_FIXTURE_REACTIONS
    kinds = [type(r).__name__ for r in fixture.reactions]
    # The three stage targets are met (swipe 10, pair 12, grid 1), so the example is complete.
    assert kinds.count("SwipeEvent") >= 10
    assert kinds.count("PairEvent") >= 12
    assert kinds.count("GridEvent") >= 1
    # Every reaction answers its own served row, so no item is answered twice in one mode.
    swiped = [r.item_id for r in fixture.reactions if isinstance(r, SwipeEvent)]
    assert len(swiped) == len(set(swiped))


def test_load_fixture_rejects_edits_and_oversized_files(tmp_path: Path) -> None:
    bad = tmp_path / "edit.json"
    bad.write_text(
        json.dumps(
            {
                "id": "x",
                "catalog": "c",
                "seed": 1,
                "reactions": [{"kind": "set_exploration", "value": 0.5}],
            }
        )
    )
    with pytest.raises(ValueError, match="only swipe, pair and grid"):
        example.load_fixture(bad)
    big = tmp_path / "big.json"
    many = [{"kind": "swipe", "item_id": f"i{i}", "verdict": "like"} for i in range(121)]
    big.write_text(json.dumps({"id": "x", "catalog": "c", "seed": 1, "reactions": many}))
    with pytest.raises(ValueError, match=r"1\.\.120"):
        example.load_fixture(big)


@pytest.mark.parametrize("strategy", ["hybrid", "random"])
def test_build_log_is_deterministic_and_replays_bit_for_bit(tmp_path: Path, strategy: str) -> None:
    view = synthetic_catalog(n=60)
    fixture = example.load_fixture(_fixture(tmp_path))
    chosen = example.plan(fixture, lambda i: i in view)
    strat = create(strategy)
    first, log = example.build_log(strat, view, fixture.seed, chosen.reactions)
    again, _ = example.build_log(strat, view, fixture.seed, chosen.reactions)
    assert first.to_dict() == again.to_dict()
    assert len(log) == 2 * len(fixture.reactions)
    assert [e.kind for e in log[:2]] == ["served", "swipe"]
    rebuilt = replay(strat, view, fixture.seed, [LoggedEvent(i + 1, e) for i, e in enumerate(log)])
    assert rebuilt.to_dict() == first.to_dict()


def test_plan_skips_reactions_on_missing_items(tmp_path: Path) -> None:
    fixture = example.load_fixture(_fixture(tmp_path))
    gone = {"item-0001", "item-0013", "item-0022"}  # a swipe, a pair side, a grid cell
    chosen = example.plan(fixture, lambda i: i not in gone)
    assert chosen.skipped == 3
    assert chosen.applied == len(fixture.reactions) - 3


# ------------------------------------------------------------------------- example sessions


async def test_example_session_is_a_fresh_filled_session_per_visitor(
    make_client: Any, tmp_path: Path
) -> None:
    api = await make_client(default_strategy="hybrid")
    api.runtime.service.example_fixture = _fixture(tmp_path)
    first = await _example(api, origin="landing")
    second = await _example(api)
    assert first.status_code == second.status_code == 201, first.text
    a, b = first.json(), second.json()
    assert a["session"]["id"] != b["session"]["id"], "clone per visitor"
    assert a["resume_token"] != b["resume_token"]
    assert first.headers["location"] == f"/v1/sessions/{a['session']['id']}"
    assert first.headers["cache-control"] == "no-store"
    session = a["session"]
    assert session["strategy"] == "hybrid"
    assert session["stats"]["by_mode"] == {"swipe": 12, "pair": 3, "grid": 1, "feed": 0}
    sid = session["id"]
    rows = await _log(api, sid)
    assert [r.seq for r in rows] == list(range(1, 33))
    assert [r.kind for r in rows[:4]] == ["served", "swipe", "served", "swipe"]
    assert rows[0].mode == "swipe"
    assert rows[0].idempotency_key.startswith("served:")
    assert rows[1].idempotency_key == "example:test-fixture:2"
    assert rows[-2].mode == "grid"
    assert rows[-1].kind == "grid"
    # The stored state is exactly a replay of the stored log (ADR-0005 decision 1).
    stored, seed, strategy = await _stored_state(api, sid)
    assert seed == 4242
    view = api.runtime.catalogs.get(api.runtime.service.default_embedding).view
    log = [LoggedEvent(r.seq, event_from_dict(r.payload)) for r in rows]
    assert replay(api.runtime.service.strategy(strategy), view, seed, log).to_dict() == stored
    # Same fixture, same catalog: the second visitor's state is identical, bit for bit.
    assert (await _stored_state(api, b["session"]["id"]))[0] == stored
    journey = await _journey_rows(api, sid)
    assert [(j.kind, j.payload) for j in journey] == [
        (
            "example_session_created",
            {
                "kind": "example_session_created",
                "origin": "landing",
                "fixture": "test-fixture",
                "applied": 16,
                "skipped": 0,
            },
        )
    ]


async def test_a_visitor_cannot_change_another_visitors_example(api: Any, tmp_path: Path) -> None:
    api.runtime.service.example_fixture = _fixture(tmp_path)
    one = (await _example(api)).json()
    two = (await _example(api)).json()
    auth_one = {"Authorization": f"Bearer {one['resume_token']}"}
    sid_two = two["session"]["id"]
    before = await _stored_state(api, sid_two)
    # The first visitor's token does not open the second session.
    denied = await api.http.get(f"/v1/sessions/{sid_two}", headers=auth_one)
    assert denied.status_code == 401
    # Reacting in their own copy leaves the other copy untouched.
    sid_one = one["session"]["id"]
    assert (await api.swipe(sid_one, auth_one, "item-0050")).status_code == 201
    edit = await api.http.patch(
        f"/v1/sessions/{sid_one}/profile",
        json={"edits": [{"kind": "remove_item", "item_id": "item-0002"}]},
        headers={**auth_one, "Idempotency-Key": "e-1"},
    )
    assert edit.status_code == 200, edit.text
    assert await _stored_state(api, sid_two) == before


async def test_example_skips_missing_items_and_logs_how_many(api: Any, tmp_path: Path) -> None:
    ids = list(IDS)
    ids[1] = "not-in-catalog"  # one swipe of 16 reactions: 15 / 16 >= 0.8
    api.runtime.service.example_fixture = _fixture(tmp_path, ids)
    resp = await _example(api)
    assert resp.status_code == 201, resp.text
    sid = resp.json()["session"]["id"]
    assert resp.json()["session"]["stats"]["by_mode"]["swipe"] == 11
    assert len(await _log(api, sid)) == 30
    payload = (await _journey_rows(api, sid))[0].payload
    assert (payload["applied"], payload["skipped"]) == (15, 1)


async def _session_count(api: Any) -> int:
    async with api.runtime.engine.connect() as conn:
        return int((await conn.execute(text("SELECT count(*) FROM sessions"))).scalar_one())


async def test_example_is_refused_when_its_items_are_not_in_the_catalog(
    api: Any, tmp_path: Path
) -> None:
    # The committed fixture names items of the real catalog; the test catalog is synthetic.
    before = await _session_count(api)
    resp = await _example(api)
    assert resp.status_code == 503
    assert resp.headers["content-type"] == "application/problem+json"
    assert resp.json()["type"] == "urn:tastegraph:problem:example-unavailable"
    assert await _session_count(api) == before, "nothing is written"
    # Too many missing (4 of 16 > 20 %): refused too, never half-built.
    ids = list(IDS)
    for i in (0, 1, 2, 3):
        ids[i] = f"gone-{i}"
    api.runtime.service.example_fixture = _fixture(tmp_path, ids, "most.json")
    assert (await _example(api)).status_code == 503
    # An unreadable fixture is the same clear 503.
    api.runtime.service.example_fixture = tmp_path / "missing.json"
    assert (await _example(api)).json()["type"] == "urn:tastegraph:problem:example-unavailable"
    assert await _session_count(api) == before


async def test_example_rejects_unknown_origins_and_fields(api: Any, tmp_path: Path) -> None:
    api.runtime.service.example_fixture = _fixture(tmp_path)
    assert (await _example(api, origin="email")).status_code == 422
    assert (await _example(api, strategy="random")).status_code == 422


async def test_example_draws_from_the_session_and_example_buckets(
    make_client: Any, tmp_path: Path
) -> None:
    api = await make_client(example_rate_per_s=0.01, example_rate_burst=2)
    api.runtime.service.example_fixture = _fixture(tmp_path)
    statuses = [(await _example(api)).status_code for _ in range(3)]
    assert statuses == [201, 201, 429]
    # The example has its own bucket: the Lab bucket is not touched (review R3).
    assert api.runtime.lab_limiter.peek("127.0.0.1").remaining >= 9_000
    limited = await make_client(session_rate_per_s=0.01, session_rate_burst=1)
    limited.runtime.service.example_fixture = _fixture(tmp_path)
    assert (await limited.http.post("/v1/sessions")).status_code == 201
    assert (await _example(limited)).status_code == 429, "shares the session-creation bucket"


async def test_a_refused_example_spends_no_session_token(make_client: Any, tmp_path: Path) -> None:
    """Review R3: every bucket is checked before any is charged."""
    api = await make_client(
        session_rate_per_s=0.01,
        session_rate_burst=1,
        example_rate_per_s=0.01,
        example_rate_burst=1,
    )
    api.runtime.service.example_fixture = _fixture(tmp_path)
    api.runtime.example_limiter.hit("127.0.0.1")  # the example bucket is empty
    assert (await _example(api)).status_code == 429
    # The one session-creation token is still there for a plain session.
    assert (await api.http.post("/v1/sessions")).status_code == 201
    assert (await api.http.post("/v1/sessions")).status_code == 429


async def test_example_built_on_another_catalog_logs_a_warning(
    api: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Review R4: the fixture's catalog is compared with the loaded projection version."""
    service = api.runtime.service
    loaded = api.runtime.catalogs.get(service.default_embedding).view.projection_version
    metric = api.runtime.metrics.example_catalog_mismatch
    service.example_fixture = _fixture(tmp_path)  # made on "synthetic"
    caplog.set_level(logging.WARNING, logger="tastegraph")
    before = metric._value.get()
    assert (await _example(api)).status_code == 201
    warned = [r for r in caplog.records if r.getMessage().startswith("example fixture was made")]
    assert len(warned) == 1
    assert (warned[0].fixture_catalog, warned[0].loaded_catalog) == ("synthetic", loaded)
    assert metric._value.get() == before + 1
    # Same catalog: no warning.
    raw = json.loads(service.example_fixture.read_text())
    matching = tmp_path / "match.json"
    matching.write_text(json.dumps({**raw, "catalog": loaded}))
    service.example_fixture = matching
    caplog.clear()
    assert (await _example(api)).status_code == 201
    assert not [r for r in caplog.records if r.getMessage().startswith("example fixture was")]
    assert metric._value.get() == before + 1


async def test_example_fixture_setting_points_the_service_at_another_file(
    make_client: Any, tmp_path: Path
) -> None:
    """Review QA-ER-01: the CI stack serves a fixture made on its synthetic catalog."""
    path = _fixture(tmp_path)
    api = await make_client(example_fixture=path)
    assert api.runtime.service.example_fixture == path
    assert (await _example(api)).status_code == 201
    default = await make_client()
    assert default.runtime.service.example_fixture == example.FIXTURE_PATH


def _fixture_script() -> Any:
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_example_fixture.py"
    spec = importlib.util.spec_from_file_location("make_example_fixture", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_auto_fixture_is_valid_on_any_catalog(tmp_path: Path) -> None:
    """``make_example_fixture.py --auto`` (used by make e2e-stack-seed) on a synthetic catalog."""
    script = _fixture_script()
    view = synthetic_catalog(n=120)
    cat = SimpleNamespace(view=view, servable=lambda i: i in view)
    built = script.build_fixture(cat, auto=True)
    assert built == script.build_fixture(cat, auto=True), "deterministic"
    assert built["catalog"] == view.projection_version
    path = tmp_path / "auto.json"
    path.write_text(json.dumps(built))
    fixture = example.load_fixture(path)
    assert example.plan(fixture, cat.servable).skipped == 0
    swiped = [r.item_id for r in fixture.reactions if isinstance(r, SwipeEvent)]
    assert len(swiped) == len(set(swiped)) == 28
    # The liked looks are the two largest clusters (ties: the lower label): 0 and 1 here.
    labels = dict(zip(view.item_ids, (int(c) for c in view.cluster_labels), strict=True))
    liked = {
        labels[r.item_id]
        for r in fixture.reactions
        if isinstance(r, SwipeEvent) and r.verdict == "like"
    }
    assert liked == {0, 1}
    with pytest.raises(SystemExit, match="too small"):
        script.build_fixture(
            SimpleNamespace(view=synthetic_catalog(n=40), servable=bool), auto=True
        )


# --------------------------------------------------------------------------- journey events


async def test_journey_event_is_logged_without_touching_the_strategy_state(api: Any) -> None:
    sid, auth = await api.new_session(seed=7)
    await api.swipe(sid, auth, "item-0003")
    before = (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).json()
    state_before = await _stored_state(api, sid)
    log_before = await _log(api, sid)
    for choice in ("refine", "skip"):
        resp = await api.http.post(
            f"/v1/sessions/{sid}/journey",
            json={
                "event": {"kind": "early_results_choice", "choice": choice},
                "client_ts": "2026-12-31T10:00:00Z",
            },
            headers=auth,
        )
        assert resp.status_code == 201, resp.text
        assert resp.json()["kind"] == "early_results_choice"
        assert resp.json()["event_id"] >= 1
    rows = await _journey_rows(api, sid)
    assert [r.payload["choice"] for r in rows] == ["refine", "skip"]
    assert rows[0].client_ts is not None
    after = (await api.http.get(f"/v1/sessions/{sid}", headers=auth)).json()
    assert after["state_version"] == before["state_version"]
    assert after["stats"] == before["stats"]
    assert await _stored_state(api, sid) == state_before
    assert await _log(api, sid) == log_before, "nothing reaches the strategy log"
    # A strategy switch replays the log; the journey rows are not part of it.
    switched = await api.http.put(
        f"/v1/sessions/{sid}/strategy", json={"strategy": "popularity"}, headers=auth
    )
    assert switched.status_code == 200, switched.text
    assert switched.json()["replayed_events"] == len(log_before)


async def test_journey_event_validation_auth_and_cap(api: Any) -> None:
    sid, auth = await api.new_session(seed=8)
    url = f"/v1/sessions/{sid}/journey"
    ok = {"event": {"kind": "early_results_choice", "choice": "skip"}}
    assert (await api.http.post(url, json=ok)).status_code == 401
    bad_auth = {"Authorization": "Bearer x"}
    assert (await api.http.post(url, json=ok, headers=bad_auth)).status_code == 401
    bad = {"event": {"kind": "early_results_choice", "choice": "later"}}
    assert (await api.http.post(url, json=bad, headers=auth)).status_code == 422
    server_only = {"event": {"kind": "example_session_created", "origin": "landing"}}
    assert (await api.http.post(url, json=server_only, headers=auth)).status_code == 422
    missing = await api.http.post("/v1/sessions/nope/journey", json=ok, headers=auth)
    assert missing.status_code == 404
    from tastegraph_api.service import MAX_JOURNEY_EVENTS  # noqa: PLC0415

    for _ in range(MAX_JOURNEY_EVENTS):
        assert (await api.http.post(url, json=ok, headers=auth)).status_code == 201
    capped = await api.http.post(url, json=ok, headers=auth)
    assert capped.status_code == 422
    assert capped.json()["type"] == "urn:tastegraph:problem:journey-event-limit"


async def test_journey_cap_holds_under_concurrent_posts(api: Any) -> None:
    """Review R1: the count and the insert are serialised per session (row lock)."""
    from tastegraph_api.service import MAX_JOURNEY_EVENTS  # noqa: PLC0415

    sid, auth = await api.new_session(seed=10)
    url = f"/v1/sessions/{sid}/journey"
    ok = {"event": {"kind": "early_results_choice", "choice": "refine"}}
    for _ in range(MAX_JOURNEY_EVENTS - 3):
        assert (await api.http.post(url, json=ok, headers=auth)).status_code == 201
    statuses = await asyncio.gather(*(api.http.post(url, json=ok, headers=auth) for _ in range(12)))
    assert sorted(r.status_code for r in statuses) == [201] * 3 + [422] * 9
    assert len(await _journey_rows(api, sid)) == MAX_JOURNEY_EVENTS


async def test_journey_on_a_deleted_session_is_401_and_counts_only_commits(
    api: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reviews R2 and QA-ER-05: no bare 500 on a vanished session; the metric counts commits."""
    from sqlalchemy.exc import IntegrityError  # noqa: PLC0415

    service = api.runtime.service
    counter = api.runtime.metrics.journey_events_total.labels(kind="early_results_choice")
    sid, auth = await api.new_session(seed=11)
    url = f"/v1/sessions/{sid}/journey"
    ok = {"event": {"kind": "early_results_choice", "choice": "skip"}}
    before = counter._value.get()
    assert (await api.http.post(url, json=ok, headers=auth)).status_code == 201
    assert counter._value.get() == before + 1

    # The FK insert fails (as when the session went between two statements): 401, not 500,
    # and the rolled-back row is not counted.
    async def failing(*_: Any, **__: Any) -> int:
        raise IntegrityError("INSERT INTO journey_events", {}, Exception("fk violation"))

    monkeypatch.setattr(service, "_journey", failing)
    resp = await api.http.post(url, json=ok, headers=auth)
    assert resp.status_code == 401
    assert resp.headers["content-type"] == "application/problem+json"
    assert counter._value.get() == before + 1
    monkeypatch.undo()

    # A capped post is not counted either.
    from tastegraph_api import service as service_module  # noqa: PLC0415

    monkeypatch.setattr(service_module, "MAX_JOURNEY_EVENTS", 1)
    assert (await api.http.post(url, json=ok, headers=auth)).status_code == 422
    assert counter._value.get() == before + 1
    monkeypatch.undo()

    # Deleted for real: 401 like an unknown session, nothing written.
    async with api.runtime.engine.begin() as conn:
        await conn.execute(text("DELETE FROM sessions WHERE id = :sid"), {"sid": sid})
    assert (await api.http.post(url, json=ok, headers=auth)).status_code == 401
    assert await _journey_rows(api, sid) == []


async def test_journey_events_are_append_only_and_go_with_their_session(api: Any) -> None:
    sid, auth = await api.new_session(seed=9)
    ok = {"event": {"kind": "early_results_choice", "choice": "refine"}}
    posted = await api.http.post(f"/v1/sessions/{sid}/journey", json=ok, headers=auth)
    assert posted.status_code == 201
    async with api.runtime.engine.connect() as conn:
        with pytest.raises(Exception, match="append-only"):
            await conn.execute(
                text("UPDATE journey_events SET kind = kind WHERE session_id = :sid"), {"sid": sid}
            )
    async with api.runtime.engine.begin() as conn:
        await conn.execute(text("DELETE FROM sessions WHERE id = :sid"), {"sid": sid})
    assert await _journey_rows(api, sid) == []


def test_journey_vocabulary_matches_the_db_check() -> None:
    assert tuple(k.value for k in JourneyEventKind) == JOURNEY_KINDS


def test_peek_answers_like_hit_without_consuming() -> None:
    from tastegraph_api.ratelimit import TokenBucketLimiter  # noqa: PLC0415

    now = [0.0]
    bucket = TokenBucketLimiter(1.0, 2, clock=lambda: now[0])
    assert bucket.peek("k").allowed
    assert bucket.peek("k").remaining == 1
    assert bucket.hit("k").allowed
    assert bucket.hit("k").allowed
    refused = bucket.peek("k")
    assert not refused.allowed
    assert refused.retry_after_s == 1
    now[0] = 1.0
    assert bucket.peek("k").allowed
    assert bucket.hit("k").allowed
    assert not bucket.peek("k").allowed
