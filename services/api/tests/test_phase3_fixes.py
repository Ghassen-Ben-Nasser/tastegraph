"""Regression tests for the Phase 3 review and QA findings in the API (phase3-findings.md)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from sqlalchemy import text

from tastegraph_api.schemas import EmbeddingModelName

pytestmark = pytest.mark.anyio


def _view(api: Any) -> Any:
    cat = api.runtime.catalogs.get(EmbeddingModelName.SIGLIP2_BASE)
    assert cat is not None
    return cat.view


# ------------------------------------------------------------ RV3-01: score parts end to end


@pytest.mark.parametrize("strategy", ["bayes_bt", "hybrid", "multifacet"])
async def test_explanation_score_parts_come_from_a_real_strategy(
    make_client: Any, strategy: str
) -> None:
    api = await make_client(default_strategy=strategy)
    sid, auth = await api.new_session()
    view = _view(api)
    for item in view.item_ids[:6]:
        resp = await api.swipe(sid, auth, item)
        assert resp.status_code == 201, resp.text
    recs = (await api.http.get(f"/v1/sessions/{sid}/recommendations", headers=auth)).json()
    assert recs["strategy"] == strategy
    rec = recs["items"][0]
    exp = (
        await api.http.get(
            f"/v1/sessions/{sid}/items/{rec['item']['id']}/explanation", headers=auth
        )
    ).json()
    parts = exp["score_parts"]
    assert parts is not None
    assert set(parts) == {"taste_match", "uncertainty"}
    assert sum(parts.values()) == pytest.approx(rec["score"], abs=1e-5)


async def test_rocchio_score_parts_reach_the_explanation(make_client: Any) -> None:
    api = await make_client(default_strategy="rocchio_mmr")
    sid, auth = await api.new_session()
    view = _view(api)
    for item in view.item_ids[:4]:
        await api.swipe(sid, auth, item)
    recs = (await api.http.get(f"/v1/sessions/{sid}/recommendations", headers=auth)).json()
    rec = recs["items"][0]
    exp = (
        await api.http.get(
            f"/v1/sessions/{sid}/items/{rec['item']['id']}/explanation", headers=auth
        )
    ).json()
    assert exp["score_parts"] is not None
    assert {"prior", "likes"} <= set(exp["score_parts"])
    assert sum(exp["score_parts"].values()) == pytest.approx(rec["score"], abs=1e-5)


# -------------------------------------------- QA3: one recommendation page per state version


async def test_strip_grid_and_lab_sizes_show_prefixes_of_one_page(make_client: Any) -> None:
    api = await make_client(default_strategy="bayes_bt")
    sid, auth = await api.new_session()
    view = _view(api)
    for item in view.item_ids[:5]:
        await api.swipe(sid, auth, item)

    async def ids(n: int) -> list[str]:
        resp = await api.http.get(
            f"/v1/sessions/{sid}/recommendations", params={"n": n}, headers=auth
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["n"] == n
        return [r["item"]["id"] for r in body["items"]]

    strip = await ids(6)  # profile strip first, then the grid, then the Lab
    grid = await ids(12)
    lab = await ids(8)
    page = await ids(24)
    assert len(strip) == 6
    assert grid[:6] == strip
    assert lab == grid[:8]
    assert page[:12] == grid
    # one served row for all four reads
    async with api.runtime.engine.connect() as conn:
        kinds = (
            await conn.execute(
                text("SELECT payload FROM events WHERE session_id = :s ORDER BY seq"),
                {"s": uuid.UUID(sid)},
            )
        ).all()
    served = [r.payload for r in kinds if r.payload.get("kind") == "served"]
    assert len(served) == 1
    assert served[0]["call"] == "recommend"
    # a larger page than the memo is a new draw, memoised in turn
    big = await ids(40)
    assert len(big) == 40
    assert await ids(6) == big[:6]
