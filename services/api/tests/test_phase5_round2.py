"""Regression tests for the API part of the Phase 5 re-review (docs/review/phase5-fixes.md,
"Phase 5 re-review"): NEW-01 the session lock is taken only after authentication; UX4-04 / N1
the served page shares its first ranks across the categories the user liked.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from typing import Any

import pytest

from tastegraph_api.catalog_store import LoadedCatalog, display_title, family_key
from tastegraph_api.schemas import EmbeddingModelName
from tastegraph_api.serving import (
    CATEGORY_CAP,
    COVERAGE_DEPTH,
    FAMILY_CAP,
    coverage_quotas,
    liked_groups,
    recommend_page,
)
from tastegraph_ml import CatalogView, Scored, SelectionSlot
from tastegraph_ml.strategies.random_baseline import RandomStrategy
from tastegraph_ml.testing import synthetic_catalog
from tastegraph_ml.types import FeedEvent, FeedVerdict, SwipeEvent, SwipeVerdict

pytestmark = pytest.mark.anyio


class _BlockingRandom(RandomStrategy):
    """The random baseline whose ``profile`` blocks for 150 ms (a request in flight)."""

    def profile(self, state: Any) -> Any:
        time.sleep(0.15)
        return super().profile(state)


# --------------------------------------------------------------- NEW-01: auth before the lock


async def test_new01_wrong_token_requests_cannot_exhaust_the_owners_lock(make_client: Any) -> None:
    api = await make_client(
        default_strategy="random",
        strategy_workers=2,
        strategy_queue=8,
        session_max_waiters=4,
        rate_limit_enabled=False,
    )
    svc = api.runtime.service
    svc._strategies["random"] = _BlockingRandom()
    svc._vocab_of["random"] = None
    sid, auth = await api.new_session()
    in_flight = asyncio.create_task(api.http.get(f"/v1/sessions/{sid}/profile", headers=auth))
    await asyncio.sleep(0.03)
    bad = {"Authorization": "Bearer not-the-token"}
    attackers = [
        asyncio.create_task(api.http.get(f"/v1/sessions/{sid}{path}", headers=bad))
        for path in ["", "/profile", "/recommendations", "/next?mode=swipe"] * 3
    ]
    attackers += [asyncio.create_task(api.http.get(f"/v1/sessions/{sid}")) for _ in range(3)]
    await asyncio.sleep(0.03)
    # Before the fix every attacker queued on the owner's lock (holders 1 + 15 > 4 waiters).
    entry = svc.locks._entries.get(str(sid))
    assert entry is None or entry.holders <= 1
    owner = await api.http.get(f"/v1/sessions/{sid}/profile", headers=auth)
    assert owner.status_code == 200, owner.text
    statuses = [r.status_code for r in await asyncio.gather(*attackers)]
    assert statuses == [401] * len(statuses)
    assert (await in_flight).status_code == 200


# ------------------------------------------- UX4-04 / N1: category coverage on served pages


class _Ranked(RandomStrategy):
    """Returns a fixed ranking (the first ``n``) and records how much was asked for."""

    def __init__(self, ranking: list[str]) -> None:
        self.ranking = ranking
        self.asked: list[int] = []

    def recommend(self, state: Any, n: int, diversity: float) -> Any:
        self.asked.append(n)
        return [
            Scored(item_id=i, score=float(-r), reasoning=f"r{r}", slot=SelectionSlot.EXPLOIT)
            for r, i in enumerate(self.ranking[:n])
        ], state


def _catalog(n: int = 120) -> LoadedCatalog:
    view = synthetic_catalog(n=n)  # categories cycle chair, table, sofa, lamp
    return LoadedCatalog(name=EmbeddingModelName.SIGLIP2_BASE, view=view, summaries={})


def _of(view: CatalogView, category: str) -> list[str]:
    return [i for i, c in zip(view.item_ids, view.categories, strict=True) if c == category]


def _cats(view: CatalogView, ids: list[str]) -> Counter[str]:
    return Counter(view.categories[view.index_of(i)] for i in ids)


def _like(strategy: Any, state: Any, ids: list[str]) -> Any:
    for i in ids:
        state = strategy.update(state, SwipeEvent(item_id=i, verdict=SwipeVerdict.LIKE))
    return state


def test_ux4_04_likes_in_two_categories_share_the_first_screen() -> None:
    cat = _catalog()
    view = cat.view
    lamps, sofas = _of(view, "lamp"), _of(view, "sofa")
    # The strategy ranks every lamp above everything else (the lights + rugs session).
    ranking = lamps + [i for i in view.item_ids if i not in lamps]
    strategy = _Ranked(ranking)
    state = _like(strategy, strategy.init_state(view, 0), lamps[-3:] + sofas[-2:])
    assert liked_groups(state, cat) == {"lamp": 3.0, "sofa": 2.0}
    assert coverage_quotas({"lamp": 3.0, "sofa": 2.0}, 12) == {"lamp": 6, "sofa": 4}
    page = [r.item_id for r in recommend_page(strategy, state, 24, 0.3, cat)]
    assert len(page) == 24
    assert len(set(page)) == 24
    first = _cats(view, page[:12])
    # Before the fix: 12 of 12 lamps, no sofa.
    assert first["lamp"] == CATEGORY_CAP
    assert first["sofa"] >= 4
    assert _cats(view, page[12:])["lamp"] <= CATEGORY_CAP  # every block is shared
    # Inside a block the strategy's order is kept, and each item keeps its own reasoning.
    assert page[:6] == lamps[:6]
    assert [ranking.index(i) for i in page[:12]] == sorted(ranking.index(i) for i in page[:12])
    assert strategy.asked == [min(view.size, COVERAGE_DEPTH)]


def test_ux4_04_likes_in_one_category_leave_the_page_alone() -> None:
    cat = _catalog()
    view = cat.view
    lamps = _of(view, "lamp")
    strategy = _Ranked(lamps + [i for i in view.item_ids if i not in lamps])
    state = _like(strategy, strategy.init_state(view, 0), lamps[-4:] + _of(view, "sofa")[:1])
    assert liked_groups(state, cat) == {}  # one sofa like is below MIN_GROUP_WEIGHT
    page = [r.item_id for r in recommend_page(strategy, state, 24, 0.3, cat)]
    assert page == strategy.ranking[:24]
    assert strategy.asked == [24]  # exactly the old path: one call with the requested size


def test_n1_passes_in_one_category_do_not_empty_the_other_liked_categories() -> None:
    cat = _catalog()
    view = cat.view
    chairs, tables, sofas = _of(view, "chair"), _of(view, "table"), _of(view, "sofa")
    liked = chairs[-3:] + tables[-3:] + sofas[-3:]
    # After the passes the strategy's direction has flipped to lamps (the "all sofas" page):
    # lamps first, then chairs, then the rest.
    lamps = _of(view, "lamp")
    ranking = lamps + chairs + [i for i in view.item_ids if i not in lamps + chairs]
    strategy = _Ranked(ranking)
    state = _like(strategy, strategy.init_state(view, 0), liked)
    for i in chairs[:7]:
        state = strategy.update(state, FeedEvent(item_id=i, verdict=FeedVerdict.DISLIKE))
    groups = liked_groups(state, cat)
    assert "chair" not in groups  # 3 likes - 7 x 0.5 passes: the chairs' share is gone
    assert groups == {"table": 3.0, "sofa": 3.0}
    first = _cats(view, [r.item_id for r in recommend_page(strategy, state, 24, 0.3, cat)][:12])
    # k = 7 passes within one category; the first 12 still hold m >= 6 items of the categories
    # of the remaining positives (before the fix: 12 lamps, 0 tables, 0 sofas).
    assert first["table"] + first["sofa"] >= 6
    assert min(first["table"], first["sofa"]) >= 3
    assert first["lamp"] <= CATEGORY_CAP


def test_coverage_quotas_by_hand() -> None:
    assert coverage_quotas({"a": 1.0, "b": 1.0}, 12) == {"a": 6, "b": 6}
    assert coverage_quotas({"a": 10.0, "b": 2.0}, 12) == {"a": 6, "b": 2}
    assert coverage_quotas({"a": 9.0, "b": 2.0, "c": 2.0}, 12) == {"a": 6, "b": 1, "c": 1}
    many = {f"c{k:02d}": 2.0 for k in range(14)}
    q = coverage_quotas(many, 12)
    assert len(q) == 12
    assert set(q.values()) == {1}
    assert coverage_quotas({"a": 3.0, "b": 2.0}, 4) == {"a": 2, "b": 1}
    assert coverage_quotas({}, 12) == {}


def test_coverage_holds_the_family_cap_and_skips_inactive_items() -> None:
    view = synthetic_catalog(n=120)
    lamps, sofas = _of(view, "lamp"), _of(view, "sofa")
    families = {i: "one|lamp family" for i in lamps[:10]}
    cat = LoadedCatalog(
        name=EmbeddingModelName.SIGLIP2_BASE,
        view=view,
        summaries={},
        families=families,
        inactive=frozenset(sofas[:2]),
    )
    strategy = _Ranked(lamps + [i for i in view.item_ids if i not in lamps])
    state = _like(strategy, strategy.init_state(view, 0), lamps[-3:] + sofas[-2:])
    page = [r.item_id for r in recommend_page(strategy, state, 24, 0.3, cat)]
    assert sum(i in families for i in page) == FAMILY_CAP
    assert not set(page) & set(sofas[:2])
    assert len(page) == 24
    assert len(set(page)) == 24


def test_coverage_tops_up_a_short_page_when_the_catalog_runs_out() -> None:
    view = synthetic_catalog(n=24)
    lamps, sofas = _of(view, "lamp"), _of(view, "sofa")
    families = {i: "one|lamp family" for i in lamps}  # 6 lamps, one family: 4 over the cap
    cat = LoadedCatalog(
        name=EmbeddingModelName.SIGLIP2_BASE, view=view, summaries={}, families=families
    )
    strategy = _Ranked(lamps + [i for i in view.item_ids if i not in lamps])
    state = _like(strategy, strategy.init_state(view, 0), lamps[-3:] + sofas[-2:])
    page = [r.item_id for r in recommend_page(strategy, state, 24, 0.3, cat)]
    reacted = set(lamps[-3:] + sofas[-2:])  # _Ranked does not drop them; the page may hold them
    assert len(page) == 24
    assert len(set(page)) == 24
    assert set(page) >= set(view.item_ids) - reacted
    # The capped lamps come last, after every item the cap allowed.
    assert [i for i in page if i in families][:FAMILY_CAP] == lamps[:FAMILY_CAP]
    assert page[-4:] == lamps[FAMILY_CAP:]


async def test_ux4_04_served_recommendations_cover_both_liked_categories(make_client: Any) -> None:
    api = await make_client(default_strategy="random", strict_served_check=False)
    svc = api.runtime.service
    cat = api.runtime.catalogs.get(EmbeddingModelName.SIGLIP2_BASE)
    assert cat is not None
    view = cat.view
    lamps, sofas = _of(view, "lamp"), _of(view, "sofa")
    svc._strategies["random"] = _Ranked(lamps + [i for i in view.item_ids if i not in lamps])
    svc._vocab_of["random"] = None
    sid, auth = await api.new_session()
    for i in lamps[-3:] + sofas[-2:]:
        assert (await api.swipe(sid, auth, i)).status_code == 201
    recs = await api.http.get(f"/v1/sessions/{sid}/recommendations?n=12", headers=auth)
    assert recs.status_code == 200, recs.text
    counts = _cats(view, [it["item"]["id"] for it in recs.json()["items"]])
    assert counts["lamp"] == CATEGORY_CAP, counts
    assert counts["sofa"] >= 4, counts
    lab = await api.http.post(
        f"/v1/sessions/{sid}/lab",
        json={"strategies": ["random"], "n": 12, "diversity": 0.3},
        headers=auth,
    )
    assert lab.status_code == 200, lab.text
    entry = lab.json()["results"][0]  # the Lab's active entry is the same covered page
    assert [it["item"]["id"] for it in entry["items"]] == [
        it["item"]["id"] for it in recs.json()["items"]
    ]


# ------------------------------------------------- N5 display titles, N6 audience-word families


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ("50402071 Nicholas Cole Landscape Lights", "Nicholas Cole Landscape Lights"),
        ("50401110 Butterfly Lantern", "Butterfly Lantern"),
        ("14840 203 Revolving Door Wardrobe", "Revolving Door Wardrobe"),
        ("4 Cube) Shelving Unit", "4 Cube Shelving Unit"),
        ("Accent Chair (Oak", "Accent Chair Oak"),
        ("Chair (Oak) [2]", "Chair (Oak) [2]"),
        ("2-Seater Sofa", "2-Seater Sofa"),
        ("1234 Bench", "1234 Bench"),  # four digits: a model number, kept
        ("12345", "12345"),  # nothing left after the SKU: the title stays
    ],
)
def test_n5_display_titles_drop_sku_prefixes_and_unbalanced_brackets(raw: str, shown: str) -> None:
    assert display_title(raw) == shown


def test_n6_audience_words_and_dash_variants_share_one_family() -> None:
    titles = [
        "12-inch Wall Clock",
        "12-inch Wall Clock",
        "12-inch Wall Clock -Heart Emoji",
        "12-inch Wall Clock -Sunrise Kids",
        "12-inch Kids' Wall Clock",
    ]
    assert {family_key("Solimo", t) for t in titles} == {"solimo|12 inch wall clock"}
    assert family_key("Solimo", "11.25-inch Wooden Wall Clock") != family_key("Solimo", titles[0])
    assert family_key("X", "Kids") == "x|kids"  # an audience word alone is still a key
