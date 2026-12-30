"""Regression tests for the Phase 5 verification findings (docs/review/phase5-fixes.md,
"Phase 5 verification"): P5V-01 a facet boost / mute must win over category coverage.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from tastegraph_api.catalog_store import LoadedCatalog
from tastegraph_api.schemas import EmbeddingModelName
from tastegraph_api.serving import (
    CATEGORY_CAP,
    COVERAGE_WINDOW,
    facet_boosts,
    facet_edits_in_effect,
    liked_groups,
    recommend_page,
)
from tastegraph_ml import CatalogView, Facet, Scored, SelectionSlot, registry
from tastegraph_ml.strategies.random_baseline import RandomStrategy
from tastegraph_ml.types import (
    BoostFacetEvent,
    MuteFacetEvent,
    SwipeEvent,
    SwipeVerdict,
    UnmuteFacetEvent,
)

_CATEGORIES = ("chair", "table", "sofa", "lamp")


def _clustered_catalog(n: int = 160, dim: int = 16, seed: int = 0) -> LoadedCatalog:
    """Each category is its own tight cluster, so the strategy's facets line up with the
    liked categories (the lamps + rugs session of the finding)."""
    rng = np.random.default_rng(seed)
    centres = np.eye(dim, dtype=np.float32)[:4] * 3.0
    emb = rng.standard_normal((n, dim)).astype(np.float32) * 0.5 + centres[np.arange(n) % 4]
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    view = CatalogView.from_arrays(
        item_ids=[f"item-{i:04d}" for i in range(n)],
        embeddings=emb,
        reduced=np.ascontiguousarray(emb[:, :4]),
        umap_xy=rng.standard_normal((n, 2)).astype(np.float32),
        cluster_labels=np.arange(n) % 4,
        medoid_indices=np.arange(4),
        categories=[_CATEGORIES[i % 4] for i in range(n)],
        embedding_model="synthetic/clustered",
        embedding_model_version="v1",
        projection_version="synthetic-p1",
    )
    return LoadedCatalog(name=EmbeddingModelName.SIGLIP2_BASE, view=view, summaries={})


def _of(cat: LoadedCatalog, category: str) -> list[str]:
    v = cat.view
    return [i for i, c in zip(v.item_ids, v.categories, strict=True) if c == category]


def _session(name: str, seed: int) -> tuple[Any, Any, LoadedCatalog]:
    """12 lamp likes, 12 sofa likes, 12 table passes (the finding's set-up)."""
    cat = _clustered_catalog(seed=seed)
    strategy = registry.create(name)
    state = strategy.init_state(cat.view, 0)
    for i in _of(cat, "lamp")[:12] + _of(cat, "sofa")[:12]:
        state = strategy.update(state, SwipeEvent(item_id=i, verdict=SwipeVerdict.LIKE))
    for i in _of(cat, "table")[:12]:
        state = strategy.update(state, SwipeEvent(item_id=i, verdict=SwipeVerdict.DISLIKE))
    assert liked_groups(state, cat) == {"lamp": 12.0, "sofa": 12.0}  # coverage would be on
    assert len(strategy.profile(state).facets) == 2
    return strategy, state, cat


def _share(page: list[Scored], facet_id: str) -> float:
    return sum(r.facet_id == facet_id for r in page) / len(page)


def _lamp_facet(page: list[Scored], cat: LoadedCatalog) -> str:
    v = cat.view
    lamps = Counter(r.facet_id for r in page if v.categories[v.index_of(r.item_id)] == "lamp")
    facet, _ = lamps.most_common(1)[0]
    assert facet is not None
    return facet


@pytest.mark.parametrize("name", ["hybrid", "multifacet"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_p5v01_boosting_a_facet_grows_its_share_with_likes_in_two_categories(
    name: str, seed: int
) -> None:
    strategy, state, cat = _session(name, seed)
    before = recommend_page(strategy, state, 24, 0.3, cat)
    target = _lamp_facet(before, cat)
    was = _share(before, target)
    assert was < 1
    boosted = strategy.update(state, BoostFacetEvent(facet_id=target, factor=2.0))
    assert facet_edits_in_effect(strategy, boosted)
    assert facet_boosts(strategy, boosted) == {
        f.facet_id: (2.0 if f.facet_id == target else 1.0) for f in strategy.profile(boosted).facets
    }
    after = recommend_page(strategy, boosted, 24, 0.3, cat)
    # Before the fix the per-category quotas pinned the lamps' slots: 0.5 -> 0.5.
    assert _share(after, target) > was
    v = cat.view
    for start in (0, COVERAGE_WINDOW):
        block = Counter(v.categories[v.index_of(r.item_id)] for r in after[start : start + 12])
        assert block["lamp"] > CATEGORY_CAP  # the boosted look may pass the unboosted cap
        assert block["sofa"] >= 1  # coverage still holds the other liked category
        assert set(block) == {"lamp", "sofa"}


class _TwoLooks(RandomStrategy):
    """Lamps are facet ``fa``, sofas ``fb``. The ranking leads with lamps; a boost of ``fb``
    moves every third rank to a sofa (the strategy applies the boost, but ``fb`` still holds
    fewer of its own ranks than coverage gave it before the boost)."""

    def __init__(self, cat: LoadedCatalog) -> None:
        self.lamps, self.sofas = _of(cat, "lamp"), _of(cat, "sofa")
        self.rest = [i for i in cat.view.item_ids if i not in self.lamps + self.sofas]

    def _boost(self, state: Any) -> float:
        b = 1.0
        for _, event in state.ledger.history:
            if isinstance(event, BoostFacetEvent) and event.facet_id == "fb":
                b *= event.factor
        return b

    def recommend(self, state: Any, n: int, diversity: float) -> Any:
        lamps, sofas = iter(self.lamps), iter(self.sofas)
        ranking: list[tuple[str, str]] = []
        boosted = self._boost(state) > 1.0
        for r in range(len(self.lamps) + len(self.sofas)):
            pick = (r % 3 == 2) if boosted else (r >= len(self.lamps))
            item = next(sofas, None) if pick else next(lamps, None)
            if item is None:
                item = next(lamps, None) or next(sofas)
            ranking.append((item, "fb" if item in self.sofas else "fa"))
        ranking += [(i, "fa") for i in self.rest]
        return [
            Scored(item_id=i, score=-float(r), reasoning="", slot=SelectionSlot.EXPLOIT, facet_id=f)
            for r, (i, f) in enumerate(ranking[:n])
        ], state

    def profile(self, state: Any) -> Any:
        looks = (
            Facet("fa", 0.5, 0.5, 12, (self.lamps[0],)),
            Facet("fb", 0.5, 0.5, 12, (self.sofas[0],), boost=self._boost(state)),
        )
        return replace(super().profile(state), facets=looks)


def test_p5v01_a_boost_never_lowers_the_boosted_facets_share_below_the_coverage_page() -> None:
    """Turning coverage off on a boost (the first fix) let the share fall: coverage had given
    ``fb`` 6 of 12 and the boosted ranking alone gives it 4 of 12. With the boost scaling the
    quotas and caps, ``fb`` gets more than before."""
    cat = _clustered_catalog()
    strategy = _TwoLooks(cat)
    state = strategy.init_state(cat.view, 0)
    for i in _of(cat, "lamp")[-6:] + _of(cat, "sofa")[-6:]:
        state = strategy.update(state, SwipeEvent(item_id=i, verdict=SwipeVerdict.LIKE))
    before = recommend_page(strategy, state, 24, 0.3, cat)
    assert _share(before, "fb") == 0.5
    boosted = strategy.update(state, BoostFacetEvent(facet_id="fb", factor=2.0))
    plain, _ = strategy.recommend(boosted, 24, 0.3)
    assert _share(plain, "fb") < 0.5  # what coverage-off served
    after = recommend_page(strategy, boosted, 24, 0.3, cat)
    assert _share(after, "fb") > 0.5


@pytest.mark.parametrize("name", ["hybrid", "multifacet"])
def test_p5v01_a_muted_facets_category_gets_no_guaranteed_slots(name: str) -> None:
    strategy, state, cat = _session(name, 0)
    before = recommend_page(strategy, state, 24, 0.3, cat)
    target = _lamp_facet(before, cat)
    muted = strategy.update(state, MuteFacetEvent(facet_id=target))
    assert liked_groups(muted, cat)["lamp"] == 12.0  # the likes are still there
    after = recommend_page(strategy, muted, 24, 0.3, cat)
    v = cat.view
    assert [r for r in after if r.facet_id == target] == []
    # The page is the strategy's own ranking: no quota for the muted look. Before the fix
    # coverage refilled the lamps' 6 guaranteed slots per 12 from items outside the facet.
    plain, _ = strategy.recommend(muted, 24, 0.3)
    assert [r.item_id for r in after] == [r.item_id for r in plain]
    lamps = [r for r in after[:12] if v.categories[v.index_of(r.item_id)] == "lamp"]
    assert len(lamps) <= 1
    # Unmuting restores the coverage page exactly.
    unmuted = strategy.update(muted, UnmuteFacetEvent(facet_id=target))
    assert not facet_edits_in_effect(strategy, unmuted)
    again = recommend_page(strategy, unmuted, 24, 0.3, cat)
    assert [r.item_id for r in again] == [r.item_id for r in before]


def test_p5v01_neutral_edits_keep_coverage_and_no_edits_skip_the_profile() -> None:
    strategy, state, _ = _session("hybrid", 0)
    facets = [f.facet_id for f in strategy.profile(state).facets]
    calls: list[int] = []

    class _Counting:
        def __getattr__(self, attr: str) -> Any:
            return getattr(strategy, attr)

        def profile(self, st: Any) -> Any:
            calls.append(1)
            return strategy.profile(st)

    counting: Any = _Counting()
    assert not facet_edits_in_effect(counting, state)
    assert calls == []  # no mute / boost in the log: the profile is not built
    same = state
    for f in facets:  # every facet boosted alike leaves the mix unchanged
        same = strategy.update(same, BoostFacetEvent(facet_id=f, factor=2.0))
    assert not facet_edits_in_effect(counting, same)
    assert calls == [1]
    unknown = strategy.update(state, BoostFacetEvent(facet_id="fnotafacet", factor=2.0))
    assert not facet_edits_in_effect(strategy, unknown)
    one = strategy.update(state, BoostFacetEvent(facet_id=facets[0], factor=2.0))
    assert facet_edits_in_effect(strategy, one)
    assert facet_edits_in_effect(strategy, strategy.update(state, MuteFacetEvent(facets[1])))


def test_p5v01_a_state_without_a_ledger_has_no_facet_edits() -> None:
    assert not facet_edits_in_effect(registry.create("random"), object())
