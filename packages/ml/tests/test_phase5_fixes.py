"""Phase 5 regression tests for ml-owned review findings (docs/review/findings.md)."""

from __future__ import annotations

import tastegraph_ml
from tastegraph_ml.defaults import DEFAULT_DIVERSITY, DEFAULT_EXPLORATION
from tastegraph_ml.ledger import DEFAULT_EXPLORATION as LEDGER_EXPLORATION
from tastegraph_ml.strategies.bayes_bt import BayesBTStrategy, liked_cluster_count
from tastegraph_ml.strategies.rocchio_mmr import FACET_ID, RocchioMMRStrategy
from tastegraph_ml.testing import synthetic_catalog
from tastegraph_ml.types import (
    MuteFacetEvent,
    SelectionSlot,
    SetExplorationEvent,
    SwipeEvent,
    SwipeVerdict,
)

CATALOG = synthetic_catalog(n=40, dim=16, reduced_dim=4)
IDS = CATALOG.item_ids  # synthetic_catalog: cluster of row i is i % 4


# ------------------------------------------------------------------- COR-04 / P4-ML-06


def test_the_served_diversity_is_one_shared_constant() -> None:
    assert DEFAULT_DIVERSITY == 0.3
    assert tastegraph_ml.DEFAULT_DIVERSITY is DEFAULT_DIVERSITY
    assert DEFAULT_EXPLORATION == LEDGER_EXPLORATION == tastegraph_ml.DEFAULT_EXPLORATION


# --------------------------------------------------------------------------- COR-06


def _rocchio_after_likes(*, mute: bool, exploration: float) -> list[tastegraph_ml.Scored]:
    a = RocchioMMRStrategy()
    state = a.init_state(CATALOG, 3)
    for i in (0, 4, 8, 1, 5, 9, 2):
        state = a.update(state, SwipeEvent(item_id=IDS[i], verdict=SwipeVerdict.LIKE))
    state = a.update(state, SetExplorationEvent(value=exploration))
    if mute:
        state = a.update(state, MuteFacetEvent(facet_id=FACET_ID))
    recs, _ = a.recommend(state, 12, 0.0)
    return recs


def test_rocchio_wildcards_carry_no_facet_id() -> None:
    """Review COR-06: explore slots were tagged ``f0`` (a muted facet's slots looked active)."""
    recs = _rocchio_after_likes(mute=False, exploration=1.0)
    explore = [r for r in recs if r.slot is SelectionSlot.EXPLORE]
    exploit = [r for r in recs if r.slot is SelectionSlot.EXPLOIT]
    assert explore, "exploration 1.0 must produce wildcard slots"
    assert exploit
    assert all(r.facet_id is None for r in explore)
    assert all(r.facet_id == FACET_ID for r in exploit)


def test_a_muted_rocchio_facet_tags_none_of_its_explore_recommendations() -> None:
    recs = _rocchio_after_likes(mute=True, exploration=0.3)
    assert recs
    assert all(r.slot is SelectionSlot.EXPLORE for r in recs)
    assert {r.facet_id for r in recs} == {None}


# --------------------------------------------------------------------------- UX4-04

_NOTE = "one overall taste"


def _bayes_after_likes(rows: tuple[int, ...]) -> tuple[BayesBTStrategy, object]:
    b = BayesBTStrategy()
    state = b.init_state(CATALOG, 5)
    for i in rows:
        state = b.update(state, SwipeEvent(item_id=IDS[i], verdict=SwipeVerdict.LIKE))
    return b, state


def test_liked_cluster_count_is_the_number_of_distinct_clusters() -> None:
    import numpy as np  # noqa: PLC0415

    # rows 0, 4, 8 -> cluster 0; 1 -> 1; 6 -> 2 (cluster = row % 4): three clusters.
    assert liked_cluster_count(CATALOG, np.array([0, 4, 8, 1, 6], dtype=np.int64)) == 3
    assert liked_cluster_count(CATALOG, np.array([], dtype=np.int64)) == 0


def test_bayes_profile_says_mixed_likes_are_averaged_into_one_taste() -> None:
    """Review UX4-04: B showed one facet after likes across clusters with no explanation."""
    b, state = _bayes_after_likes((0, 1, 2, 3, 4, 5))  # clusters 0, 1, 2, 3
    profile = b.profile(state)  # type: ignore[arg-type]
    assert len(profile.facets) == 1  # still one taste direction (ranking is single-vector)
    notes = [n for n in profile.notes if _NOTE in n]
    assert len(notes) == 1
    assert "span 4 catalog clusters" in notes[0]
    assert b.diagnostics(state)["liked_clusters"] == 4  # type: ignore[arg-type]


def test_bayes_profile_has_no_mixed_taste_note_for_likes_in_one_cluster() -> None:
    b, state = _bayes_after_likes((0, 4, 8, 12))  # all cluster 0
    profile = b.profile(state)  # type: ignore[arg-type]
    assert not [n for n in profile.notes if _NOTE in n]
    assert b.diagnostics(state)["liked_clusters"] == 1  # type: ignore[arg-type]
