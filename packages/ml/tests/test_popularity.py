"""Baseline ``popularity`` (ADR-0004 amendment): density prior + centroid of likes."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tastegraph_ml import registry
from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.errors import SerializationError
from tastegraph_ml.strategies.popularity import (
    PopularityParams,
    PopularityState,
    PopularityStrategy,
    density_prior,
)
from tastegraph_ml.testing import synthetic_catalog
from tastegraph_ml.types import (
    InteractionEvent,
    InteractionMode,
    MuteFacetEvent,
    PairEvent,
    PairOutcome,
    SelectionSlot,
    SetExplorationEvent,
    SwipeEvent,
    SwipeVerdict,
    UndoEvent,
)

P = PopularityStrategy()


def uneven_catalog(seed: int = 0) -> CatalogView:
    """Clusters of sizes 10 / 6 / 3 / 1; cluster 3 has no listed medoid."""
    rng = np.random.default_rng(seed)
    labels = np.asarray([0] * 10 + [1] * 6 + [2] * 3 + [3] * 1)
    emb = rng.standard_normal((labels.size, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return CatalogView.from_arrays(
        item_ids=[f"u{i:03d}" for i in range(labels.size)],
        embeddings=emb,
        reduced=np.ascontiguousarray(emb[:, :2]),
        umap_xy=rng.standard_normal((labels.size, 2)).astype(np.float32),
        cluster_labels=labels,
        medoid_indices=np.asarray([3, 12, 17]),
        categories=["lamp"] * labels.size,
        embedding_model="synthetic/uneven",
        embedding_model_version="v1",
        projection_version="p1",
    )


UNEVEN = uneven_catalog()
CATALOG = synthetic_catalog(n=40, dim=16)
IDS = CATALOG.item_ids


def run(events: list[InteractionEvent], catalog: CatalogView = CATALOG) -> PopularityState:
    state = P.init_state(catalog, 0)
    for ev in events:
        state = P.update(state, ev)
    return state


def test_density_prior_is_relative_cluster_size() -> None:
    prior = density_prior(UNEVEN)
    expected = np.asarray([1.0] * 10 + [0.6] * 6 + [0.3] * 3 + [0.1])
    np.testing.assert_allclose(prior, expected)
    assert prior.min() > 0.0
    assert prior.max() == 1.0


def test_prior_ranking_and_tie_breaks() -> None:
    """Before any like: a size-ordered round robin over clusters, most typical item first."""
    recs, _ = P.recommend(P.init_state(UNEVEN, 0), 20, 0.0)
    ids = [r.item_id for r in recs]
    rows = [UNEVEN.index_of(i) for i in ids]
    labels = UNEVEN.cluster_labels[rows].tolist()
    assert labels == [0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0]
    assert rows[:3] == [3, 12, 17]  # the medoids of the three largest clusters lead
    x = UNEVEN.embeddings.astype(np.float64)
    in_c0 = [r for r, lab in zip(rows, labels, strict=True) if lab == 0]
    sims = [float(x[r] @ x[3]) for r in in_c0]
    assert sims == sorted(sims, reverse=True)
    assert all("popularity proxy, no likes yet" in r.reasoning for r in recs)
    first_round = [r.score for r in recs[:4]]
    assert first_round == sorted(first_round, reverse=True)  # larger clusters first


def test_ml1_prior_only_selections_cover_distinct_clusters_largest_first() -> None:
    """Review ML-1: without likes the baseline must not walk the densest cluster item by item."""
    state = P.init_state(UNEVEN, 0)
    picked: list[int] = []
    for _ in range(4):  # one card at a time, each disliked (dislikes are ignored by design)
        sel, state = P.select_next(state, InteractionMode.SWIPE, 1)
        item = sel.items[0].item_id
        picked.append(UNEVEN.index_of(item))
        state = P.update(state, SwipeEvent(item_id=item, verdict=SwipeVerdict.DISLIKE))
    labels = UNEVEN.cluster_labels[picked].tolist()
    assert len(set(labels)) == 4
    sizes = [int((UNEVEN.cluster_labels == c).sum()) for c in labels]
    assert sizes == sorted(sizes, reverse=True)


@pytest.mark.parametrize("catalog", [UNEVEN, CATALOG], ids=["uneven", "synthetic"])
def test_ml1_prior_only_recommendations_cover_every_cluster(catalog: CatalogView) -> None:
    """The first ``clusters`` recommendations are one per cluster, largest cluster first.

    ``UNEVEN``'s largest cluster (10 items) is bigger than the cluster count (4), so a ranking
    that walks the densest cluster first (the pre-fix ``lexsort((rows, -anchor, -prior))``)
    returns cluster 0 four times and fails here.
    """
    clusters = int(np.unique(catalog.cluster_labels).size)
    largest = int(np.bincount(catalog.cluster_labels).max())
    if catalog is UNEVEN:
        assert clusters < largest  # the discriminating case
    recs, _ = P.recommend(P.init_state(catalog, 0), clusters, 0.0)
    labels = [int(catalog.cluster_labels[catalog.index_of(r.item_id)]) for r in recs]
    assert len(labels) == clusters
    assert len(set(labels)) == clusters
    sizes = [int((catalog.cluster_labels == c).sum()) for c in labels]
    assert sizes == sorted(sizes, reverse=True)


def test_cluster_without_medoid_uses_its_centroid() -> None:
    cat = CatalogView.from_arrays(
        item_ids=["a", "b", "c"],
        embeddings=np.eye(3, dtype=np.float32),
        reduced=np.eye(3, dtype=np.float32)[:, :1],
        umap_xy=np.zeros((3, 2), dtype=np.float32),
        cluster_labels=np.asarray([0, 0, 0]),
        medoid_indices=np.asarray([], dtype=np.int64),
        categories=["x"] * 3,
        embedding_model="m",
        embedding_model_version="v",
        projection_version="p",
    )
    recs, _ = P.recommend(P.init_state(cat, 0), 3, 0.0)
    assert [r.item_id for r in recs] == ["a", "b", "c"]  # equal cos to centroid -> catalog order


def test_score_after_likes_blends_centroid_and_prior() -> None:
    state = run(
        [
            SwipeEvent(IDS[1], SwipeVerdict.LIKE),
            SwipeEvent(IDS[2], SwipeVerdict.LIKE),
            SwipeEvent(IDS[3], SwipeVerdict.DISLIKE),
        ]
    )
    recs, _ = P.recommend(state, 37, 0.0)
    x = CATALOG.embeddings.astype(np.float64)
    c = x[[1, 2]].mean(axis=0)
    c /= np.linalg.norm(c)
    prior = density_prior(CATALOG)
    for r in recs:
        row = CATALOG.index_of(r.item_id)
        assert r.score == pytest.approx(0.8 * float(x[row] @ c) + 0.2 * prior[row])
        assert "centroid of your 2 likes" in r.reasoning
        assert set(r.because_item_ids) <= {IDS[1], IDS[2]}
    assert [r.score for r in recs] == sorted((r.score for r in recs), reverse=True)


def test_dislikes_and_strict_pairs_are_ignored() -> None:
    base = run([SwipeEvent(IDS[1], SwipeVerdict.LIKE)])
    noisy = run(
        [
            SwipeEvent(IDS[1], SwipeVerdict.LIKE),
            SwipeEvent(IDS[5], SwipeVerdict.DISLIKE),
            PairEvent(IDS[6], IDS[7], PairOutcome.LEFT),
        ]
    )
    shown = {IDS[5], IDS[6], IDS[7]}
    expected = [r for r in P.recommend(base, 30, 0.0)[0] if r.item_id not in shown]
    assert P.recommend(noisy, len(expected), 0.0)[0] == expected
    both = run([SwipeEvent(IDS[1], SwipeVerdict.LIKE), PairEvent(IDS[6], IDS[7], PairOutcome.BOTH)])
    assert "centroid of your 3 likes" in P.recommend(both, 1, 0.0)[0][0].reasoning


@settings(max_examples=60, deadline=None)
@given(likes=st.lists(st.sampled_from(IDS), max_size=6, unique=True), n=st.integers(0, 40))
def test_diversity_zero_is_the_pure_ranking(likes: list[str], n: int) -> None:
    state = run([SwipeEvent(i, SwipeVerdict.LIKE) for i in likes])
    recs, _ = P.recommend(state, n, 0.0)
    scores = [r.score for r in recs]
    assert scores == sorted(scores, reverse=True)
    assert len(recs) == min(n, CATALOG.size - len(likes))
    diverse, _ = P.recommend(state, n, 0.8)
    assert {r.item_id for r in diverse} <= set(IDS) - set(likes)
    if n and recs:
        assert diverse[0].item_id == recs[0].item_id  # MMR's first pick is the top item
    assert all("MMR lambda=0.20" in r.reasoning for r in diverse)


def test_one_slot_in_ten_is_explore() -> None:
    state = P.init_state(CATALOG, 9)
    slots = []
    for _ in range(20):
        sel, state = P.select_next(state, InteractionMode.SWIPE, 1)
        (it,) = sel.items
        slots.append(it.slot)
        state = P.update(state, SwipeEvent(it.item_id, SwipeVerdict.SKIP))
    explore = [i for i, s in enumerate(slots) if s is SelectionSlot.EXPLORE]
    assert explore == [9, 19]
    batch, _ = P.select_next(P.init_state(CATALOG, 0), InteractionMode.GRID, 20)
    assert [i for i, it in enumerate(batch.items) if it.slot is SelectionSlot.EXPLORE] == [9, 19]
    assert batch.items[9].reasoning.startswith("explore: uniform pick")


def test_selection_follows_the_ranking() -> None:
    state = run([SwipeEvent(IDS[1], SwipeVerdict.LIKE)])
    sel, _ = P.select_next(state, InteractionMode.FEED, 5)
    recs, _ = P.recommend(state, 5, 0.0)
    assert sel.item_ids == tuple(r.item_id for r in recs)


def test_pairs_come_from_different_clusters() -> None:
    state = run([SwipeEvent(IDS[1], SwipeVerdict.LIKE)])
    sel, _ = P.select_next(state, InteractionMode.PAIR, 4)
    for left, right in sel.pairs():
        if SelectionSlot.EXPLORE in (left.slot, right.slot):
            continue
        la = CATALOG.cluster_labels[CATALOG.index_of(left.item_id)]
        lb = CATALOG.cluster_labels[CATALOG.index_of(right.item_id)]
        assert la != lb
        assert "different cluster" in right.reasoning
    # One cluster left: the pair falls back to the next-best item of the same cluster.
    one = CatalogView.from_arrays(
        item_ids=["a", "b", "c"],
        embeddings=np.eye(3, dtype=np.float32),
        reduced=np.eye(3, dtype=np.float32)[:, :1],
        umap_xy=np.zeros((3, 2), dtype=np.float32),
        cluster_labels=np.asarray([0, 0, 0]),
        medoid_indices=np.asarray([0]),
        categories=["x"] * 3,
        embedding_model="m",
        embedding_model_version="v",
        projection_version="p",
    )
    sel1, _ = P.select_next(P.init_state(one, 0), InteractionMode.PAIR, 3)
    assert sel1.item_ids == ("a", "b")


def test_profile_has_no_facets_and_edits_are_noops() -> None:
    state = run([SwipeEvent(IDS[1], SwipeVerdict.LIKE)])
    muted = P.update(state, MuteFacetEvent("f0"))
    assert P.profile(muted).facets == ()
    assert P.recommend(muted, 5, 0.0)[0] == P.recommend(state, 5, 0.0)[0]
    explored = P.update(state, SetExplorationEvent(1.0))
    assert P.profile(explored).exploration == 1.0
    undone = P.update(muted, UndoEvent(1))
    assert P.profile(undone).liked_item_ids == ()
    assert any("not real-world popularity" in n for n in P.profile(state).notes)
    diag = P.diagnostics(state)
    assert diag["ranking"] == "centroid of likes + prior"
    assert P.diagnostics(P.init_state(CATALOG, 0))["ranking"] == "prior only"


def test_params_roundtrip_and_validation() -> None:
    strategy = PopularityStrategy(beta=0.5, explore_every=4)
    state = strategy.update(strategy.init_state(CATALOG, 1), SwipeEvent(IDS[1], SwipeVerdict.LIKE))
    restored = registry.load_state(json.loads(json.dumps(state.to_dict())), CATALOG)
    assert isinstance(restored, PopularityState)
    assert restored.params == PopularityParams(beta=0.5, explore_every=4)
    assert P.recommend(restored, 4, 0.0)[0] == strategy.recommend(state, 4, 0.0)[0]
    assert PopularityParams(beta=1).beta == 1.0
    for bad in ({"beta": 1.5}, {"beta": "x"}, {"explore_every": 0}, {"shortlist": True}):
        with pytest.raises(ValueError):  # noqa: PT011
            PopularityStrategy(**bad)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.pop("params"),
        lambda p: p["params"].update(beta=None),
        lambda p: p["ledger"]["liked"].append("missing"),
    ],
)
def test_malformed_payload(mutate: Any) -> None:
    data = json.loads(json.dumps(run([SwipeEvent(IDS[1], SwipeVerdict.LIKE)]).to_dict()))
    mutate(data["payload"])
    with pytest.raises(SerializationError):
        PopularityState.from_dict(data, CATALOG)
