"""Strategy A (``rocchio_mmr``): math properties, selection rules, edits and persistence."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from tastegraph_ml import registry
from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.errors import SerializationError
from tastegraph_ml.ledger import DEFAULT_EXPLORATION
from tastegraph_ml.strategies._common import catalog_stats
from tastegraph_ml.strategies.rocchio_mmr import (
    FACET_ID,
    RocchioMMRStrategy,
    RocchioParams,
    RocchioState,
    derive_evidence,
)
from tastegraph_ml.testing import synthetic_catalog
from tastegraph_ml.types import (
    BoostFacetEvent,
    FeedEvent,
    FeedVerdict,
    GridEvent,
    InteractionEvent,
    InteractionMode,
    MuteFacetEvent,
    PairEvent,
    PairOutcome,
    RemoveItemEvent,
    SelectionSlot,
    SetExplorationEvent,
    SwipeEvent,
    SwipeVerdict,
    UndoEvent,
    UnmuteFacetEvent,
)

CATALOG = synthetic_catalog(n=40, dim=16, reduced_dim=4)
IDS = CATALOG.item_ids
item = st.sampled_from(IDS)
A = RocchioMMRStrategy()


def clustered_catalog(
    n_clusters: int = 6, per: int = 20, dim: int = 24, seed: int = 0
) -> CatalogView:
    """Well-separated clusters with the true medoid (closest to the centre) listed per cluster."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_clusters, dim))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    rows = []
    labels = []
    for c in range(n_clusters):
        pts = centres[c] + 0.15 * rng.standard_normal((per, dim))
        rows.append(pts)
        labels += [c] * per
    emb = np.vstack(rows)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    lab = np.asarray(labels)
    medoids = [
        int(np.flatnonzero(lab == c)[np.argmax(emb[lab == c] @ centres[c])])
        for c in range(n_clusters)
    ]
    emb32 = emb.astype(np.float32)
    emb32 /= np.linalg.norm(emb32, axis=1, keepdims=True)
    return CatalogView.from_arrays(
        item_ids=[f"c{i:04d}" for i in range(emb.shape[0])],
        embeddings=emb32,
        reduced=np.ascontiguousarray(emb32[:, :4]),
        umap_xy=rng.standard_normal((emb.shape[0], 2)).astype(np.float32),
        cluster_labels=lab,
        medoid_indices=np.asarray(medoids),
        categories=["chair"] * emb.shape[0],
        embedding_model="synthetic/clustered",
        embedding_model_version="v1",
        projection_version="p1",
    )


CLUSTERED = clustered_catalog()


@st.composite
def evidence_events(draw: st.DrawFn) -> InteractionEvent:
    choice = draw(st.integers(0, 5))
    if choice == 0:
        return SwipeEvent(draw(item), draw(st.sampled_from(SwipeVerdict)))
    if choice == 1:
        left, right = draw(st.lists(item, min_size=2, max_size=2, unique=True))
        return PairEvent(left, right, draw(st.sampled_from(PairOutcome)))
    if choice == 2:
        shown = draw(st.lists(item, min_size=1, max_size=9, unique=True))
        return GridEvent(tuple(shown), tuple(draw(st.lists(st.sampled_from(shown), unique=True))))
    if choice == 3:
        return FeedEvent(draw(item), draw(st.sampled_from(FeedVerdict)))
    if choice == 4:
        return RemoveItemEvent(draw(item))
    return SetExplorationEvent(draw(st.floats(0.0, 1.0)))


def run(
    events: Sequence[InteractionEvent], strategy: RocchioMMRStrategy = A, seed: int = 0
) -> RocchioState:
    state = strategy.init_state(CATALOG, seed)
    for ev in events:
        state = strategy.update(state, ev)
    return state


def cos(state: RocchioState, item_id: str) -> float:
    q = state.evidence.taste
    x = CATALOG.embeddings[CATALOG.index_of(item_id)].astype(np.float64)
    return float(q @ x / np.linalg.norm(q))


# ------------------------------------------------------------------------------- taste vector


def test_taste_vector_formula() -> None:
    """q = (alpha*kappa*q0 + beta*sum(w+ x) - gamma*sum(|w-| x) + c*sum(x_w - x_l))
    / (kappa + sum|w| + c*P)."""
    p = RocchioParams()
    events: list[InteractionEvent] = [
        SwipeEvent(IDS[1], SwipeVerdict.LIKE),
        FeedEvent(IDS[2], FeedVerdict.SAVE),
        SwipeEvent(IDS[3], SwipeVerdict.DISLIKE),
        PairEvent(IDS[4], IDS[5], PairOutcome.RIGHT),
        PairEvent(IDS[6], IDS[7], PairOutcome.BOTH),
        GridEvent((IDS[8], IDS[9]), (IDS[8],)),
    ]
    ev = run(events).evidence
    x = CATALOG.embeddings.astype(np.float64)
    # The strict pair (5 beat 4) is relative: c*(x5 - x4), outside beta/gamma (review ML-2).
    weights = {1: 1.0, 2: 1.5, 3: -1.0, 6: 0.5, 7: 0.5, 8: 1.0, 9: -0.25}
    c = p.pair_weight_total
    raw = p.alpha * p.prior_mass * catalog_stats(CATALOG).centroid + c * (x[5] - x[4])
    for r, w in weights.items():
        raw = raw + (p.beta * w if w > 0 else p.gamma * w) * x[r]
    expected = raw / (p.prior_mass + sum(abs(w) for w in weights.values()) + c)
    np.testing.assert_allclose(ev.taste, expected, rtol=1e-12, atol=1e-12)
    assert dict(zip(ev.rows.tolist(), ev.weights.tolist(), strict=True)) == weights
    assert ev.positive_mass == pytest.approx(4.5)
    assert ev.negative_mass == pytest.approx(1.25)
    assert ev.pair_mass == pytest.approx(1.0)
    assert ev.support == 6
    assert ev.comparisons == 1


def test_fresh_taste_is_the_prior() -> None:
    ev = A.init_state(CATALOG, 0).evidence
    np.testing.assert_allclose(ev.taste, catalog_stats(CATALOG).centroid)
    assert ev.mass == 0.0
    assert ev.rows.size == 0


@settings(max_examples=200, deadline=None)
@given(prefix=st.lists(evidence_events(), max_size=12), target=item)
def test_like_moves_taste_toward_item(prefix: list[InteractionEvent], target: str) -> None:
    """A new like strictly increases cos(q, x) (shared-normalizer Rocchio; module docstring).

    Excluded: a removed item (its evidence is ignored), an item already liked (no change), and
    a saved one (a like, 1.0, replaces a save, 1.5: a downgrade). Review ML-3: the previous
    version only asserted ``>=``, so it also passed for an implementation that ignored likes.
    """
    state = run(prefix)
    led = state.ledger
    assume(target not in led.removed and target not in led.liked and target not in led.saved)
    assume(float(np.linalg.norm(state.evidence.taste)) > 1e-9)
    assume(1.0 - cos(state, target) ** 2 > 1e-6)  # q not already (anti-)parallel to x
    after = A.update(state, SwipeEvent(target, SwipeVerdict.LIKE))
    assert cos(after, target) > cos(state, target) + 1e-9


@settings(max_examples=200, deadline=None)
@given(prefix=st.lists(evidence_events(), max_size=12), target=item)
def test_dislike_moves_taste_away(prefix: list[InteractionEvent], target: str) -> None:
    """A new dislike strictly decreases cos(q, x) (same exclusions as the like test)."""
    state = run(prefix)
    led = state.ledger
    assume(target not in led.removed and target not in led.disliked)
    assume(float(np.linalg.norm(state.evidence.taste)) > 1e-9)
    assume(1.0 - cos(state, target) ** 2 > 1e-6)
    after = A.update(state, SwipeEvent(target, SwipeVerdict.DISLIKE))
    assume(float(np.linalg.norm(after.evidence.taste)) > 1e-9)
    assert cos(after, target) < cos(state, target) - 1e-9


@st.composite
def distinct_item_events(draw: st.DrawFn) -> list[InteractionEvent]:
    """Evidence events in which every item appears in at most one event."""
    pool = list(draw(st.permutations(IDS)))
    out: list[InteractionEvent] = []
    for _ in range(draw(st.integers(0, 10))):
        kind = draw(st.integers(0, 3))
        need = {0: 1, 1: 2, 2: draw(st.integers(1, 4)), 3: 1}[kind]
        if len(pool) < need:
            break
        ids, pool = pool[:need], pool[need:]
        if kind == 0:
            out.append(
                SwipeEvent(ids[0], draw(st.sampled_from([SwipeVerdict.LIKE, SwipeVerdict.DISLIKE])))
            )
        elif kind == 1:
            out.append(PairEvent(ids[0], ids[1], draw(st.sampled_from(PairOutcome))))
        elif kind == 2:
            picked = draw(st.lists(st.sampled_from(ids), unique=True))
            out.append(GridEvent(tuple(ids), tuple(picked)))
        else:
            out.append(FeedEvent(ids[0], draw(st.sampled_from(FeedVerdict))))
    return out


@settings(max_examples=150, deadline=None)
@given(events=distinct_item_events(), data=st.data())
def test_order_invariance(events: list[InteractionEvent], data: st.DataObject) -> None:
    """Rocchio sums over a set: any order of item-disjoint evidence gives bit-equal q."""
    shuffled = data.draw(st.permutations(events))
    a, b = run(events), run(list(shuffled))
    assert np.array_equal(a.evidence.taste, b.evidence.taste)
    assert A.recommend(a, 10, 0.3)[0] == A.recommend(b, 10, 0.3)[0]


def test_latest_absolute_verdict_wins() -> None:
    a = run([SwipeEvent(IDS[1], SwipeVerdict.LIKE), SwipeEvent(IDS[1], SwipeVerdict.DISLIKE)])
    assert a.evidence.weights.tolist() == [-1.0]
    skip = run([SwipeEvent(IDS[1], SwipeVerdict.LIKE), SwipeEvent(IDS[1], SwipeVerdict.SKIP)])
    assert skip.evidence.rows.size == 0
    # An implicit (unpicked) negative never overrides an explicit verdict ...
    b = run([SwipeEvent(IDS[1], SwipeVerdict.LIKE), GridEvent((IDS[1], IDS[2]), (IDS[2],))])
    assert dict(zip(b.evidence.rows.tolist(), b.evidence.weights.tolist(), strict=True)) == {
        1: 1.0,
        2: 1.0,
    }
    # ... and any later explicit verdict overrides it.
    c = run([GridEvent((IDS[1], IDS[2]), (IDS[2],)), SwipeEvent(IDS[1], SwipeVerdict.LIKE)])
    assert c.evidence.weights.tolist() == [1.0, 1.0]


def test_pair_contributions_add_to_absolute_verdicts() -> None:
    """A strict pair keeps the items' absolute verdicts and adds c*(x_w - x_l) on top."""
    s = run([SwipeEvent(IDS[1], SwipeVerdict.LIKE), PairEvent(IDS[1], IDS[2], PairOutcome.LEFT)])
    assert s.evidence.weights.tolist() == [1.0]  # the like; the pair adds no per-item weight
    assert s.evidence.comparisons == 1
    assert s.evidence.pair_mass == pytest.approx(1.0)
    cancel = run(
        [
            PairEvent(IDS[1], IDS[2], PairOutcome.LEFT),
            PairEvent(IDS[1], IDS[2], PairOutcome.RIGHT),
        ]
    )
    assert cancel.evidence.rows.size == 0
    assert cancel.evidence.comparisons == 2
    prior = A.init_state(CATALOG, 0).evidence.taste
    # Opposite outcomes cancel in direction (only the normalizer grows).
    np.testing.assert_allclose(
        cancel.evidence.taste / np.linalg.norm(cancel.evidence.taste),
        prior / np.linalg.norm(prior),
        atol=1e-12,
    )


def test_ml2_pair_only_session_has_no_likes() -> None:
    """Review ML-2: preferring A over B is not liking A (ADR-0004 ledger semantics)."""
    events: list[InteractionEvent] = [
        PairEvent(IDS[2 * i], IDS[2 * i + 1], PairOutcome.LEFT) for i in range(7)
    ]
    state = run(events)
    assert state.ledger.liked == ()
    assert state.evidence.positive_rows.size == 0
    assert A.diagnostics(state)["phase"] == "coverage"
    state = A.update(state, SetExplorationEvent(0.0))
    recs, _ = A.recommend(state, 10, 0.0)
    assert all(r.because_item_ids == () for r in recs)
    assert not any("because you liked" in r.reasoning for r in recs)
    assert all(not f.representative_item_ids for f in A.profile(state).facets)


@settings(max_examples=150, deadline=None)
@given(
    prefix=st.lists(evidence_events(), max_size=8),
    pair=st.lists(item, min_size=2, max_size=2, unique=True),
)
def test_ml2_left_pair_moves_taste_toward_winner_relative_to_loser(
    prefix: list[InteractionEvent], pair: list[str]
) -> None:
    """After 'left wins', cos(q, x_left) - cos(q, x_right) does not decrease."""
    left, right = pair
    before = run(prefix)
    after = A.update(before, PairEvent(left, right, PairOutcome.LEFT))
    assume(left not in before.ledger.removed and right not in before.ledger.removed)
    gap_before = cos(before, left) - cos(before, right)
    gap_after = cos(after, left) - cos(after, right)
    assert gap_after >= gap_before - 1e-9


@settings(max_examples=150, deadline=None)
@given(
    prefix=st.lists(evidence_events(), max_size=8),
    suffix=st.lists(evidence_events(), max_size=8),
    target=item,
)
def test_remove_equals_never_liked(
    prefix: list[InteractionEvent], suffix: list[InteractionEvent], target: str
) -> None:
    """[..., like x, ..., remove x] has the same taste / recs / selection as never liking x."""
    with_like = run(
        [*prefix, SwipeEvent(target, SwipeVerdict.LIKE), *suffix, RemoveItemEvent(target)]
    )
    without = run([*prefix, *suffix, RemoveItemEvent(target)])
    assert np.array_equal(with_like.evidence.taste, without.evidence.taste)
    assert A.recommend(with_like, 12, 0.5)[0] == A.recommend(without, 12, 0.5)[0]
    for mode in InteractionMode:
        assert A.select_next(with_like, mode, 3)[0] == A.select_next(without, mode, 3)[0]
    assert target not in [r.item_id for r in A.recommend(with_like, 40, 0.0)[0]]


@settings(max_examples=150, deadline=None)
@given(
    prefix=st.lists(evidence_events(), max_size=8),
    middle=st.one_of(
        evidence_events(),
        st.builds(MuteFacetEvent, st.just(FACET_ID)),
        st.builds(BoostFacetEvent, st.just(FACET_ID), st.floats(0.25, 4.0)),
    ),
    suffix=st.lists(evidence_events(), max_size=8),
)
def test_undo_equals_never_sent(
    prefix: list[InteractionEvent], middle: InteractionEvent, suffix: list[InteractionEvent]
) -> None:
    undone = run([*prefix, middle, *suffix, UndoEvent(len(prefix) + 1)])
    never = run([*prefix, *suffix])
    assert np.array_equal(undone.evidence.taste, never.evidence.taste)
    assert A.profile(undone) == A.profile(never)
    assert A.recommend(undone, 10, 0.3)[0] == A.recommend(never, 10, 0.3)[0]
    for mode in InteractionMode:
        assert A.select_next(undone, mode, 3)[0] == A.select_next(never, mode, 3)[0]


# ------------------------------------------------------------------------------- recommend


@settings(max_examples=100, deadline=None)
@given(prefix=st.lists(evidence_events(), max_size=12), n=st.integers(0, 40))
def test_diversity_zero_is_pure_relevance(prefix: list[InteractionEvent], n: int) -> None:
    """With exploration 0 (no wildcards) and diversity 0, recs = top-n by cos(x, q)."""
    state = A.update(run(prefix), SetExplorationEvent(0.0))
    recs, _ = A.recommend(state, n, 0.0)
    ev = state.evidence
    rel = CATALOG.embeddings @ ev.unit_taste
    blocked = set(state.ledger.seen) | set(state.ledger.removed) | set(state.ledger.disliked)
    blocked |= {IDS[int(r)] for r in ev.rows[ev.weights < 0]}
    cand = np.asarray([i for i, x in enumerate(IDS) if x not in blocked], dtype=np.int64)
    expected = cand[np.argsort(-rel[cand], kind="stable")][:n]
    assert [r.item_id for r in recs] == [IDS[int(i)] for i in expected]
    assert all(r.slot is SelectionSlot.EXPLOIT for r in recs)
    scores = [r.score for r in recs]
    assert scores == sorted(scores, reverse=True)


def _mean_pairwise_cos(catalog: CatalogView, ids: list[str]) -> float:
    x = catalog.embeddings[catalog.indices_of(ids)].astype(np.float64)
    sims = x @ x.T
    n = len(ids)
    return float((sims.sum() - n) / (n * (n - 1)))


def test_diversity_spreads_recommendations() -> None:
    strategy = RocchioMMRStrategy()
    state = strategy.init_state(CLUSTERED, 0)
    for i in (0, 1, 2, 20, 21):
        state = strategy.update(state, SwipeEvent(CLUSTERED.item_ids[i], SwipeVerdict.LIKE))
    state = strategy.update(state, SetExplorationEvent(0.0))
    tight = [r.item_id for r in strategy.recommend(state, 10, 0.0)[0]]
    wide = [r.item_id for r in strategy.recommend(state, 10, 0.9)[0]]
    assert _mean_pairwise_cos(CLUSTERED, wide) < _mean_pairwise_cos(CLUSTERED, tight)
    clusters_wide = {int(CLUSTERED.cluster_labels[CLUSTERED.index_of(i)]) for i in wide}
    assert len(clusters_wide) > 2


def test_recommendations_explain_with_nearest_likes() -> None:
    state = run([SwipeEvent(IDS[i], SwipeVerdict.LIKE) for i in (1, 2, 3, 4)])
    recs, _ = A.recommend(state, 8, 0.2)
    exploit = [r for r in recs if r.slot is SelectionSlot.EXPLOIT]
    assert exploit
    for r in exploit:
        assert 1 <= len(r.because_item_ids) <= 3
        assert set(r.because_item_ids) <= {IDS[i] for i in (1, 2, 3, 4)}
        assert r.reasoning.startswith("because you liked")
        assert r.facet_id == FACET_ID
        x = CATALOG.embeddings[CATALOG.index_of(r.item_id)]
        sims = [float(CATALOG.embeddings[CATALOG.index_of(b)] @ x) for b in r.because_item_ids]
        assert sims == sorted(sims, reverse=True)
    explore = [r for r in recs if r.slot is SelectionSlot.EXPLORE]
    assert len(explore) == round(8 * 0.3 * 0.5)
    for r in explore:
        assert r.reasoning.startswith("wildcard:")
        assert r.because_item_ids == ()


def test_no_likes_reasoning_and_exclusions() -> None:
    state = run([SwipeEvent(IDS[1], SwipeVerdict.DISLIKE), SetExplorationEvent(0.0)])
    recs, _ = A.recommend(state, 5, 0.0)
    assert all(r.reasoning.startswith("no likes yet") for r in recs)
    assert IDS[1] not in [r.item_id for r in recs]


def test_exclude_seen_false_keeps_likes_but_not_dislikes() -> None:
    strategy = RocchioMMRStrategy(exclude_seen=False)
    state = strategy.init_state(CATALOG, 0)
    for ev in (
        SwipeEvent(IDS[1], SwipeVerdict.LIKE),
        SwipeEvent(IDS[2], SwipeVerdict.DISLIKE),
        GridEvent((IDS[3], IDS[4]), ()),
        RemoveItemEvent(IDS[5]),
        SetExplorationEvent(0.0),
    ):
        state = strategy.update(state, ev)
    ids = [r.item_id for r in strategy.recommend(state, 40, 0.0)[0]]
    assert IDS[1] in ids
    assert not {IDS[2], IDS[3], IDS[4], IDS[5]} & set(ids)


def test_wildcards_without_unliked_clusters_fall_back_to_far_items() -> None:
    # Likes in all four synthetic clusters: wildcards must come from the "far from likes" rule.
    state = run(
        [SwipeEvent(IDS[i], SwipeVerdict.LIKE) for i in (0, 1, 2, 3)] + [SetExplorationEvent(1.0)]
    )
    recs, _ = A.recommend(state, 10, 0.0)
    explore = [r for r in recs if r.slot is SelectionSlot.EXPLORE]
    assert len(explore) == 3
    assert all(r.reasoning.startswith("wildcard: far from your likes") for r in explore)


def test_wildcards_without_likes_use_next_best() -> None:
    state = run([MuteFacetEvent(FACET_ID)])
    recs, _ = A.recommend(state, 6, 0.0)
    assert all(r.slot is SelectionSlot.EXPLORE for r in recs)
    assert [r.reasoning.split(" in cluster")[0] for r in recs[:4]] == ["wildcard: best match"] * 4
    assert all(r.reasoning.startswith("wildcard: next-best") for r in recs[4:])


# ------------------------------------------------------------------------------- selection


def test_coverage_visits_medoids_of_distinct_clusters() -> None:
    strategy = RocchioMMRStrategy()
    state = strategy.init_state(CLUSTERED, 11)
    sel, _ = strategy.select_next(state, InteractionMode.SWIPE, 6)
    rows = [CLUSTERED.index_of(i) for i in sel.item_ids]
    assert set(rows) == set(CLUSTERED.medoid_indices.tolist())
    assert all(it.slot is SelectionSlot.COVERAGE for it in sel.items)
    assert "random starting cluster" in sel.items[0].reasoning
    assert all("medoid of unvisited cluster" in it.reasoning for it in sel.items)
    # After every cluster is visited, coverage continues by farthest-point traversal.
    for i in sel.item_ids:
        state = strategy.update(state, SwipeEvent(i, SwipeVerdict.SKIP))
    more, _ = strategy.select_next(state, InteractionMode.SWIPE, 2)
    assert all("farthest unseen item" in it.reasoning for it in more.items)


def test_coverage_continues_one_card_at_a_time() -> None:
    strategy = RocchioMMRStrategy()
    state = strategy.init_state(CLUSTERED, 5)
    seen: list[int] = []
    for _ in range(6):
        sel, state = strategy.select_next(state, InteractionMode.SWIPE, 1)
        (it,) = sel.items
        seen.append(int(CLUSTERED.cluster_labels[CLUSTERED.index_of(it.item_id)]))
        state = strategy.update(state, SwipeEvent(it.item_id, SwipeVerdict.DISLIKE))
    assert sorted(seen) == list(range(6))


def _liked_state(
    strategy: RocchioMMRStrategy, catalog: CatalogView, likes: int = 7
) -> RocchioState:
    state = strategy.init_state(catalog, 2)
    for i in range(likes):
        state = strategy.update(state, SwipeEvent(catalog.item_ids[i], SwipeVerdict.LIKE))
    return state


def test_exploit_phase_mixes_exploit_and_explore() -> None:
    strategy = RocchioMMRStrategy()
    state = _liked_state(strategy, CLUSTERED)
    sel, _ = strategy.select_next(state, InteractionMode.SWIPE, 40)
    slots = {it.slot for it in sel.items}
    assert slots == {SelectionSlot.EXPLOIT, SelectionSlot.EXPLORE}
    for it in sel.items:
        prefix = "exploit:" if it.slot is SelectionSlot.EXPLOIT else "explore:"
        assert it.reasoning.startswith(prefix)
    assert any("MMR lambda=0.80 against this batch" in it.reasoning for it in sel.items)
    # exploration 0 -> explore share explore_min = 0.1; exploration 1 -> 0.5
    lo = strategy.update(state, SetExplorationEvent(0.0))
    hi = strategy.update(state, SetExplorationEvent(1.0))
    assert strategy.diagnostics(lo)["selection_explore_share"] == pytest.approx(0.1)
    assert strategy.diagnostics(hi)["selection_explore_share"] == pytest.approx(0.5)
    n_lo = sum(
        it.slot is SelectionSlot.EXPLORE
        for it in strategy.select_next(lo, InteractionMode.FEED, 60)[0].items
    )
    n_hi = sum(
        it.slot is SelectionSlot.EXPLORE
        for it in strategy.select_next(hi, InteractionMode.FEED, 60)[0].items
    )
    assert n_lo < n_hi


def test_feed_mode_has_no_coverage_phase() -> None:
    sel, _ = A.select_next(A.init_state(CATALOG, 0), InteractionMode.FEED, 5)
    assert SelectionSlot.COVERAGE not in {it.slot for it in sel.items}


def test_pair_mode() -> None:
    strategy = RocchioMMRStrategy()
    fresh = strategy.init_state(CLUSTERED, 0)
    cov, _ = strategy.select_next(fresh, InteractionMode.PAIR, 2)
    assert len(cov.items) == 4
    assert all(it.slot is SelectionSlot.COVERAGE for it in cov.items)
    state = strategy.update(_liked_state(strategy, CLUSTERED), SetExplorationEvent(0.0))
    sel, _ = strategy.select_next(state, InteractionMode.PAIR, 30)
    assert len(sel.pairs()) == 30
    kinds = set()
    for left, right in sel.pairs():
        slots = {left.slot, right.slot}
        assert SelectionSlot.EXPLOIT in slots
        kinds |= slots
        top = left if left.slot is SelectionSlot.EXPLOIT else right
        other = right if top is left else left
        assert top.reasoning.startswith("exploit: top candidate")
        if other.slot is SelectionSlot.UNCERTAINTY:
            assert other.reasoning.startswith("uncertainty: near-competitor")
    assert SelectionSlot.UNCERTAINTY in kinds
    # left/right order is randomized
    assert {left.slot for left, _ in sel.pairs()} >= {
        SelectionSlot.EXPLOIT,
        SelectionSlot.UNCERTAINTY,
    }


def test_pair_competitor_is_close_in_score_but_different() -> None:
    strategy = RocchioMMRStrategy(explore_min=0.0, explore_max=0.0)
    state = _liked_state(strategy, CLUSTERED)
    sel, _ = strategy.select_next(state, InteractionMode.PAIR, 1)
    ((left, right),) = sel.pairs()
    top, comp = (left, right) if left.slot is SelectionSlot.EXPLOIT else (right, left)
    x = CLUSTERED.embeddings
    sim = float(x[CLUSTERED.index_of(top.item_id)] @ x[CLUSTERED.index_of(comp.item_id)])
    rel = x @ state.evidence.unit_taste
    unseen = [
        i for i in range(CLUSTERED.size) if CLUSTERED.item_ids[i] not in state.ledger.excluded
    ]
    assert top.score == pytest.approx(float(max(rel[unseen])))
    nearest_twin = max(
        float(x[CLUSTERED.index_of(top.item_id)] @ x[i])
        for i in unseen
        if CLUSTERED.item_ids[i] != top.item_id
    )
    assert sim < nearest_twin


def test_muted_pairs_are_all_explore() -> None:
    state = A.update(_liked_state(A, CATALOG), MuteFacetEvent(FACET_ID))
    sel, _ = A.select_next(state, InteractionMode.PAIR, 2)
    assert {it.slot for it in sel.items} == {SelectionSlot.EXPLORE}


def test_grid_slots() -> None:
    strategy = RocchioMMRStrategy()
    fresh = strategy.init_state(CLUSTERED, 0)
    cov, _ = strategy.select_next(fresh, InteractionMode.GRID, 9)
    assert {it.slot for it in cov.items} == {SelectionSlot.COVERAGE}
    state = _liked_state(strategy, CLUSTERED)
    sel, _ = strategy.select_next(state, InteractionMode.GRID, 9)
    explore = [it for it in sel.items if it.slot is SelectionSlot.EXPLORE]
    assert len(sel.items) == 9
    want = round(9 * (0.1 + 0.4 * DEFAULT_EXPLORATION))  # explore_min + (max - min) * e
    assert len(explore) == want
    assert len(sel.items) - len(explore) == 9 - want
    zero = strategy.update(state, SetExplorationEvent(0.0))
    sel0, _ = strategy.select_next(zero, InteractionMode.GRID, 9)
    assert sum(it.slot is SelectionSlot.EXPLORE for it in sel0.items) == 1  # at least one wildcard
    none = RocchioMMRStrategy(explore_min=0.0, explore_max=0.0)
    s_none = none.update(_liked_state(none, CLUSTERED), SetExplorationEvent(0.0))
    assert all(
        it.slot is SelectionSlot.EXPLOIT
        for it in none.select_next(s_none, InteractionMode.GRID, 9)[0].items
    )
    one, _ = strategy.select_next(state, InteractionMode.GRID, 1)
    assert len(one.items) == 1


# ------------------------------------------------------------------------------- edits


def test_mute_unmute_boost_and_undo() -> None:
    state = _liked_state(A, CATALOG)
    muted = A.update(state, MuteFacetEvent(FACET_ID))
    recs, _ = A.recommend(muted, 6, 0.0)
    assert {r.slot for r in recs} == {SelectionSlot.EXPLORE}
    assert A.profile(muted).facets[0].muted
    sel, _ = A.select_next(muted, InteractionMode.SWIPE, 5)
    assert {it.slot for it in sel.items} == {SelectionSlot.EXPLORE}
    unmuted = A.update(muted, UnmuteFacetEvent(FACET_ID))
    assert A.recommend(unmuted, 6, 0.0)[0] == A.recommend(state, 6, 0.0)[0]
    undone = A.update(muted, UndoEvent(muted.event_count))
    assert A.recommend(undone, 6, 0.0)[0] == A.recommend(state, 6, 0.0)[0]
    boosted = A.update(state, BoostFacetEvent(FACET_ID, 2.0))
    assert A.profile(boosted).facets[0].boost == 2.0
    diag = A.diagnostics(boosted)
    assert diag["selection_explore_share"] == pytest.approx((0.1 + 0.4 * DEFAULT_EXPLORATION) / 2.0)
    assert diag["recommendation_explore_share"] == pytest.approx(0.3 * DEFAULT_EXPLORATION / 2.0)
    still_muted = A.update(muted, BoostFacetEvent(FACET_ID, 3.0))
    assert A.profile(still_muted).facets[0].muted  # boosting never unmutes


def test_profile_confidence_and_representatives() -> None:
    fresh = A.profile(A.init_state(CATALOG, 0))
    (f0,) = fresh.facets
    assert f0.facet_id == FACET_ID
    assert f0.confidence == 0.0
    assert f0.supporting_interactions == 0
    assert f0.representative_item_ids == ()
    state = run(
        [SwipeEvent(IDS[i], SwipeVerdict.LIKE) for i in range(6)]
        + [SwipeEvent(IDS[10], SwipeVerdict.DISLIKE), SwipeEvent(IDS[11], SwipeVerdict.SKIP)]
    )
    prof = A.profile(state)
    (f0,) = prof.facets
    assert f0.confidence == pytest.approx(7.0 / (7.0 + 8.0))
    assert f0.supporting_interactions == 7  # the skip contributes nothing
    assert len(f0.representative_item_ids) == 4
    assert set(f0.representative_item_ids) <= {IDS[i] for i in range(6)}
    q = state.evidence.unit_taste
    sims = [float(CATALOG.embeddings[CATALOG.index_of(i)] @ q) for i in f0.representative_item_ids]
    assert sims == sorted(sims, reverse=True)
    assert prof.interaction_count == 8
    assert any("selection phase: exploit/explore" in n for n in prof.notes)


def test_diagnostics_content() -> None:
    state = run(
        [
            SwipeEvent(IDS[1], SwipeVerdict.LIKE),
            PairEvent(IDS[2], IDS[3], PairOutcome.LEFT),
            SwipeEvent(IDS[4], SwipeVerdict.SKIP),
        ]
    )
    d = A.diagnostics(state)
    assert d["positive_items"] == 1  # the pair winner is not a positive item (ML-2)
    assert d["negative_items"] == 0
    assert d["pair_comparisons"] == 1
    assert d["skipped"] == 1
    assert d["phase"] == "coverage"
    assert d["evidence_mass"] == pytest.approx(2.0)  # like 1 + one pair c = 1
    assert d["taste_vector_norm"] == pytest.approx(
        float(np.linalg.norm(state.evidence.taste)), abs=1e-6
    )
    assert d["clusters_visited"] == "4/4"


# ------------------------------------------------------------------------------- params / io


def test_params_are_frozen_into_state_and_persisted() -> None:
    strategy = RocchioMMRStrategy(gamma=0.5, shortlist=50)
    state = strategy.update(strategy.init_state(CATALOG, 4), SwipeEvent(IDS[1], SwipeVerdict.LIKE))
    data = json.loads(json.dumps(state.to_dict()))
    restored = registry.load_state(data, CATALOG)
    assert isinstance(restored, RocchioState)
    assert restored.params == RocchioParams(gamma=0.5, shortlist=50)
    assert np.array_equal(restored.evidence.taste, state.evidence.taste)
    # A default-configured strategy keeps using the state's params.
    assert A.recommend(restored, 5, 0.1)[0] == strategy.recommend(state, 5, 0.1)[0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": -1.0},
        {"beta": 0.0},
        {"prior_mass": 0.0},
        {"explore_min": 0.6, "explore_max": 0.5},
        {"batch_lambda": 1.5},
        {"grid_lambda": -0.1},
        {"shortlist": 0},
        {"shortlist": 2.5},
        {"exclude_seen": 1},
        {"gamma": float("nan")},
        {"alpha": True},
    ],
)
def test_invalid_params(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 (several messages)
        RocchioMMRStrategy(**kwargs)


def test_int_params_are_coerced_to_float() -> None:
    p = RocchioParams(alpha=2, gamma=0)
    assert isinstance(p.alpha, float)
    assert p.to_dict()["alpha"] == 2.0


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.pop("ledger"),
        lambda p: p["params"].pop("alpha"),
        lambda p: p["params"].update(extra=1),
        lambda p: p["params"].update(alpha="x"),
        lambda p: p["params"].update(shortlist=1.5),
        lambda p: p["params"].update(exclude_seen=0),
        lambda p: p["params"].update(beta=float("inf")),
        lambda p: p.update(params=[]),
        lambda p: p["ledger"]["seen"].append("unknown-item"),
    ],
)
def test_malformed_payload(mutate: Any) -> None:
    state = A.update(A.init_state(CATALOG, 0), SwipeEvent(IDS[1], SwipeVerdict.LIKE))
    data = json.loads(json.dumps(state.to_dict()))
    mutate(data["payload"])
    with pytest.raises(SerializationError):
        RocchioState.from_dict(data, CATALOG)


def test_derive_evidence_is_pure() -> None:
    state = run(
        [SwipeEvent(IDS[1], SwipeVerdict.LIKE), MuteFacetEvent("f0"), BoostFacetEvent("f0", 2.0)]
    )
    a = derive_evidence(state.ledger, CATALOG, state.params)
    b = derive_evidence(state.ledger, CATALOG, state.params)
    assert np.array_equal(a.taste, b.taste)
    assert a.muted
    assert a.boost == 2.0
    assert state.evidence is state.evidence  # cached per state object


def test_zero_taste_vector_is_handled() -> None:
    """alpha = 0, no evidence: q = 0, all scores 0, ranking falls back to catalog order."""
    strategy = RocchioMMRStrategy(alpha=0.0)
    state = strategy.update(strategy.init_state(CATALOG, 0), SetExplorationEvent(0.0))
    assert not state.evidence.unit_taste.any()
    recs, _ = strategy.recommend(state, 3, 0.0)
    assert [r.item_id for r in recs] == list(IDS[:3])
    assert strategy.diagnostics(state)["cos_taste_to_prior"] == 0.0


def test_coverage_without_medoids_and_exhausted_exploit() -> None:
    """No medoids: the first coverage pick is a random item; exploit stops at an empty pool."""
    rng = np.random.default_rng(3)
    emb = rng.standard_normal((6, 5)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    cat = CatalogView.from_arrays(
        item_ids=[f"m{i}" for i in range(6)],
        embeddings=emb,
        reduced=np.ascontiguousarray(emb[:, :2]),
        umap_xy=np.zeros((6, 2), dtype=np.float32),
        cluster_labels=np.zeros(6, dtype=np.int64),
        medoid_indices=np.zeros(0, dtype=np.int64),
        categories=["x"] * 6,
        embedding_model="m",
        embedding_model_version="v",
        projection_version="p",
    )
    state = A.init_state(cat, 0)
    sel, _ = A.select_next(state, InteractionMode.SWIPE, 2)
    assert "random starting item" in sel.items[0].reasoning
    assert "farthest unseen item" in sel.items[1].reasoning
    for i in cat.item_ids:
        state = A.update(state, FeedEvent(i, FeedVerdict.SAVE))
    assert A.select_next(state, InteractionMode.FEED, 3)[0].items == ()
