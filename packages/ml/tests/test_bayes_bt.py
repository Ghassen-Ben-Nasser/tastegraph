"""Strategy B (``bayes_bt``): posterior properties, evidence rules, selection, edits, state."""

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
from tastegraph_ml.errors import SerializationError, StateSchemaError
from tastegraph_ml.ledger import DEFAULT_EXPLORATION
from tastegraph_ml.strategies._evidence import EvidenceWeights, fold
from tastegraph_ml.strategies._picker import top_rows
from tastegraph_ml.strategies._posterior import feature_space
from tastegraph_ml.strategies.bayes_bt import (
    FACET_ID,
    BayesBTStrategy,
    BayesParams,
    BayesState,
    facet_label,
    fit_posterior,
    grid_explore_count,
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

CATALOG = synthetic_catalog(n=40, dim=16, reduced_dim=6, seed=11)
IDS = CATALOG.item_ids
item = st.sampled_from(IDS)
B = BayesBTStrategy()
EXACT = BayesBTStrategy(newton_steps=60, grad_tol=1e-12)
"""Converged fits: the monotonicity properties hold for the exact MAP."""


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
    events: Sequence[InteractionEvent], strategy: BayesBTStrategy = B, seed: int = 0
) -> BayesState:
    state = strategy.init_state(CATALOG, seed)
    for ev in events:
        state = strategy.update(state, ev)
    return state


def row(item_id: str) -> int:
    return CATALOG.index_of(item_id)


def logit(state: BayesState, item_id: str) -> float:
    post = state.posterior
    return float(post.space.z[row(item_id)] @ post.w + post.b)


def advantage(state: BayesState, a: str, b: str) -> float:
    post = state.posterior
    return float((post.space.z[row(a)] - post.space.z[row(b)]) @ post.w)


def has_verdict(state: BayesState, item_id: str) -> bool:
    return any(v.row == row(item_id) for v in state.evidence.verdicts)


def warm(extra: Sequence[InteractionEvent] = (), **params: Any) -> BayesState:
    """A state past the coverage phase: 8 swipes (4 likes) plus ``extra``."""
    strategy = BayesBTStrategy(**params)
    events: list[InteractionEvent] = [
        SwipeEvent(IDS[i], SwipeVerdict.LIKE if i % 2 == 0 else SwipeVerdict.DISLIKE)
        for i in range(8)
    ]
    return run([*events, *extra], strategy)


# --------------------------------------------------------------------------- posterior


@settings(max_examples=150, deadline=None)
@given(
    prefix=st.lists(evidence_events(), max_size=10),
    pair=st.lists(item, min_size=2, max_size=2, unique=True),
    left_wins=st.booleans(),
)
def test_posterior_mean_moves_toward_the_pair_winner(
    prefix: list[InteractionEvent], pair: list[str], left_wins: bool
) -> None:
    """Adding "a beats b" strictly raises the posterior-mean utility of a relative to b."""
    a, b = pair
    before = run(prefix, EXACT)
    assume(a not in before.ledger.removed and b not in before.ledger.removed)
    outcome = PairOutcome.LEFT if left_wins else PairOutcome.RIGHT
    winner, loser = (a, b) if left_wins else (b, a)
    after = EXACT.update(before, PairEvent(a, b, outcome))
    assert after.posterior.fit.grad_norm < 1e-8
    assert advantage(after, winner, loser) > advantage(before, winner, loser)


@settings(max_examples=150, deadline=None)
@given(prefix=st.lists(evidence_events(), max_size=10), target=item, like=st.booleans())
def test_like_raises_and_dislike_lowers_the_items_logit(
    prefix: list[InteractionEvent], target: str, like: bool
) -> None:
    """A new absolute verdict strictly moves ``w^T z + b`` of the item in its direction."""
    before = run(prefix, EXACT)
    assume(target not in before.ledger.removed and not has_verdict(before, target))
    verdict = SwipeVerdict.LIKE if like else SwipeVerdict.DISLIKE
    after = EXACT.update(before, SwipeEvent(target, verdict))
    if like:
        assert logit(after, target) > logit(before, target)
    else:
        assert logit(after, target) < logit(before, target)


@settings(max_examples=100, deadline=None)
@given(
    items=st.lists(item, min_size=2, max_size=14, unique=True),
    kinds=st.lists(st.integers(0, 3), min_size=14, max_size=14),
    data=st.data(),
)
def test_posterior_is_order_invariant(
    items: list[str], kinds: list[int], data: st.DataObject
) -> None:
    """Evidence on distinct items in any order gives a bit-identical posterior and recs."""
    events: list[InteractionEvent] = []
    it = iter(items)
    for kind, first in zip(kinds, it, strict=False):
        if kind == 0:
            events.append(SwipeEvent(first, SwipeVerdict.LIKE))
        elif kind == 1:
            events.append(SwipeEvent(first, SwipeVerdict.DISLIKE))
        elif kind == 2:
            events.append(FeedEvent(first, FeedVerdict.SAVE))
        else:
            second = next(it, None)
            if second is not None:
                events.append(PairEvent(first, second, PairOutcome.LEFT))
    shuffled = data.draw(st.permutations(events))
    a, b = run(events), run(shuffled)
    assert np.array_equal(a.posterior.fit.theta, b.posterior.fit.theta)
    assert np.array_equal(a.posterior.fit.chol, b.posterior.fit.chol)
    assert B.recommend(a, 10, 0.3)[0] == B.recommend(b, 10, 0.3)[0]


@settings(max_examples=100, deadline=None)
@given(
    prefix=st.lists(evidence_events(), max_size=8),
    suffix=st.lists(evidence_events(), max_size=8),
    target=item,
)
def test_remove_equals_never_liked(
    prefix: list[InteractionEvent], suffix: list[InteractionEvent], target: str
) -> None:
    with_like = run(
        [*prefix, SwipeEvent(target, SwipeVerdict.LIKE), *suffix, RemoveItemEvent(target)]
    )
    without = run([*prefix, *suffix, RemoveItemEvent(target)])
    assert np.array_equal(with_like.posterior.fit.theta, without.posterior.fit.theta)
    assert B.recommend(with_like, 12, 0.5)[0] == B.recommend(without, 12, 0.5)[0]
    for mode in InteractionMode:
        assert B.select_next(with_like, mode, 3)[0] == B.select_next(without, mode, 3)[0]
    assert target not in [r.item_id for r in B.recommend(with_like, 40, 0.0)[0]]


@settings(max_examples=100, deadline=None)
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
    assert np.array_equal(undone.posterior.fit.theta, never.posterior.fit.theta)
    assert B.profile(undone) == B.profile(never)
    assert B.recommend(undone, 10, 0.3)[0] == B.recommend(never, 10, 0.3)[0]
    for mode in InteractionMode:
        assert B.select_next(undone, mode, 3)[0] == B.select_next(never, mode, 3)[0]


@settings(max_examples=100, deadline=None)
@given(events=st.lists(evidence_events(), max_size=20))
def test_positive_verdicts_are_exactly_the_ledger_likes(events: list[InteractionEvent]) -> None:
    state = run(events)
    positives = {IDS[r] for r in state.evidence.positive_rows}
    assert positives == set(state.ledger.liked)
    negatives = {IDS[r] for r in state.evidence.negative_rows}
    assert set(state.ledger.disliked) <= negatives
    assert not (positives | negatives) & set(state.ledger.removed)
    for cp in state.evidence.comparisons:
        assert IDS[cp.winner] not in state.ledger.removed
        assert IDS[cp.loser] not in state.ledger.removed
    p = state.posterior.like_probability(np.arange(CATALOG.size, dtype=np.int64))
    assert np.all((p >= 0.0) & (p <= 1.0))
    assert np.all(np.isfinite(state.posterior.fit.theta))


def test_evidence_rows_and_weights() -> None:
    a, b, c, d = IDS[:4]
    led = run(
        [
            SwipeEvent(a, SwipeVerdict.LIKE),
            PairEvent(b, c, PairOutcome.RIGHT),
            PairEvent(c, d, PairOutcome.BOTH),
            GridEvent((IDS[5], IDS[6], IDS[7]), (IDS[6],)),
            GridEvent((IDS[8], IDS[9]), ()),
            FeedEvent(IDS[10], FeedVerdict.SAVE),
            SwipeEvent(IDS[11], SwipeVerdict.LIKE),
            SwipeEvent(IDS[11], SwipeVerdict.SKIP),
        ]
    ).ledger
    ev = fold(led, CATALOG, EvidenceWeights())
    verdicts = {IDS[v.row]: (v.y, v.weight, v.explicit) for v in ev.verdicts}
    assert verdicts == {
        a: (1, 1.0, True),
        c: (1, 0.5, True),  # "both": weak positive (the left/right comparison stays separate)
        d: (1, 0.5, True),
        IDS[6]: (1, 1.0, True),
        IDS[8]: (0, 0.25, False),  # "none of these": implicit weak negatives
        IDS[9]: (0, 0.25, False),
        IDS[10]: (1, 1.5, True),
    }
    comps = {(IDS[cp.winner], IDS[cp.loser], cp.weight) for cp in ev.comparisons}
    assert comps == {(c, b, 1.0), (IDS[6], IDS[5], 0.25), (IDS[6], IDS[7], 0.25)}
    assert ev.support == 6  # 8 events; the skip and the like it cleared no longer contribute
    unary = fold(led, CATALOG, EvidenceWeights(grid_pairwise=False))
    assert {IDS[v.row] for v in unary.verdicts if not v.explicit} == {
        IDS[5],
        IDS[7],
        IDS[8],
        IDS[9],
    }
    assert {(IDS[cp.winner], IDS[cp.loser]) for cp in unary.comparisons} == {(c, b)}


def test_implicit_negative_never_overrides_an_explicit_verdict() -> None:
    a, b = IDS[:2]
    ev = run(
        [SwipeEvent(a, SwipeVerdict.LIKE), GridEvent((a, b), ()), SwipeEvent(b, SwipeVerdict.LIKE)]
    ).evidence
    assert {(IDS[v.row], v.y, v.explicit) for v in ev.verdicts} == {(a, 1, True), (b, 1, True)}


# --------------------------------------------------------------------------- selection


def test_coverage_first_then_active_learning() -> None:
    sel, _ = B.select_next(B.init_state(CATALOG, 0), InteractionMode.SWIPE, 4)
    assert [it.slot for it in sel.items] == [SelectionSlot.COVERAGE] * 4
    assert len({int(CATALOG.cluster_labels[row(i)]) for i in sel.item_ids}) == 4
    state = warm()
    sel, _ = B.select_next(state, InteractionMode.PAIR, 2)
    assert {it.slot for it in sel.items} == {SelectionSlot.UNCERTAINTY}
    assert all(it.facet_id == FACET_ID for it in sel.items)
    assert "expected information gain" in sel.items[0].reasoning
    # The coverage phase also governs pairs and grids.
    fresh = B.init_state(CATALOG, 0)
    for mode in (InteractionMode.PAIR, InteractionMode.GRID):
        sel, _ = B.select_next(fresh, mode, 2)
        assert {it.slot for it in sel.items} == {SelectionSlot.COVERAGE}


def test_pair_is_the_max_eig_pair_of_the_mean_shortlist() -> None:
    """With exploration share 0 the shortlist is the top pair_shortlist rows by mean utility."""
    state = warm(explore_min=0.0, explore_max=0.0, pair_shortlist=10)
    sel, _ = B.select_next(state, InteractionMode.PAIR, 1)
    post = state.posterior
    avail = np.ones(CATALOG.size, dtype=np.bool_)
    avail[[row(i) for i in state.ledger.excluded]] = False
    short = top_rows(post.utility(), avail, 10)
    eig, _, _ = post.pair_eig(short, 32)
    best = float(eig.max())
    got = {row(i) for i in sel.item_ids}
    assert sel.items[0].score == pytest.approx(best)
    a, b = np.unravel_index(int(np.argmax(np.triu(eig, 1))), eig.shape)
    assert got == {int(short[a]), int(short[b])}
    assert best > float(np.median(eig[np.triu_indices(10, 1)]))


def test_eig_prefers_uncertain_pairs_after_evidence() -> None:
    """A pair that was just answered (twice) is less informative than a fresh one."""
    a, b = IDS[20], IDS[21]
    state = warm([PairEvent(a, b, PairOutcome.LEFT), PairEvent(a, b, PairOutcome.LEFT)])
    post = state.posterior
    fresh = warm().posterior
    rows = np.asarray([row(a), row(b)], dtype=np.int64)
    eig_after, _, var_after = post.pair_eig(rows)
    eig_before, _, var_before = fresh.pair_eig(rows)
    assert var_after[0, 1] < var_before[0, 1]
    assert eig_after[0, 1] < eig_before[0, 1]


def test_thompson_selection_is_deterministic_given_the_rng() -> None:
    state = warm()
    s1, after1 = B.select_next(state, InteractionMode.GRID, 9)
    s2, after2 = B.select_next(state, InteractionMode.GRID, 9)
    assert s1 == s2
    assert after1.rng == after2.rng
    assert after1.rng != state.rng
    after_evidence = B.update(state, SwipeEvent(IDS[30], SwipeVerdict.SKIP))
    assert after_evidence.rng == state.rng  # evidence never touches the RNG
    other = B.select_next(after1, InteractionMode.GRID, 9)[0]
    assert other != s1  # a different RNG position gives different Thompson draws


@pytest.mark.parametrize(("exploration", "explore_cells"), [(0.0, 1), (0.5, 3), (1.0, 4)])
def test_grid_slots(exploration: float, explore_cells: int) -> None:
    state = warm([SetExplorationEvent(exploration)])
    sel, _ = B.select_next(state, InteractionMode.GRID, 9)
    slots = [it.slot for it in sel.items]
    assert len(slots) == 9
    assert slots.count(SelectionSlot.EXPLORE) == explore_cells
    assert slots.count(SelectionSlot.EXPLOIT) == 9 - explore_cells
    for it in sel.items:
        if it.slot is SelectionSlot.EXPLOIT:
            assert "Thompson" in it.reasoning
            assert it.facet_id == FACET_ID
        else:
            assert "uncertain" in it.reasoning
            assert it.facet_id is None


def test_grid_explore_count_rules() -> None:
    gen = np.random.default_rng(0)
    assert grid_explore_count(9, 0.3, gen) == 3
    assert grid_explore_count(9, 0.01, gen) == 1
    assert grid_explore_count(9, 0.0, gen) == 0
    assert grid_explore_count(4, 1.0, gen) == 4
    assert grid_explore_count(1, 1.0, gen) == 1
    assert grid_explore_count(1, 0.0, gen) == 0


def test_explore_card_is_the_most_uncertain_unvisited_medoid() -> None:
    state = warm([SetExplorationEvent(1.0)], explore_min=1.0, explore_max=1.0)
    sel, _ = B.select_next(state, InteractionMode.SWIPE, 1)
    (it,) = sel.items
    assert it.slot is SelectionSlot.EXPLORE
    seen_clusters = {int(CATALOG.cluster_labels[row(i)]) for i in state.ledger.seen}
    medoids = [
        int(m)
        for m in CATALOG.medoid_indices
        if int(CATALOG.cluster_labels[m]) not in seen_clusters
    ]
    if medoids:
        sd = np.sqrt(state.posterior.utility_var(np.asarray(medoids, dtype=np.int64)))
        assert row(it.item_id) == medoids[int(np.argmax(sd))]
    else:
        pool = [r for r in range(CATALOG.size) if IDS[r] not in state.ledger.excluded]
        sd = np.sqrt(state.posterior.utility_var(np.asarray(pool, dtype=np.int64)))
        assert row(it.item_id) == pool[int(np.argmax(sd))]


def test_feed_mode_has_no_coverage_phase() -> None:
    sel, _ = B.select_next(B.init_state(CATALOG, 0), InteractionMode.FEED, 3)
    assert SelectionSlot.COVERAGE not in {it.slot for it in sel.items}


# --------------------------------------------------------------------------- recommend


@settings(max_examples=80, deadline=None)
@given(prefix=st.lists(evidence_events(), max_size=12), n=st.integers(0, 40))
def test_diversity_zero_is_pure_posterior_mean_ranking(
    prefix: list[InteractionEvent], n: int
) -> None:
    state = run([*prefix, SetExplorationEvent(0.0)])
    recs, after = B.recommend(state, n, 0.0)
    assert after.rng == state.rng  # no wildcards: no draws
    post = state.posterior
    blocked = set(state.ledger.removed) | set(state.ledger.disliked) | set(state.ledger.seen)
    blocked |= {IDS[r] for r in state.evidence.negative_rows}
    cand = [r for r in range(CATALOG.size) if IDS[r] not in blocked]
    u = post.utility().astype(np.float64)
    want = sorted(cand, key=lambda r: (-u[r], r))[:n]
    assert [row(r.item_id) for r in recs] == want
    probs = post.like_probability(np.asarray(want, dtype=np.int64)) if want else []
    for r, p in zip(recs, probs, strict=True):
        assert r.score == pytest.approx(float(p))
        assert r.slot is SelectionSlot.EXPLOIT
        assert r.facet_id == FACET_ID
        assert set(r.because_item_ids) <= set(state.ledger.liked)


def test_ucb_bonus_reranks_by_mean_plus_sd() -> None:
    strategy = BayesBTStrategy(rec_ucb=2.0)
    state = run([SwipeEvent(IDS[0], SwipeVerdict.LIKE), SetExplorationEvent(0.0)], strategy)
    recs, _ = strategy.recommend(state, 10, 0.0)
    post = state.posterior
    cand = [r for r in range(CATALOG.size) if IDS[r] not in state.ledger.seen]
    score = post.utility().astype(np.float64)[cand] + 2.0 * np.sqrt(
        post.utility_var(np.asarray(cand, dtype=np.int64))
    )
    want = [cand[j] for j in np.argsort(-score, kind="stable")[:10]]
    assert [row(r.item_id) for r in recs] == want


def test_wildcards_are_thompson_picks_in_unliked_clusters() -> None:
    state = warm([SetExplorationEvent(1.0)])
    recs, after = B.recommend(state, 20, 0.2)
    wild = [r for r in recs if r.slot is SelectionSlot.EXPLORE]
    assert len(wild) == round(20 * 0.3)
    assert after.rng != state.rng
    liked_clusters = {int(CATALOG.cluster_labels[row(i)]) for i in state.ledger.liked}
    first = wild[0]
    assert "Thompson" in first.reasoning
    if "no likes in yet" in first.reasoning:
        assert int(CATALOG.cluster_labels[row(first.item_id)]) not in liked_clusters
    assert all(r.facet_id is None and r.because_item_ids == () for r in wild)


def test_mute_unmute_boost_and_undo() -> None:
    state = warm()
    muted = B.update(state, MuteFacetEvent(FACET_ID))
    recs, _ = B.recommend(muted, 10, 0.3)
    assert {r.slot for r in recs} == {SelectionSlot.EXPLORE}
    sel, _ = B.select_next(muted, InteractionMode.SWIPE, 5)
    assert {it.slot for it in sel.items} == {SelectionSlot.EXPLORE}
    assert B.profile(muted).facets[0].muted
    # Boost never unmutes; unmute and undo restore.
    still = B.update(muted, BoostFacetEvent(FACET_ID, 3.0))
    assert B.profile(still).facets[0].muted
    assert B.profile(still).facets[0].boost == 3.0
    unmuted = B.update(still, UnmuteFacetEvent(FACET_ID))
    assert not B.profile(unmuted).facets[0].muted
    undone = B.update(muted, UndoEvent(muted.event_count))
    assert B.recommend(undone, 10, 0.3)[0] == B.recommend(state, 10, 0.3)[0]
    # A boost divides the exploration share.
    boosted = B.update(state, BoostFacetEvent(FACET_ID, 4.0))
    assert B.diagnostics(boosted)["selection_explore_share"] == pytest.approx(
        (0.1 + 0.4 * DEFAULT_EXPLORATION) / 4.0
    )
    assert B.diagnostics(boosted)["recommendation_explore_share"] == pytest.approx(
        0.3 * DEFAULT_EXPLORATION / 4.0
    )


# --------------------------------------------------------------------------- profile


def test_profile_confidence_representatives_and_label() -> None:
    fresh = B.profile(B.init_state(CATALOG, 0))
    assert fresh.facets[0].confidence == 0.0
    assert fresh.facets[0].representative_item_ids == ()
    assert fresh.facets[0].label is None
    state = warm()
    prof = B.profile(state)
    facet = prof.facets[0]
    assert 0.0 < facet.confidence < 1.0
    assert set(facet.representative_item_ids) <= set(state.ledger.liked)
    u = state.posterior.utility()
    reps = [row(i) for i in facet.representative_item_ids]
    assert reps == sorted(reps, key=lambda r: -u[r])
    assert facet.supporting_interactions == 8
    assert facet.label is not None
    more = warm([SwipeEvent(IDS[i], SwipeVerdict.LIKE) for i in range(8, 20, 2)])
    assert B.profile(more).facets[0].confidence > facet.confidence


def test_facet_label_uses_majority_attributes_and_categories() -> None:
    rows = [0, 4, 8, 1]  # synthetic categories: chair, chair, chair, table
    assert facet_label(CATALOG, rows, None) == "chair"
    attrs = {
        IDS[0]: {"material": "walnut"},
        IDS[4]: {"material": "walnut", "color": "red"},
        IDS[8]: {"material": "oak"},
    }
    assert facet_label(CATALOG, rows, attrs) == "walnut · chair"
    assert facet_label(CATALOG, [0, 1], None) == "chair · table"
    assert facet_label(CATALOG, [], None) is None


def test_facet_label_reads_slugs_as_words() -> None:
    """Phase 2 QA: the taste map showed the raw slug ``media_console`` as a facet label."""
    cat = CatalogView.from_arrays(
        item_ids=list(CATALOG.item_ids[:4]),
        embeddings=CATALOG.embeddings[:4],
        reduced=CATALOG.reduced[:4],
        umap_xy=CATALOG.umap_xy[:4],
        cluster_labels=np.zeros(4, dtype=np.int64),
        medoid_indices=np.array([0]),
        categories=["media_console"] * 4,
        embedding_model="synthetic/random-unit",
        embedding_model_version="v1",
        projection_version="synthetic-p1",
    )
    attrs = {cat.item_ids[0]: {"style": "mid_century"}}
    assert facet_label(cat, [0, 1, 2], attrs) == "media console"
    assert facet_label(cat, [0], attrs) == "mid century · media console"
    labelled = BayesBTStrategy(item_attributes={i: {"material": "walnut"} for i in IDS})
    label = labelled.profile(warm()).facets[0].label
    assert label is not None
    assert label.startswith("walnut · ")


def test_diagnostics_content() -> None:
    state = warm()
    diag = B.diagnostics(state)
    assert json.loads(json.dumps(diag)) == diag
    assert diag["last_answered_pair_eig_bits"] is None
    assert diag["converged"] is True
    assert diag["unary_rows"] == 8
    assert diag["phase"] == "active learning"
    a, b = IDS[20], IDS[21]
    with_pair = B.update(state, PairEvent(a, b, PairOutcome.RIGHT))
    diag = B.diagnostics(with_pair)
    eig, _, _ = state.posterior.pair_eig(np.asarray([row(b), row(a)], dtype=np.int64))
    assert diag["last_answered_pair_eig_bits"] == pytest.approx(float(eig[0, 1]), abs=1e-6)
    assert diag["pairwise_rows"] == 1
    assert diag["posterior_trace"] == pytest.approx(
        float(np.trace(with_pair.posterior.w_covariance)), abs=1e-5
    )
    assert len(diag["top_variances"]) == 3  # type: ignore[arg-type]


# --------------------------------------------------------------------------- persistence


def test_params_are_frozen_into_state_and_persisted() -> None:
    custom = BayesBTStrategy(prior_var_w=9.0, grid_pairwise=False, eig_nodes=8)
    state = custom.init_state(CATALOG, 5)
    data = json.loads(json.dumps(state.to_dict()))
    assert data["schema_version"] == 1
    restored = registry.load_state(data, CATALOG)
    assert isinstance(restored, BayesState)
    assert restored.params == custom.params
    assert restored == state
    assert BayesState.from_dict(data, CATALOG).params.prior_var_w == 9.0


def test_schema_version_and_malformed_payloads_are_rejected() -> None:
    data = warm().to_dict()
    bad = dict(data, schema_version=2)
    with pytest.raises(StateSchemaError):
        BayesState.from_dict(bad, CATALOG)
    for mutate in (
        lambda d: d["payload"].pop("params"),
        lambda d: d["payload"]["params"].update(prior_var_w="x"),
        lambda d: d["payload"]["params"].update(extra=1),
        lambda d: d["payload"]["params"].update(grid_pairwise=1),
        lambda d: d["payload"]["params"].update(eig_nodes=2.5),
    ):
        broken = json.loads(json.dumps(data))
        mutate(broken)
        with pytest.raises(SerializationError):
            BayesState.from_dict(broken, CATALOG)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"prior_var_w": 0.0},
        {"prior_var_b": -1.0},
        {"explore_min": 0.6},
        {"tau_min": 2.0},
        {"newton_steps": 0},
        {"pair_shortlist": 1},
        {"eig_nodes": 1},
        {"shortlist": 0},
        {"grid_pairwise": 1},
        {"batch_lambda": 1.5},
        {"rec_ucb": float("nan")},
        {"jitter": True},
        {"newton_steps": 2.0},
    ],
)
def test_invalid_params(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 (messages vary per field)
        BayesParams(**kwargs)


def test_int_params_are_coerced_to_float() -> None:
    p = BayesParams(prior_var_w=4, tau_max=2)
    assert isinstance(p.prior_var_w, float)
    assert isinstance(p.tau_max, float)
    assert BayesParams.from_dict(p.to_dict()) == p


def test_fit_posterior_can_drop_a_comparison() -> None:
    state = warm([PairEvent(IDS[20], IDS[21], PairOutcome.LEFT)])
    dropped = fit_posterior(CATALOG, state.params, state.evidence, drop_comparison=0)
    assert np.array_equal(dropped.fit.theta, warm().posterior.fit.theta)
    assert feature_space(CATALOG) is dropped.space


def test_grid_comparison_mass_is_normalized_per_grid() -> None:
    """MLR-05: a 4-pick 9-cell grid adds 5 x 0.25 of comparison mass (not 4 x 5 x 0.25)."""
    shown = tuple(IDS[20:29])
    picked = shown[:4]
    ev = fold(run([GridEvent(shown, picked)]).ledger, CATALOG, EvidenceWeights())
    assert len(ev.comparisons) == 4 * 5
    assert {cp.weight for cp in ev.comparisons} == {0.25 / 4}
    comparison_mass = sum(cp.weight for cp in ev.comparisons)
    assert comparison_mass == pytest.approx(5 * 0.25)  # each unpicked cell: 0.25 in total
    assert ev.mass == pytest.approx(4 * 1.0 + 5 * 0.25)
    for loser in shown[4:]:
        row = CATALOG.index_of(loser)
        assert sum(cp.weight for cp in ev.comparisons if cp.loser == row) == pytest.approx(0.25)
