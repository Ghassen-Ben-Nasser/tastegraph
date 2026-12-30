"""Strategy C (``multifacet``): facet birth, stable ids, edits, slot allocation, persistence."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from tastegraph_ml import registry
from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.errors import SerializationError
from tastegraph_ml.strategies.multi_facet import (
    MultiFacetParams,
    MultiFacetState,
    MultiFacetStrategy,
    birth_threshold,
    facet_id_for,
    largest_remainder,
    smooth_round_robin,
)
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


def clustered_catalog(
    n_clusters: int = 6, per: int = 15, dim: int = 24, spread: float = 0.12, seed: int = 0
) -> CatalogView:
    """Well-separated clusters, PCA-reduced coordinates, true medoids, one category each."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_clusters, dim))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    emb = np.vstack(
        [centres[c] + spread * rng.standard_normal((per, dim)) for c in range(n_clusters)]
    )
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    emb32 = emb.astype(np.float32)
    emb32 /= np.linalg.norm(emb32, axis=1, keepdims=True)
    labels = np.repeat(np.arange(n_clusters), per)
    medoids = [
        int(np.flatnonzero(labels == c)[np.argmax(emb[labels == c] @ centres[c])])
        for c in range(n_clusters)
    ]
    centred = emb32 - emb32.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    reduced = np.ascontiguousarray((centred @ vt[:8].T).astype(np.float32))
    cats = ("chair", "sofa", "lamp", "table", "rug", "shelf")
    return CatalogView.from_arrays(
        item_ids=[f"c{i:03d}" for i in range(emb.shape[0])],
        embeddings=emb32,
        reduced=reduced,
        umap_xy=rng.standard_normal((emb.shape[0], 2)).astype(np.float32),
        cluster_labels=labels,
        medoid_indices=np.asarray(medoids),
        categories=[cats[c % len(cats)] for c in labels],
        embedding_model="synthetic/clustered",
        embedding_model_version="v1",
        projection_version="p1",
    )


CAT = clustered_catalog()
IDS = CAT.item_ids
item = st.sampled_from(IDS)
C = MultiFacetStrategy()


def members(cluster: int) -> list[str]:
    return [IDS[i] for i in np.flatnonzero(CAT.cluster_labels == cluster)]


def run(
    events: Sequence[InteractionEvent], strategy: MultiFacetStrategy = C, seed: int = 0
) -> MultiFacetState:
    state = strategy.init_state(CAT, seed)
    for ev in events:
        state = strategy.update(state, ev)
    return state


def bimodal(extra: Sequence[InteractionEvent] = (), strategy: MultiFacetStrategy = C):
    """Likes alternating between clusters 0 and 3, dislikes from cluster 1."""
    a, b, bad = members(0), members(3), members(1)
    events: list[InteractionEvent] = []
    for i in range(4):
        events += [SwipeEvent(a[i], SwipeVerdict.LIKE), SwipeEvent(b[i], SwipeVerdict.LIKE)]
    events += [SwipeEvent(bad[i], SwipeVerdict.DISLIKE) for i in range(3)]
    return run([*events, *extra], strategy)


def ids(state: MultiFacetState) -> list[str]:
    return [f.facet_id for f in state.facets.facets]


@st.composite
def evidence_events(draw: st.DrawFn) -> InteractionEvent:
    choice = draw(st.integers(0, 5))
    if choice in (0, 5):
        return SwipeEvent(draw(item), draw(st.sampled_from(SwipeVerdict)))
    if choice == 1:
        left, right = draw(st.lists(item, min_size=2, max_size=2, unique=True))
        return PairEvent(left, right, draw(st.sampled_from(PairOutcome)))
    if choice == 2:
        shown = draw(st.lists(item, min_size=1, max_size=9, unique=True))
        return GridEvent(tuple(shown), tuple(draw(st.lists(st.sampled_from(shown), unique=True))))
    if choice == 3:
        return FeedEvent(draw(item), draw(st.sampled_from(FeedVerdict)))
    return RemoveItemEvent(draw(item))


# ------------------------------------------------------------------------------- facets


def test_two_aesthetics_give_two_facets() -> None:
    state = bimodal()
    fs = state.facets
    assert len(fs.facets) == 2
    f0, f1 = fs.facets
    assert f0.facet_id == facet_id_for(members(0)[0])
    assert f1.facet_id == facet_id_for(members(3)[0])
    assert {int(CAT.cluster_labels[r]) for r in f0.members} == {0}
    assert {int(CAT.cluster_labels[r]) for r in f1.members} == {3}
    assert float(fs.weights.sum()) == pytest.approx(1.0)
    assert np.all(fs.weights > 0.0)
    # Each facet's own posterior prefers its own cluster.
    u0, u1 = f0.posterior.utility(), f1.posterior.utility()
    c0, c3 = CAT.cluster_labels == 0, CAT.cluster_labels == 3
    assert u0[c0].mean() > u0[c3].mean()
    assert u1[c3].mean() > u1[c0].mean()
    # A single-direction model would mix them; C's recommendations cover both clusters.
    recs, _ = C.recommend(state, 8, 0.0)
    clusters = Counter(
        int(CAT.cluster_labels[CAT.index_of(r.item_id)])
        for r in recs
        if r.slot is SelectionSlot.EXPLOIT
    )
    assert clusters[0] >= 2
    assert clusters[3] >= 2


def test_max_facets_caps_k() -> None:
    likes = [SwipeEvent(members(c)[0], SwipeVerdict.LIKE) for c in range(6)]
    one = {"min_facet_mass": 1.0}  # a single like is enough to hold slots here
    assert len(run(likes, MultiFacetStrategy(max_facets=6, **one)).facets.facets) == 6
    assert len(run(likes, MultiFacetStrategy(**one)).facets.facets) == 5  # default cap
    capped = MultiFacetStrategy(max_facets=2, **one)
    state = run(likes, capped)
    assert len(state.facets.facets) == 2
    assert state.facets.candidates == 4  # the other clusters are tracked, not slot-holding
    assert [f.founder for f in state.facets.facets] == [
        CAT.index_of(members(0)[0]),
        CAT.index_of(members(1)[0]),
    ]  # equal mass: the older clusters win, in founding order


def test_single_likes_stay_candidates_until_min_facet_mass() -> None:
    """MLR-04 prune: one like per region founds a candidate, not a slot-holding facet."""
    singles = [SwipeEvent(members(c)[0], SwipeVerdict.LIKE) for c in range(4)]
    state = run(singles)
    assert state.facets.facets == ()
    assert state.facets.candidates == 4
    recs, _ = C.recommend(state, 6, 0.0)
    assert all(r.facet_id is None for r in recs)  # global posterior, as at cold start
    second = run([*singles, SwipeEvent(members(2)[1], SwipeVerdict.LIKE)])
    assert [f.facet_id for f in second.facets.facets] == [facet_id_for(members(2)[0])]
    loose = run(singles, MultiFacetStrategy(min_facet_mass=1.0))
    assert len(loose.facets.facets) == 4


def test_drifted_clusters_are_merged_into_the_older_one() -> None:
    """MLR-04 merge: two clusters whose centroids end up within tau_birth become one facet."""
    from tastegraph_ml.strategies._evidence import Verdict  # noqa: PLC0415
    from tastegraph_ml.strategies.multi_facet import _merge  # noqa: PLC0415

    x = CAT.embeddings.astype(np.float64)
    a, b = CAT.index_of(members(0)[0]), CAT.index_of(members(0)[1])
    far = CAT.index_of(members(3)[0])
    va, vb, vf = Verdict(a, 1, 1.0, 0), Verdict(b, 1, 1.0, 2), Verdict(far, 1, 1.0, 1)
    groups = [(a, [va], x[a].copy()), (far, [vf], x[far].copy()), (b, [vb], x[b].copy())]
    merged = _merge(groups, threshold=0.5)
    assert [g[0] for g in merged] == [a, far]
    assert [v.order for v in merged[0][1]] == [0, 2]
    assert _merge(groups, threshold=1.01) == groups  # nothing that close: unchanged


def test_birth_threshold_is_a_deterministic_catalog_quantile() -> None:
    t = birth_threshold(CAT, 0.75)
    assert t == birth_threshold(CAT, 0.75)
    assert birth_threshold(CAT, 0.25) < t < birth_threshold(CAT, 0.99)
    other = clustered_catalog(seed=1)
    assert birth_threshold(other, 0.75) != t
    assert birth_threshold(clustered_catalog(n_clusters=1, per=1), 0.75) == 0.0


@settings(max_examples=100, deadline=None)
@given(events=st.lists(evidence_events(), max_size=24), cut=st.integers(0, 24))
def test_facet_ids_are_stable_when_evidence_is_appended(
    events: list[InteractionEvent], cut: int
) -> None:
    """Appending likes on items not yet judged never renames a facet.

    (Appended dislikes can legitimately retire a facet: ``min_like_share``.)

    A facet may only disappear by merging into an older facet (its founder is then a member of
    that facet) or by being outweighed at the ``max_facets`` cap (MLR-04); the merge pass runs
    on the final centroids, so a merged cluster can also separate again.
    """
    prefix, suffix = events[:cut], events[cut:]
    before = run(prefix)
    judged = {*before.ledger.seen, *before.ledger.removed}
    suffix = [ev for ev in suffix if not set(_items(ev)) & judged and _positive(ev)]
    after = run([*prefix, *suffix])
    old = {f.facet_id: f for f in before.facets.facets}
    new = {f.facet_id: f for f in after.facets.facets}
    for fid, f in old.items():
        if fid in new:
            # Same founder; members may move when a drifting centroid merges / unmerges.
            assert new[fid].founder == f.founder
            assert f.founder in new[fid].members.tolist()
        else:
            absorbed = any(f.founder in g.members.tolist() for g in after.facets.facets)
            assert absorbed or len(new) == C.params.max_facets


def _positive(ev: InteractionEvent) -> bool:
    return (isinstance(ev, SwipeEvent) and ev.verdict is SwipeVerdict.LIKE) or (
        isinstance(ev, FeedEvent) and ev.verdict is not FeedVerdict.DISLIKE
    )


def _items(ev: InteractionEvent) -> tuple[str, ...]:
    from tastegraph_ml.types import event_item_ids  # noqa: PLC0415

    return event_item_ids(ev)


@settings(max_examples=80, deadline=None)
@given(
    prefix=st.lists(evidence_events(), max_size=10),
    suffix=st.lists(evidence_events(), max_size=10),
    target=item,
)
def test_remove_equals_never_liked(
    prefix: list[InteractionEvent], suffix: list[InteractionEvent], target: str
) -> None:
    """Including facet ids, recommendations and selections."""
    with_like = run(
        [*prefix, SwipeEvent(target, SwipeVerdict.LIKE), *suffix, RemoveItemEvent(target)]
    )
    without = run([*prefix, *suffix, RemoveItemEvent(target)])
    assert ids(with_like) == ids(without)
    assert C.profile(with_like).facets == C.profile(without).facets
    assert C.recommend(with_like, 12, 0.5)[0] == C.recommend(without, 12, 0.5)[0]
    for mode in InteractionMode:
        assert C.select_next(with_like, mode, 3)[0] == C.select_next(without, mode, 3)[0]


@settings(max_examples=80, deadline=None)
@given(
    prefix=st.lists(evidence_events(), max_size=8),
    middle=evidence_events(),
    suffix=st.lists(evidence_events(), max_size=8),
)
def test_undo_equals_never_sent(
    prefix: list[InteractionEvent], middle: InteractionEvent, suffix: list[InteractionEvent]
) -> None:
    undone = run([*prefix, middle, *suffix, UndoEvent(len(prefix) + 1)])
    never = run([*prefix, *suffix])
    assert C.profile(undone) == C.profile(never)
    assert C.recommend(undone, 10, 0.3)[0] == C.recommend(never, 10, 0.3)[0]
    for mode in InteractionMode:
        assert C.select_next(undone, mode, 3)[0] == C.select_next(never, mode, 3)[0]


def test_removing_a_founder_dissolves_its_facet_and_others_keep_their_ids() -> None:
    state = bimodal()
    keep, gone = ids(state)
    non_founder = C.update(state, RemoveItemEvent(members(0)[1]))
    assert ids(non_founder) == [keep, gone]
    no_founder = C.update(state, RemoveItemEvent(members(3)[0]))
    assert keep in ids(no_founder)
    assert gone not in ids(no_founder)
    assert facet_id_for(members(3)[1]) in ids(no_founder)  # the next member founds it again


# ------------------------------------------------------------------------------- edits


@settings(max_examples=60, deadline=None)
@given(extra=st.lists(evidence_events(), max_size=8), pick=st.integers(0, 10), n=st.integers(1, 30))
def test_mute_removes_the_facet_from_recommendations_and_selections(
    extra: list[InteractionEvent], pick: int, n: int
) -> None:
    state = bimodal(extra)
    facets = ids(state)
    assume(len(facets) >= 2)
    target = facets[pick % len(facets)]
    muted = C.update(state, MuteFacetEvent(target))
    recs, _ = C.recommend(muted, n, 0.3)
    assert target not in {r.facet_id for r in recs}
    for mode in InteractionMode:
        sel, _ = C.select_next(muted, mode, 4)
        assert target not in {it.facet_id for it in sel.items if it.slot is SelectionSlot.EXPLOIT}
    assert next(f for f in C.profile(muted).facets if f.facet_id == target).muted
    # Unmute and undo both restore the original behaviour exactly.
    assert (
        C.recommend(C.update(muted, UnmuteFacetEvent(target)), n, 0.3)[0]
        == C.recommend(state, n, 0.3)[0]
    )
    assert (
        C.recommend(C.update(muted, UndoEvent(muted.event_count)), n, 0.3)[0]
        == (C.recommend(state, n, 0.3)[0])
    )


def test_boost_increases_the_facets_share() -> None:
    state = bimodal([SetExplorationEvent(0.0)])
    first, second = ids(state)
    recs, _ = C.recommend(state, 20, 0.3)
    base = Counter(r.facet_id for r in recs)
    boosted = C.update(state, BoostFacetEvent(second, 3.0))
    recs_b, _ = C.recommend(boosted, 20, 0.3)
    after = Counter(r.facet_id for r in recs_b)
    assert after[second] > base[second]
    assert after[first] < base[first]
    weakened = C.update(state, BoostFacetEvent(second, 0.25))
    assert Counter(r.facet_id for r in C.recommend(weakened, 20, 0.3)[0])[second] < base[second]
    prof = C.profile(boosted)
    assert next(f for f in prof.facets if f.facet_id == second).boost == 3.0


def test_all_facets_muted_means_exploration_only() -> None:
    state = bimodal()
    for fid in ids(state):
        state = C.update(state, MuteFacetEvent(fid))
    recs, _ = C.recommend(state, 10, 0.3)
    assert {r.slot for r in recs} == {SelectionSlot.EXPLORE}
    for mode in (InteractionMode.SWIPE, InteractionMode.GRID, InteractionMode.FEED):
        sel, _ = C.select_next(state, mode, 4)
        assert {it.slot for it in sel.items} == {SelectionSlot.EXPLORE}
    sel, _ = C.select_next(state, InteractionMode.PAIR, 1)
    assert {it.facet_id for it in sel.items} == {None}  # EIG on the global posterior


def test_unknown_and_foreign_facet_ids_are_noops() -> None:
    state = bimodal()
    edited = state
    for ev in (MuteFacetEvent("f0"), BoostFacetEvent("f0", 2.0), MuteFacetEvent("fdeadbeef")):
        edited = C.update(edited, ev)
    assert C.profile(edited) == C.profile(state)


# ------------------------------------------------------------------------------- selection


def test_swipe_exploit_cards_carry_their_facet() -> None:
    state = bimodal([SetExplorationEvent(0.0)])
    sel, _ = C.select_next(state, InteractionMode.SWIPE, 8)
    for it in sel.items:
        if it.slot is SelectionSlot.EXPLOIT:
            assert it.facet_id in ids(state)
            assert "Thompson" in it.reasoning
        else:
            assert it.slot is SelectionSlot.EXPLORE
            assert it.facet_id is None
            assert "new facet" in it.reasoning
    assert SelectionSlot.EXPLOIT in {it.slot for it in sel.items}


def test_cross_facet_pair() -> None:
    strategy = MultiFacetStrategy(cross_pair_prob=1.0)
    state = bimodal(strategy=strategy)
    sel, _ = strategy.select_next(state, InteractionMode.PAIR, 1)
    a, b = sel.items
    assert {a.facet_id, b.facet_id} == set(ids(state))
    assert "resolve how much you weigh" in a.reasoning
    assert {a.slot, b.slot} == {SelectionSlot.UNCERTAINTY}


def test_within_facet_eig_pair() -> None:
    strategy = MultiFacetStrategy(cross_pair_prob=0.0)
    state = bimodal(strategy=strategy)
    sel, _ = strategy.select_next(state, InteractionMode.PAIR, 2)
    for a, b in sel.pairs():
        assert a.facet_id == b.facet_id
        assert a.facet_id in ids(state)
        assert a.score == b.score
        assert a.score is not None
        assert 0.0 <= a.score <= 1.0
        assert "expected information gain" in a.reasoning


@pytest.mark.parametrize(("exploration", "uncertainty", "explore"), [(0.0, 0, 1), (1.0, 1, 3)])
def test_grid_slot_allocation(exploration: float, uncertainty: int, explore: int) -> None:
    state = bimodal([SetExplorationEvent(exploration)])
    sel, _ = C.select_next(state, InteractionMode.GRID, 9)
    slots = Counter(it.slot for it in sel.items)
    assert slots[SelectionSlot.UNCERTAINTY] == uncertainty
    assert slots[SelectionSlot.EXPLORE] == explore
    exploit = [it.facet_id for it in sel.items if it.slot is SelectionSlot.EXPLOIT]
    want = largest_remainder(state.facets.allocation, len(exploit))
    assert Counter(exploit) == {f: c for f, c in zip(ids(state), want, strict=True) if c}
    if uncertainty:
        (unc,) = [it for it in sel.items if it.slot is SelectionSlot.UNCERTAINTY]
        weakest = min(state.facets.facets, key=lambda f: f.confidence)
        assert unc.facet_id == weakest.facet_id


def test_cold_start_uses_the_global_posterior() -> None:
    state = run([SwipeEvent(IDS[0], SwipeVerdict.DISLIKE)])
    assert state.facets.facets == ()
    recs, _ = C.recommend(state, 6, 0.2)
    assert all(r.facet_id is None for r in recs)
    sel, _ = C.select_next(state, InteractionMode.FEED, 3)
    assert all(it.facet_id is None for it in sel.items)
    assert C.profile(state).facets == ()


# ------------------------------------------------------------------------------- recommend


def test_recommendations_interleave_facets_and_explain_within_facet() -> None:
    state = bimodal([SetExplorationEvent(0.0)])
    recs, after = C.recommend(state, 10, 0.0)
    assert after.rng == state.rng  # no wildcards at exploration 0
    fs = state.facets
    for r in recs:
        f = fs.get(r.facet_id or "")
        assert f is not None
        assert set(r.because_item_ids) <= {IDS[m] for m in f.members}
        assert r.slot is SelectionSlot.EXPLOIT
    # Per facet, diversity 0 keeps that facet's own utility order.
    for f in fs.facets:
        mine = [CAT.index_of(r.item_id) for r in recs if r.facet_id == f.facet_id]
        u = f.posterior.utility()
        assert mine == sorted(mine, key=lambda r: -u[r])
    seq = [r.facet_id for r in recs]
    assert seq[0] != seq[1]  # interleaved, not blocked


@settings(max_examples=100, deadline=None)
@given(weights=st.lists(st.floats(0.0, 10.0), min_size=1, max_size=6), total=st.integers(0, 40))
# Second fixer pass (FLAKY-PROP-TEST): Hypothesis found this; its prefix error is 1.0256.
@example(weights=[1.0, 1.0, 1.0, 5.0, 5.0, 5.0], total=39)
def test_largest_remainder_and_round_robin(weights: list[float], total: int) -> None:
    w = np.asarray(weights)
    counts = largest_remainder(w, total)
    if w.sum() <= 0:
        assert counts == [0] * len(weights)
        return
    assert sum(counts) == total
    exact = w / w.sum() * total
    assert all(abs(c - e) < 1.0 for c, e in zip(counts, exact, strict=True))
    seq = smooth_round_robin(counts)
    assert Counter(seq) == {j: c for j, c in enumerate(counts) if c}
    # Smooth: every prefix stays close to its proportional share. Smooth weighted round-robin
    # does NOT guarantee one slot: [2, 2, 2, 11, 11, 11] reaches 1.0256 (pinned above). With
    # cur_j = c_j * t - total * have_j, every cur_j > -total and sum(cur) == 0, so the error is
    # < (active - 1) slots: < 1 for two facets. For more facets the test bounds it by 2; the
    # largest error found was 1.0833 (exhaustive search over up to 4 facets with total <= 40,
    # 300,000 random 5-6 facet cases).
    active = sum(1 for c in counts if c)
    bound = min(2.0, max(1.0, active - 1.0))
    for t in range(1, len(seq) + 1):
        have = Counter(seq[:t])
        for j, c in enumerate(counts):
            assert abs(have[j] - c * t / total) < bound


def test_profile_and_diagnostics() -> None:
    attrs = {i: {"material": "walnut"} for i in members(0)}
    strategy = MultiFacetStrategy(item_attributes=attrs)
    state = bimodal(strategy=strategy)
    prof = strategy.profile(state)
    assert prof.strategy == "multifacet"
    assert [f.facet_id for f in prof.facets] == ids(state)
    assert sum(f.weight for f in prof.facets) == pytest.approx(1.0)
    first, second = prof.facets
    assert first.label == "walnut · chair"
    assert second.label == "table"
    for f, model in zip(prof.facets, state.facets.facets, strict=True):
        assert set(f.representative_item_ids) <= {IDS[m] for m in model.members}
        assert 0.0 < f.confidence < 1.0
        assert f.supporting_interactions == 4
    diag = strategy.diagnostics(state)
    assert json.loads(json.dumps(diag)) == diag
    assert diag["facet_count"] == 2
    rows = diag["facets"]
    assert isinstance(rows, list)
    assert [r["id"] for r in rows] == ids(state)  # type: ignore[index]


def test_dislikes_are_shared_by_responsibility() -> None:
    """A dislike next to facet A lowers A's utility for it more than B's."""
    state = bimodal()
    near_a = members(0)[10]
    after = C.update(state, SwipeEvent(near_a, SwipeVerdict.DISLIKE))
    r = CAT.index_of(near_a)
    fa, fb = state.facets.facets
    ga, gb = after.facets.facets
    drop_a = float(fa.posterior.utility()[r] - ga.posterior.utility()[r])
    drop_b = float(fb.posterior.utility()[r] - gb.posterior.utility()[r])
    assert drop_a > 0.0
    assert drop_a > drop_b


# ------------------------------------------------------------------------------- persistence


def test_state_round_trip_and_params() -> None:
    strategy = MultiFacetStrategy(max_facets=3, birth_quantile=0.5)
    state = bimodal(strategy=strategy)
    data = json.loads(json.dumps(state.to_dict()))
    restored = registry.load_state(data, CAT)
    assert isinstance(restored, MultiFacetState)
    assert restored == state
    assert restored.params.max_facets == 3
    assert strategy.profile(restored) == strategy.profile(state)
    broken = json.loads(json.dumps(data))
    broken["payload"]["params"]["max_facets"] = "3"
    with pytest.raises(SerializationError):
        MultiFacetState.from_dict(broken, CAT)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"birth_quantile": 1.5},
        {"birth_quantile": True},
        {"merge_quantile": 0.5},  # below birth_quantile (0.75)
        {"merge_quantile": 1.5},
        {"min_like_share": 2.0},
        {"min_facet_mass": -1.0},
        {"cross_pair_prob": -0.1},
        {"responsibility_temp": 0.0},
        {"responsibility_temp": "x"},
        {"max_facets": 0},
        {"max_facets": 2.0},
        {"prior_var_w": 0.0},
    ],
)
def test_invalid_params(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 (messages vary per field)
        MultiFacetParams(**kwargs)


# ----------------------------------------------------------------- MLR-13 strict properties


def test_comparisons_go_to_the_facet_nearest_their_winner() -> None:
    """M14: a left/right answer is fitted by the facet whose centroid is closest to the winner."""
    a, b = members(0), members(3)
    win_b = PairEvent(b[6], members(1)[6], PairOutcome.LEFT)
    win_a = PairEvent(members(1)[7], a[7], PairOutcome.RIGHT)
    state = bimodal([win_b, win_a])
    fa, fb = state.facets.facets
    rows = lambda f: {(cp.winner, cp.loser) for cp in f.comparisons}  # noqa: E731
    assert (CAT.index_of(b[6]), CAT.index_of(members(1)[6])) in rows(fb)
    assert (CAT.index_of(b[6]), CAT.index_of(members(1)[6])) not in rows(fa)
    assert (CAT.index_of(a[7]), CAT.index_of(members(1)[7])) in rows(fa)
    assert (CAT.index_of(a[7]), CAT.index_of(members(1)[7])) not in rows(fb)
    assert fb.mass == pytest.approx(float(fb.member_weights.sum()) + 1.0)


def test_facet_weight_is_mass_times_confidence() -> None:
    """M8: equal mass, different confidence -> weight ratio equals the confidence ratio."""
    from types import SimpleNamespace  # noqa: PLC0415

    from tastegraph_ml.strategies.multi_facet import FacetSet  # noqa: PLC0415

    state = bimodal()
    post = state.facets.global_posterior
    f1 = SimpleNamespace(mass=3.0, confidence=0.6, muted=False, boost=1.0)
    f2 = SimpleNamespace(mass=3.0, confidence=0.2, muted=False, boost=1.0)
    fs = FacetSet(facets=(f1, f2), global_posterior=post, threshold=0.0)  # type: ignore[arg-type]
    assert fs.weights[0] / fs.weights[1] == pytest.approx(3.0)
    f3 = SimpleNamespace(mass=1.0, confidence=0.6, muted=False, boost=1.0)
    fs2 = FacetSet(facets=(f1, f3), global_posterior=post, threshold=0.0)  # type: ignore[arg-type]
    assert fs2.weights[0] / fs2.weights[1] == pytest.approx(3.0)
    zero = SimpleNamespace(mass=2.0, confidence=0.0, muted=False, boost=1.0)
    fs3 = FacetSet(facets=(zero, zero), global_posterior=post, threshold=0.0)  # type: ignore[arg-type]
    assert fs3.weights.tolist() == [0.5, 0.5]  # all-zero confidence: mass share


# ------------------------------------------------------------------ MLR-04 over-segmentation


def test_merge_uses_its_own_quantile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Centroids are merged above the ``merge_quantile`` cosine, not the birth threshold."""
    import tastegraph_ml.strategies.multi_facet as mf  # noqa: PLC0415

    seen: list[float] = []
    real = mf._merge

    def spy(groups: list[Any], threshold: float) -> list[Any]:
        seen.append(threshold)
        return real(groups, threshold)

    monkeypatch.setattr(mf, "_merge", spy)
    params = MultiFacetParams(merge_quantile=0.9)
    bimodal(strategy=MultiFacetStrategy(merge_quantile=0.9)).facets  # noqa: B018 (lazy)
    assert seen
    assert set(seen) == {birth_threshold(CAT, 0.9)}
    assert birth_threshold(CAT, 0.9) > birth_threshold(CAT, params.birth_quantile)


def _noisy_unimodal(rng: np.random.Generator, n: int, eps: float) -> list[InteractionEvent]:
    """Swipes on random items by a one-taste user (cluster 0) whose answers flip w.p. ``eps``."""
    out: list[InteractionEvent] = []
    for row in rng.choice(CAT.size, size=n, replace=False):
        like = (CAT.cluster_labels[row] == 0) != (rng.random() < eps)
        out.append(SwipeEvent(IDS[row], SwipeVerdict.LIKE if like else SwipeVerdict.DISLIKE))
    return out


def _facet_counts(strategy: MultiFacetStrategy, users: int = 200) -> list[int]:
    return [
        len(run(_noisy_unimodal(np.random.default_rng(seed), 40, 0.2), strategy).facets.facets)
        for seed in range(users)
    ]


def test_noisy_unimodal_user_is_not_over_segmented() -> None:
    """MLR-04: a unimodal user with 20% flipped answers (40 swipes, 200 seeded users).

    With the like-share prune on (``min_like_share = 0.5``) at most 5% of users exceed 2
    facets and the mean is below 1.5. At the served defaults (like share off, chosen on the
    tuning split) the mass threshold and the merge still remove over a facet per user on
    average compared with no prune and no merge, where every flipped like founds a facet.
    This 90-item toy catalog is denser in noise than the real one (see docs/eval/ANALYSIS.md).
    """
    shared = _facet_counts(MultiFacetStrategy(min_like_share=0.5))
    assert sum(c > 2 for c in shared) / len(shared) <= 0.05, Counter(shared)
    assert float(np.mean(shared)) < 1.5, Counter(shared)
    served = _facet_counts(MultiFacetStrategy())
    raw = _facet_counts(MultiFacetStrategy(min_facet_mass=0.0, merge_quantile=1.0))
    assert float(np.mean(raw)) > float(np.mean(served)) + 1.0, (Counter(raw), Counter(served))
