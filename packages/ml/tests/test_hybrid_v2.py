"""Hybrid v2 (Phase 3): ``bayes_bt`` ranks inside ``multifacet``'s facet regions.

Each property is checked against an independent reference computed from the sub-states, so
ranking by C's facet posterior instead of B's, ignoring the regions, mis-counting the slots,
scoring with the wrong posterior or routing selections to the wrong component fails a test.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tastegraph_ml import registry, score_parts
from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.errors import SerializationError
from tastegraph_ml.strategies.bayes_bt import (
    BayesBTStrategy,
    rank_single,
    recommend_candidates,
    recommendation_share,
)
from tastegraph_ml.strategies.hybrid import HybridParams, HybridState, HybridStrategy
from tastegraph_ml.strategies.multi_facet import MultiFacetStrategy, largest_remainder
from tastegraph_ml.types import (
    InteractionEvent,
    InteractionMode,
    MuteFacetEvent,
    SelectionSlot,
    SetExplorationEvent,
    SwipeEvent,
    SwipeVerdict,
)


def clustered(n_clusters: int = 5, per: int = 24, dim: int = 20, seed: int = 1) -> CatalogView:
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_clusters, dim))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    emb = np.vstack(
        [centres[c] + 0.25 * rng.standard_normal((per, dim)) for c in range(n_clusters)]
    )
    emb32 = (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float32)
    emb32 /= np.linalg.norm(emb32, axis=1, keepdims=True)
    labels = np.repeat(np.arange(n_clusters), per)
    centred = emb32 - emb32.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    reduced = np.ascontiguousarray((centred @ vt[:8].T).astype(np.float32))
    return CatalogView.from_arrays(
        item_ids=[f"h{i:03d}" for i in range(emb32.shape[0])],
        embeddings=emb32,
        reduced=reduced,
        umap_xy=rng.standard_normal((emb32.shape[0], 2)).astype(np.float32),
        cluster_labels=labels,
        medoid_indices=np.asarray([c * per for c in range(n_clusters)]),
        categories=["chair"] * emb32.shape[0],
        embedding_model="synthetic/hybrid-v2",
        embedding_model_version="v1",
        projection_version="p1",
    )


CAT = clustered()
IDS = CAT.item_ids
PER = 24


def member(cluster: int, k: int) -> str:
    return IDS[cluster * PER + k]


def two_tastes(extra: list[InteractionEvent] | None = None) -> list[InteractionEvent]:
    """Likes in clusters 0 and 2 (two facets), dislikes in cluster 4."""
    events: list[InteractionEvent] = []
    for k in range(4):
        events += [
            SwipeEvent(member(0, k), SwipeVerdict.LIKE),
            SwipeEvent(member(2, k), SwipeVerdict.LIKE),
        ]
    events += [SwipeEvent(member(4, k), SwipeVerdict.DISLIKE) for k in range(3)]
    return events + (extra or [])


def run(events: list[InteractionEvent], strategy: HybridStrategy | None = None) -> HybridState:
    strategy = strategy or HybridStrategy()
    state = strategy.init_state(CAT, 5)
    for ev in events:
        state = strategy.update(state, ev)
    return state


def regions(state: HybridState, candidates: np.ndarray) -> dict[int, list[int]]:
    cents = np.vstack([f.centroid for f in state.multifacet.facets.facets])
    owner = np.argmax(CAT.embeddings[candidates].astype(np.float64) @ cents.T, axis=1)
    return {j: [int(r) for r in candidates[owner == j]] for j in range(cents.shape[0])}


def exploit(recs: list) -> list:  # type: ignore[type-arg]
    return [r for r in recs if r.slot is SelectionSlot.EXPLOIT]


STATE = run(two_tastes())


def test_defaults_are_the_tuning_split_choice() -> None:
    assert HybridParams().facet_blend == 0.5
    assert HybridParams().facet_selection is True


def test_fixture_has_two_facets_whose_posteriors_disagree_with_b() -> None:
    fs = STATE.multifacet.facets
    assert len(fs.facets) == 2
    u_b = STATE.bayes.posterior.utility()
    cands = recommend_candidates(CAT, STATE.ledger, STATE.multifacet.evidence, True)
    reg = regions(STATE, cands)
    # precondition for the "ranks with B, not C" tests: inside some region, B's order and the
    # facet posterior's order differ in the top 5
    differs = False
    for j, f in enumerate(fs.facets):
        rows = np.asarray(reg[j])
        u_k = f.posterior.utility()
        top_b = list(rows[np.argsort(-u_b[rows], kind="stable")][:5])
        top_k = list(rows[np.argsort(-u_k[rows], kind="stable")][:5])
        differs |= top_b != top_k
    assert differs


def test_exploit_items_are_the_b_top_of_their_facet_region() -> None:
    # the blend is frozen into the state at init_state, so the state is built with blend 0
    strat = HybridStrategy(facet_blend=0.0)
    state = run(two_tastes(), strat)
    assert state.params.facet_blend == 0.0
    recs, _ = strat.recommend(state, 12, 0.0)  # diversity 0: pure relevance
    u_b = state.bayes.posterior.utility()
    cands = recommend_candidates(CAT, state.ledger, state.multifacet.evidence, True)
    reg = regions(state, cands)
    fs = state.multifacet.facets
    by_facet: dict[str, list[int]] = {}
    for r in exploit(recs):
        by_facet.setdefault(r.facet_id, []).append(CAT.index_of(r.item_id))
    assert set(by_facet) == {f.facet_id for f in fs.facets}
    for j, f in enumerate(fs.facets):
        got = by_facet[f.facet_id]
        rows = np.asarray(reg[j])
        want = [int(x) for x in rows[np.argsort(-u_b[rows], kind="stable")][: len(got)]]
        assert got == want  # in order: best B utility first, from this facet's region only


def test_slot_counts_follow_c_allocation_and_scores_are_b_probabilities() -> None:
    n = 20
    recs, _ = HybridStrategy().recommend(STATE, n, 0.3)
    fs = STATE.multifacet.facets
    share = recommendation_share(STATE.params.multifacet, STATE.ledger.exploration, False, 1.0)
    n_explore = round(n * share)
    counts = largest_remainder(fs.allocation, n - n_explore)
    assert len(recs) == n
    assert sum(r.slot is SelectionSlot.EXPLORE for r in recs) == n_explore
    for f, c in zip(fs.facets, counts, strict=True):
        assert sum(r.facet_id == f.facet_id for r in recs) == c
    post = STATE.bayes.posterior
    for r in recs:
        row = np.asarray([CAT.index_of(r.item_id)])
        assert r.score == pytest.approx(float(post.like_probability(row)[0]), abs=1e-12)
        parts = score_parts(r)
        assert parts is not None
        assert set(parts) == {"taste_match", "uncertainty"}
        assert sum(parts.values()) == pytest.approx(r.score, abs=1e-8)
        if r.slot is SelectionSlot.EXPLORE:
            assert r.facet_id is None
        else:
            assert r.because_item_ids


@pytest.mark.parametrize("blend", [0.0, 0.5])
def test_v2_is_not_c(blend: float) -> None:
    strat = HybridStrategy(facet_blend=blend)
    state = run(two_tastes(), strat)
    v2, _ = strat.recommend(state, 12, 0.0)
    c = MultiFacetStrategy().rank(state.multifacet, 12, 1.0, state.rng.generator())
    assert [r.item_id for r in exploit(v2)] != [r.item_id for r in exploit(c)]


def test_facet_blend_one_ranks_by_the_facet_posterior_in_region() -> None:
    strat = HybridStrategy(facet_blend=1.0)
    state = run(two_tastes(), strat)
    recs, _ = strat.recommend(state, 12, 0.0)
    cands = recommend_candidates(CAT, state.ledger, state.multifacet.evidence, True)
    reg = regions(state, cands)
    for j, f in enumerate(state.multifacet.facets.facets):
        got = [CAT.index_of(r.item_id) for r in exploit(recs) if r.facet_id == f.facet_id]
        rows = np.asarray(reg[j])
        u_k = f.posterior.utility()
        want = [int(x) for x in rows[np.argsort(-u_k[rows], kind="stable")][: len(got)]]
        assert got == want


@settings(max_examples=25, deadline=None)
@given(blend=st.floats(0.0, 1.0), diversity=st.floats(0.0, 1.0), n=st.integers(1, 30))
def test_every_exploit_item_lies_in_its_facets_region(
    blend: float, diversity: float, n: int
) -> None:
    strat = HybridStrategy(facet_blend=blend)
    state = run(two_tastes(), strat)
    recs, after = strat.recommend(state, n, diversity)
    assert len(recs) == n
    assert len({r.item_id for r in recs}) == n
    cands = recommend_candidates(CAT, state.ledger, state.multifacet.evidence, True)
    cand_set = {int(x) for x in cands}
    reg = regions(state, cands)
    ids = [f.facet_id for f in state.multifacet.facets.facets]
    for r in recs:
        row = CAT.index_of(r.item_id)
        assert row in cand_set  # never a seen item
        if r.slot is SelectionSlot.EXPLOIT:
            assert row in reg[ids.index(r.facet_id)]
    again, _ = strat.recommend(state, n, diversity)
    assert [r.item_id for r in again] == [r.item_id for r in recs]  # deterministic per state
    assert after.ledger is state.ledger


def test_muted_facet_gets_no_slots_and_lends_its_region_to_nobody() -> None:
    fid = STATE.multifacet.facets.facets[0].facet_id
    strat = HybridStrategy()
    muted = strat.update(STATE, MuteFacetEvent(fid))
    recs, _ = strat.recommend(muted, 20, 0.3)
    cands = recommend_candidates(CAT, muted.ledger, muted.multifacet.evidence, True)
    region0 = set(regions(muted, cands)[0])
    for r in exploit(recs):
        assert r.facet_id != fid
        assert CAT.index_of(r.item_id) not in region0
    assert len(recs) == min(20, cands.size)


@pytest.mark.parametrize("n", [20, 60, 100])
def test_muted_facet_list_is_never_short(n: int) -> None:
    """Review RV3-03: exploit slots the active regions cannot fill become wildcards."""
    fid = STATE.multifacet.facets.facets[0].facet_id
    strat = HybridStrategy()
    muted = strat.update(STATE, MuteFacetEvent(fid))
    recs, _ = strat.recommend(muted, n, 0.3)
    cands = recommend_candidates(CAT, muted.ledger, muted.multifacet.evidence, True)
    assert len(recs) == min(n, cands.size)
    assert len({r.item_id for r in recs}) == len(recs)
    region0 = set(regions(muted, cands)[0])
    for r in exploit(recs):
        assert r.facet_id != fid
        assert CAT.index_of(r.item_id) not in region0
    unmuted, _ = strat.recommend(STATE, n, 0.3)
    assert len(unmuted) == min(n, cands.size)


def test_all_muted_means_all_wildcards() -> None:
    strat = HybridStrategy()
    state = STATE
    for f in STATE.multifacet.facets.facets:
        state = strat.update(state, MuteFacetEvent(f.facet_id))
    recs, _ = strat.recommend(state, 10, 0.3)
    assert len(recs) == 10
    assert all(r.slot is SelectionSlot.EXPLORE for r in recs)


def test_likes_without_a_facet_fall_back_to_b() -> None:
    state = run([SwipeEvent(member(0, 0), SwipeVerdict.LIKE)])  # one like: no facet (mass 2)
    assert state.multifacet.evidence.positives
    assert not state.multifacet.facets.facets
    recs, after = HybridStrategy().recommend(state, 10, 0.3)
    p = state.params.bayes
    ref = rank_single(
        CAT,
        state.bayes.ledger,
        state.bayes.evidence,
        state.bayes.posterior,
        p,
        n=10,
        lam=0.7,
        share=recommendation_share(p, state.ledger.exploration, False, 1.0),
        gen=state.rng.generator(),
        facet_id=None,
    )
    assert [r.item_id for r in recs] == [r.item_id for r in ref]
    assert all(r.reasoning.startswith("[bayes_bt, no facet yet]") for r in recs)
    assert all(r.facet_id is None for r in recs)
    assert after.rng != state.rng or not any(r.slot is SelectionSlot.EXPLORE for r in recs)


@pytest.mark.parametrize(
    "mode", [InteractionMode.SWIPE, InteractionMode.GRID, InteractionMode.FEED]
)
def test_facet_selection_false_routes_to_b(mode: InteractionMode) -> None:
    strat = HybridStrategy(facet_selection=False)
    state = run(two_tastes(), strat)
    sel, after = strat.select_next(state, mode, 5)
    ref, ref_after = BayesBTStrategy().select_next(state.bayes, mode, 5)
    assert sel.item_ids == ref.item_ids
    assert after.rng == ref_after.rng
    assert all(it.facet_id is None for it in sel.items)
    tag = "[stage 3 - bayes_bt]" if mode is InteractionMode.GRID else "[bayes_bt]"
    assert all(it.reasoning.startswith(tag) for it in sel.items)
    assert strat.diagnostics(state)["routing"] == {
        "swipe": "bayes_bt",
        "pair": "bayes_bt",
        "grid": "bayes_bt",
        "feed": "bayes_bt",
        "recommend": "bayes_bt ranking in multifacet facet slots",
    }
    assert "from bayes_bt" in strat.profile(state).notes[1]


@pytest.mark.parametrize(
    "mode", [InteractionMode.SWIPE, InteractionMode.GRID, InteractionMode.FEED]
)
def test_facet_selection_true_routes_to_c(mode: InteractionMode) -> None:
    strat = HybridStrategy(facet_selection=True)
    state = run(two_tastes(), strat)
    sel, after = strat.select_next(state, mode, 5)
    ref, ref_after = MultiFacetStrategy().select_next(state.multifacet, mode, 5)
    assert sel.item_ids == ref.item_ids
    assert after.rng == ref_after.rng
    assert "from multifacet" in strat.profile(state).notes[1]


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), True, "0.5"])
def test_facet_blend_validation(bad: object) -> None:
    with pytest.raises(ValueError, match="facet_blend"):
        HybridParams(facet_blend=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="facet_selection"):
        HybridParams(facet_selection=1)  # type: ignore[arg-type]


def test_v2_params_persist_strictly() -> None:
    strat = HybridStrategy(facet_blend=0.25, facet_selection=False, multifacet={"facet_penalty": 1})
    state = run(two_tastes([SetExplorationEvent(0.3)]), strat)
    data = json.loads(json.dumps(state.to_dict()))
    assert data["schema_version"] == 3
    restored = registry.load_state(data, CAT)
    assert isinstance(restored, HybridState)
    assert restored.params.facet_blend == 0.25
    assert restored.params.facet_selection is False
    assert restored.params.multifacet.facet_penalty == 1.0
    for key, value in (("facet_blend", "x"), ("facet_blend", 2.0), ("facet_selection", 0)):
        broken = json.loads(json.dumps(data))
        broken["payload"]["params"][key] = value
        with pytest.raises(SerializationError):
            registry.load_state(broken, CAT)
    broken = json.loads(json.dumps(data))
    del broken["payload"]["params"]["facet_blend"]
    with pytest.raises(SerializationError):
        registry.load_state(broken, CAT)
    old = json.loads(json.dumps(data))
    old["schema_version"] = 2
    with pytest.raises(SerializationError):
        registry.load_state(old, CAT)
