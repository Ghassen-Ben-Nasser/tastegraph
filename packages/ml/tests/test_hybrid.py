"""Hybrid (``hybrid``, v2): routing to coverage / B / C, edit isolation, persistence."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from tastegraph_ml import registry
from tastegraph_ml.errors import SerializationError
from tastegraph_ml.strategies.bayes_bt import BayesBTStrategy
from tastegraph_ml.strategies.hybrid import HybridParams, HybridState, HybridStrategy
from tastegraph_ml.strategies.multi_facet import MultiFacetStrategy
from tastegraph_ml.strategies.rocchio_mmr import RocchioMMRStrategy
from tastegraph_ml.testing import synthetic_catalog
from tastegraph_ml.types import (
    BoostFacetEvent,
    InteractionEvent,
    InteractionMode,
    MuteFacetEvent,
    SelectionSlot,
    SetExplorationEvent,
    SwipeEvent,
    SwipeVerdict,
)

CATALOG = synthetic_catalog(n=48, dim=16, reduced_dim=6, seed=4)
IDS = CATALOG.item_ids
H = HybridStrategy()
B = BayesBTStrategy()
C = MultiFacetStrategy()


def run(events: list[InteractionEvent], strategy: HybridStrategy = H) -> HybridState:
    state = strategy.init_state(CATALOG, 2)
    for ev in events:
        state = strategy.update(state, ev)
    return state


WARM: list[InteractionEvent] = [
    SwipeEvent(IDS[i], SwipeVerdict.LIKE if i % 3 else SwipeVerdict.DISLIKE) for i in range(9)
]


def test_stage_one_is_coverage() -> None:
    state = run([])
    assert state.stage.startswith("1")
    for mode in (InteractionMode.SWIPE, InteractionMode.PAIR, InteractionMode.GRID):
        sel, _ = H.select_next(state, mode, 2)
        assert {it.slot for it in sel.items} == {SelectionSlot.COVERAGE}
        assert all("[stage 1 coverage" in it.reasoning for it in sel.items)
        assert sel.strategy == "hybrid"


def test_pairs_come_from_bayes_bt_and_carry_no_facet() -> None:
    state = run(WARM)
    assert state.stage.startswith("2")
    sel, after = H.select_next(state, InteractionMode.PAIR, 2)
    ref, ref_after = B.select_next(state.bayes, InteractionMode.PAIR, 2)
    assert sel.item_ids == ref.item_ids
    assert after.rng == ref_after.rng
    for it, r in zip(sel.items, ref.items, strict=True):
        assert it.reasoning == f"[stage 2 - bayes_bt] {r.reasoning}"
        assert it.slot is SelectionSlot.UNCERTAINTY
        assert it.facet_id is None
        assert it.score == r.score


@pytest.mark.parametrize(
    "mode", [InteractionMode.SWIPE, InteractionMode.GRID, InteractionMode.FEED]
)
def test_swipe_grid_feed_come_from_multifacet(mode: InteractionMode) -> None:
    state = run(WARM)
    sel, after = H.select_next(state, mode, 5)
    ref, ref_after = C.select_next(state.multifacet, mode, 5)
    assert sel.item_ids == ref.item_ids
    assert [it.facet_id for it in sel.items] == [it.facet_id for it in ref.items]
    assert after.rng == ref_after.rng
    tag = "[stage 3 - multifacet]" if mode is InteractionMode.GRID else "[multifacet]"
    assert all(it.reasoning.startswith(tag) for it in sel.items)


def test_recommend_routes_rocchio_before_the_first_like_then_v2() -> None:
    cold = run([SwipeEvent(IDS[0], SwipeVerdict.DISLIKE)])
    recs, after = H.recommend(cold, 6, 0.3)
    ref, _ = RocchioMMRStrategy().recommend(cold.rocchio, 6, 0.3)
    assert [r.item_id for r in recs] == [r.item_id for r in ref]
    assert after is cold
    assert all(r.reasoning.startswith("[rocchio_mmr, no likes yet]") for r in recs)
    assert all(r.facet_id is None for r in recs)
    warm = run(WARM)
    recs, _ = H.recommend(warm, 8, 0.3)
    post = warm.bayes.posterior
    for r in recs:  # v2 scores are bayes_bt's P(like), whatever the slot
        row = np.asarray([CATALOG.index_of(r.item_id)])
        assert r.score == pytest.approx(float(post.like_probability(row)[0]), abs=1e-12)
    assert {r.facet_id for r in recs if r.slot is SelectionSlot.EXPLOIT} <= {
        f.facet_id for f in warm.multifacet.facets.facets
    }


def test_profile_is_multifacet_labelled_hybrid() -> None:
    state = run(WARM)
    prof = H.profile(state)
    ref = C.profile(state.multifacet)
    assert prof.strategy == "hybrid"
    assert prof.facets == ref.facets
    assert prof.notes[0].startswith("hybrid v2:")
    assert prof.notes[2:] == ref.notes


def test_facet_edits_reach_multifacet_only() -> None:
    state = run(WARM)
    fid = state.multifacet.facets.facets[0].facet_id
    muted = H.update(state, MuteFacetEvent(fid))
    assert H.profile(muted).facets[0].muted
    # B / Rocchio's own facet "f0" is not a hybrid facet: editing it changes nothing anywhere.
    f0 = H.update(H.update(state, MuteFacetEvent("f0")), BoostFacetEvent("f0", 4.0))
    assert H.profile(f0) == H.profile(state)
    assert (
        H.select_next(f0, InteractionMode.PAIR, 2)[0]
        == H.select_next(state, InteractionMode.PAIR, 2)[0]
    )
    cold = H.update(run([SwipeEvent(IDS[0], SwipeVerdict.DISLIKE)]), MuteFacetEvent("f0"))
    plain = run([SwipeEvent(IDS[0], SwipeVerdict.DISLIKE)])
    assert [r.item_id for r in H.recommend(cold, 6, 0.3)[0]] == [
        r.item_id for r in H.recommend(plain, 6, 0.3)[0]
    ]


def test_diagnostics() -> None:
    state = run([*WARM, SetExplorationEvent(0.2)])
    diag = H.diagnostics(state)
    assert json.loads(json.dumps(diag)) == diag
    assert diag["routing"] == {
        "swipe": "multifacet",
        "pair": "bayes_bt",
        "grid": "multifacet",
        "feed": "multifacet",
        "recommend": "bayes_bt ranking in multifacet facet slots"
        if state.multifacet.facets.facets
        else "bayes_bt",
    }
    assert diag["facet_blend"] == 0.5
    assert isinstance(diag["bayes"], dict)
    assert diag["bayes"]["exploration"] == 0.2
    assert isinstance(diag["multifacet"], dict)
    assert "model" not in diag["multifacet"]
    cold = H.diagnostics(run([]))
    assert isinstance(cold["routing"], dict)
    assert cold["routing"]["recommend"] == "rocchio_mmr"
    assert cold["stage"] == "1 coverage"


def test_sub_parameters_are_frozen_and_persisted() -> None:
    custom = HybridStrategy(
        bayes={"prior_var_w": 9.0}, multifacet={"max_facets": 2}, rocchio={"gamma": 0.5}
    )
    state = run(WARM, custom)
    data = json.loads(json.dumps(state.to_dict()))
    restored = registry.load_state(data, CATALOG)
    assert isinstance(restored, HybridState)
    assert restored == state
    assert restored.params.bayes.prior_var_w == 9.0
    assert restored.params.multifacet.max_facets == 2
    assert restored.params.rocchio.gamma == 0.5
    assert np.array_equal(restored.bayes.posterior.fit.theta, state.bayes.posterior.fit.theta)
    for mutate in (
        lambda d: d["payload"]["params"].pop("rocchio"),
        lambda d: d["payload"]["params"]["bayes"].update(prior_var_w=None),
        lambda d: d["payload"].update(params=[]),
    ):
        broken = json.loads(json.dumps(data))
        mutate(broken)
        with pytest.raises(SerializationError):
            HybridState.from_dict(broken, CATALOG)
    assert HybridParams.from_dict(HybridParams().to_dict()) == HybridParams()


def test_sub_states_share_seed_and_rng() -> None:
    state = run(WARM)
    for sub in (state.bayes, state.multifacet, state.rocchio):
        assert sub.seed == state.seed
        assert sub.rng == state.rng
    moved = replace(state, rng=state.rng.from_seed(99))
    assert moved.bayes.rng == moved.rng
