from __future__ import annotations

import numpy as np

from tastegraph_eval.bundle import EvalBundle
from tastegraph_eval.config import ResponseConfig, ScheduleConfig, UsersConfig
from tastegraph_eval.session import MeasureConfig, run_session, stage_of
from tastegraph_eval.users import UserFactory
from tastegraph_ml import registry
from tastegraph_ml.types import InteractionMode


def test_stage_of_matches_product_schedule() -> None:
    s = ScheduleConfig(swipes=2, pairs=2, grids=1, feed=1, budgets=(6,))
    modes = [stage_of(t, s) for t in range(7)]
    assert modes == [
        InteractionMode.SWIPE,
        InteractionMode.SWIPE,
        InteractionMode.PAIR,
        InteractionMode.PAIR,
        InteractionMode.GRID,
        InteractionMode.FEED,
        InteractionMode.FEED,
    ]


def test_session_deterministic_and_counts(bundle: EvalBundle, users_cfg: UsersConfig) -> None:
    f = UserFactory(bundle, users_cfg, ResponseConfig())
    user = f.make("g2_heldout", "multimodal", 0)
    view = bundle.catalog_view("hybrid")
    sched = ScheduleConfig(swipes=3, pairs=3, grids=2, feed=2, budgets=(5, 10))
    kw = {
        "schedule": sched,
        "responses": ResponseConfig(),
        "measure": MeasureConfig(facet_pool=60, heldout_pairs=20),
        "eval_space": bundle.heldout,
    }
    a = run_session(registry.create("rocchio_mmr"), view, user, 0, **kw)  # type: ignore[arg-type]
    b = run_session(registry.create("rocchio_mmr"), view, user, 0, **kw)  # type: ignore[arg-type]
    assert a.curve == b.curve
    assert a.final == b.final
    assert a.counts == b.counts
    assert a.budgets == [5, 10]
    assert a.counts["interactions"] == 10
    assert sum(v for k, v in a.counts.items() if k.startswith("swipe_")) == 3
    assert sum(v for k, v in a.counts.items() if k.startswith("pair_")) == 3
    assert a.counts["grid_shown"] == 18
    assert len(a.latency_ms["select_next:grid"]) == 2
    assert len(a.final_rec_rows) == 24
    assert 0.0 <= a.final["facet_matched_precision"] <= 1.0
    assert a.final["n_profile_facets"] == 1


def test_exhausted_catalog_stops_early() -> None:
    from tastegraph_eval.bundle import synthetic_bundle  # noqa: PLC0415

    small = synthetic_bundle(16, seed=0, n_clusters=4)
    cfg = UsersConfig(g1_min_support=1, g1_min_relevant=1, dense_kmeans_k=4)
    user = UserFactory(small, cfg, ResponseConfig()).make("g3_inspace", "unimodal", 0)
    sched = ScheduleConfig(swipes=20, pairs=0, grids=0, feed=0, budgets=(5, 20))
    res = run_session(
        registry.create("random"),
        small.catalog_view("hybrid"),
        user,
        0,
        schedule=sched,
        responses=ResponseConfig(),
        measure=MeasureConfig(facet_pool=16, heldout_pairs=5),
        eval_space=small.heldout,
        exploration=0.5,
    )
    assert res.counts["interactions"] == 16  # ran out of items
    assert res.budgets == [5, 20]
    assert np.isfinite(res.final["swipe_like_rate"]) or res.counts.get("swipe_skip", 0) == 16
