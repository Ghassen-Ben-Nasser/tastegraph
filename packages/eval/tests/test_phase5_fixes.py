"""Phase 5 regression tests for the ml-eval review findings (docs/review/findings.md).

Every new metric is checked against a hand-computed example; the reference rankings are also
checked against a brute-force average over every within-tier order.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from tastegraph_eval import __main__ as cli
from tastegraph_eval.bundle import (
    EvalBundle,
    mixed_hybrid,
    mixed_hybrid_weight,
    synthetic_bundle,
)
from tastegraph_eval.config import ConfigError, ResponseConfig, ScheduleConfig, parse_config
from tastegraph_eval.metrics import (
    category_adjusted_precision_at_k,
    category_codes,
    category_means,
    expected_tiered_ndcg_precision,
    expected_tiered_values,
    ndcg_at_k,
)
from tastegraph_eval.report import render_markdown
from tastegraph_eval.runner import evaluate, like_rate_checks
from tastegraph_eval.session import (
    MeasureConfig,
    _pair_answer,
    _swipe_answer,
    _top_category_share,
    liked_category_score,
    run_session,
    simulate,
)
from tastegraph_eval.users import UserFactory
from tastegraph_ml import registry
from tastegraph_ml.defaults import DEFAULT_DIVERSITY
from tastegraph_ml.types import PairOutcome, Scored, SwipeVerdict

# --------------------------------------------------------- P4-ML-02: hand-computed metrics


def test_category_codes_follow_sorted_names() -> None:
    assert category_codes(["b", "a", "b", "c"]).tolist() == [1, 0, 1, 2]


def test_category_means_by_hand() -> None:
    codes = np.array([0, 0, 1, 1, 1])
    values = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    assert category_means(codes, values).tolist() == pytest.approx([0.5, 2 / 3])
    avail = np.array([True, False, True, True, True])
    assert category_means(codes, values, avail).tolist() == pytest.approx([1.0, 2 / 3])
    # A category with no available item has mean 0 (not NaN).
    none = np.array([False, False, True, True, True])
    assert category_means(codes, values, none).tolist() == pytest.approx([0.0, 2 / 3])


def test_category_adjusted_precision_by_hand() -> None:
    codes = np.array([0, 0, 1, 1])
    rel = np.array([True, False, True, False])  # q = [0.5, 0.5]
    # Two relevant picks: ((1 - .5) + (1 - .5)) / 2.
    assert category_adjusted_precision_at_k([0, 2], rel, codes, 2) == pytest.approx(0.5)
    # One irrelevant pick, one missing slot: (0 - .5) / 2.
    assert category_adjusted_precision_at_k([1], rel, codes, 2) == pytest.approx(-0.25)
    assert category_adjusted_precision_at_k([], rel, codes, 2) == 0.0
    # Category-blind but category-matched random picks average 0 lift.
    lifts = [category_adjusted_precision_at_k([r], rel, codes, 1) for r in range(4)]
    assert sum(lifts) == pytest.approx(0.0)
    # q over available items only: with row 1 seen, category 0's q is 1, so row 0 lifts 0.
    avail = np.array([True, False, True, True])
    assert category_adjusted_precision_at_k([0], rel, codes, 1, avail) == pytest.approx(0.0)


def test_expected_tiered_values_by_hand() -> None:
    score = np.array([2.0, 1.0, 1.0, 0.0])
    values = np.array([1.0, 0.0, 1.0, 0.0])
    avail = np.ones(4, dtype=np.bool_)
    assert expected_tiered_values(score, values, avail, 3).tolist() == pytest.approx(
        [1.0, 0.5, 0.5]
    )
    assert expected_tiered_values(score, values, avail, 10).size == 4
    assert expected_tiered_values(score, values, np.zeros(4, dtype=np.bool_), 3).size == 0


def test_expected_tiered_ndcg_precision_by_hand() -> None:
    score = np.array([2.0, 1.0, 1.0, 0.0])
    gains = np.array([3.0, 0.0, 1.0, 0.0])
    rel = gains > 0
    avail = np.ones(4, dtype=np.bool_)
    nd, pr = expected_tiered_ndcg_precision(
        score_gain=score, score_rel=score, gains=gains, relevant=rel, available=avail, k=2
    )
    # Slot values: 3, then the tie {0, 1} -> 0.5. Ideal: 3, 1.
    want = (3 + 0.5 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert nd == pytest.approx(want)
    assert pr == pytest.approx((1 + 0.5) / 2)


def _brute_force(
    score: np.ndarray, gains: np.ndarray, avail: np.ndarray, k: int
) -> tuple[float, float]:
    """Average NDCG@k / P@k over every order that respects the score tiers."""
    rows = np.flatnonzero(avail)
    tiers = sorted({float(score[r]) for r in rows}, reverse=True)
    groups = [[int(r) for r in rows if score[r] == t] for t in tiers]
    nds: list[float] = []
    prs: list[float] = []
    for perm in itertools.product(*(itertools.permutations(g) for g in groups)):
        ranking = [r for g in perm for r in g]
        nds.append(ndcg_at_k(ranking, gains, k, available=avail))
        prs.append(sum(bool(gains[r] > 0) for r in ranking[:k]) / k)
    return float(np.mean(nds)), float(np.mean(prs))


@pytest.mark.parametrize("seed", range(6))
def test_tiered_expectation_equals_the_brute_force_average(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = 7
    score = rng.integers(0, 3, size=n).astype(np.float64)
    gains = np.asarray(rng.choice([0.0, 1.0, 2.0, 3.0], size=n), dtype=np.float64)
    avail = rng.random(n) > 0.2
    if not avail.any():
        avail[0] = True
    nd, pr = expected_tiered_ndcg_precision(
        score_gain=score, score_rel=score, gains=gains, relevant=gains > 0, available=avail, k=3
    )
    bnd, bpr = _brute_force(score, gains, avail, 3)
    assert nd == pytest.approx(bnd)
    assert pr == pytest.approx(bpr)


def test_answers_map_to_positive_and_negative_categories() -> None:
    assert _swipe_answer(SwipeVerdict.LIKE, 4) == ([4], [])
    assert _swipe_answer(SwipeVerdict.DISLIKE, 4) == ([], [4])
    assert _swipe_answer(SwipeVerdict.SKIP, 4) == ([], [])
    assert _pair_answer(PairOutcome.LEFT, 1, 2) == ([1], [])
    assert _pair_answer(PairOutcome.RIGHT, 1, 2) == ([2], [])
    assert _pair_answer(PairOutcome.BOTH, 1, 2) == ([1, 2], [])
    assert _pair_answer(PairOutcome.NEITHER, 1, 2) == ([], [1, 2])


def test_liked_category_score_by_hand() -> None:
    score = liked_category_score(np.array([2.0, 0.0, 1.0, 0.0]), np.array([0.0, 3.0, 0.0, 0.0]))
    assert score.tolist() == pytest.approx([2.0, -0.003, 1.0, 0.0])
    # Ranking: category 0, then 2, then the unanswered 3, then the disliked 1.
    assert np.argsort(-score, kind="stable").tolist() == [0, 2, 3, 1]


def test_liked_category_reference_by_hand() -> None:
    """Two categories; the user liked category 1 once: it is ranked first."""
    codes = np.array([0, 0, 1, 1])
    gains = np.array([0.0, 0.0, 3.0, 0.0])
    score = liked_category_score(np.array([0.0, 1.0]), np.array([0.0, 0.0]))[codes]
    nd, pr = expected_tiered_ndcg_precision(
        score_gain=score,
        score_rel=score,
        gains=gains,
        relevant=gains > 0,
        available=np.ones(4, dtype=np.bool_),
        k=1,
    )
    assert (nd, pr) == pytest.approx((0.5, 0.5))  # half the time the relevant item is first


def test_top_category_share_by_hand() -> None:
    codes = np.array([0, 0, 1, 1, 2])
    rel = np.array([True, True, True, False, False])
    assert _top_category_share(codes, rel) == pytest.approx(2 / 3)
    assert math.isnan(_top_category_share(codes, np.zeros(5, dtype=np.bool_)))


# -------------------------------------------- COR-04 / P4-ML-06: served diversity measured


class _Spy:
    """Delegates to a registered strategy and records every ``recommend`` diversity."""

    def __init__(self, name: str) -> None:
        self.inner = registry.create(name)
        self.diversities: list[float] = []

    @property
    def name(self) -> str:
        return str(self.inner.name)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self.inner, attr)

    def recommend(self, state: Any, n: int, diversity: float) -> tuple[list[Scored], Any]:
        self.diversities.append(diversity)
        return self.inner.recommend(state, n, diversity)


def _one_session(bundle: EvalBundle, measure: MeasureConfig) -> tuple[_Spy, Any]:
    from tastegraph_eval.config import UsersConfig  # noqa: PLC0415

    users = UsersConfig(g1_min_support=10, g1_min_relevant=10, dense_kmeans_k=8)
    factory = UserFactory(bundle, users, ResponseConfig(), space="hybrid")
    user = factory.make("g2_heldout", "unimodal", 0)
    spy = _Spy("bayes_bt")
    res = run_session(
        spy,
        bundle.catalog_view("hybrid"),
        user,
        0,
        schedule=ScheduleConfig(swipes=3, pairs=3, grids=1, feed=1, budgets=(4, 8)),
        responses=ResponseConfig(),
        measure=measure,
        eval_space=bundle.heldout,
    )
    return spy, res


def test_checkpoints_measure_at_the_served_diversity(bundle: EvalBundle) -> None:
    """Review COR-04: every checkpoint list was ``recommend(state, n, 0.0)``."""
    spy, res = _one_session(bundle, MeasureConfig(facet_pool=60, heldout_pairs=10))
    assert MeasureConfig().diversity == DEFAULT_DIVERSITY == 0.3
    # Two checkpoints x (served 0.3 + secondary 0), then the facet / pairwise list at 0.
    assert spy.diversities == [0.3, 0.0, 0.3, 0.0, 0.0]
    for key in ("ndcg@24", "ndcg@24|div=0", "ild@24", "ild@24|div=0", "precision@10|div=0"):
        assert len(res.curve[key]) == 2, key


def test_session_counts_every_answer_by_category(bundle: EvalBundle) -> None:
    from tastegraph_eval.config import UsersConfig  # noqa: PLC0415

    users = UsersConfig(g1_min_support=10, g1_min_relevant=10, dense_kmeans_k=8)
    user = UserFactory(bundle, users, ResponseConfig()).make("g2_heldout", "unimodal", 1)
    sess = simulate(
        registry.create("bayes_bt"),
        bundle.catalog_view("hybrid"),
        user,
        0,
        schedule=ScheduleConfig(swipes=6, pairs=6, grids=2, feed=6, budgets=(20,)),
        responses=ResponseConfig(),
        measure=MeasureConfig(),
        eval_space=bundle.heldout,
    )
    c = sess.counts
    positive = (
        c["swipe_like"]
        + c["pair_left"]
        + c["pair_right"]
        + 2 * c["pair_both"]
        + c["grid_picked"]
        + c["feed_like"]
        + c["feed_save"]
    )
    negative = c["swipe_dislike"] + 2 * c["pair_neither"] + c["feed_dislike"]
    assert positive > 0
    assert negative > 0
    assert sess.cat_pos.sum() == positive
    assert sess.cat_neg.sum() == negative


def test_category_reference_curves_are_recorded(bundle: EvalBundle) -> None:
    _, res = _one_session(bundle, MeasureConfig(facet_pool=60, heldout_pairs=10))
    for name in ("category_oracle", "liked_category"):
        for metric in ("ndcg@10", "ndcg@24", "precision@10", "precision@24"):
            assert len(res.curve[f"{name}:{metric}"]) == 2
    assert len(res.curve["catadj_precision@10"]) == 2
    # The oracle is the best category-only ranking for P@K (rearrangement), so it is at least
    # the liked-category ranking at every checkpoint.
    for o, liked in zip(
        res.curve["category_oracle:precision@10"],
        res.curve["liked_category:precision@10"],
        strict=True,
    ):
        assert o >= liked - 1e-12
    assert 0.0 < res.final["relevant_top_category_share"] <= 1.0
    _, off = _one_session(
        bundle, MeasureConfig(facet_pool=60, heldout_pairs=10, category_reference=False)
    )
    assert "category_oracle:ndcg@24" not in off.curve


# --------------------------------------- P4-ML-01 / P4-ML-07: budgets, comparisons, gates


def _cfg(**over: Any) -> Any:
    data: dict[str, Any] = {
        "name": "p5",
        "preliminary": True,
        "bootstrap_resamples": 100,
        "heldout_pairs": 20,
        "facet_pool": 80,
        "workers": 1,
        "cka_sample": 150,
        "charts": False,
        "compare_against": ["random", "popularity", "rocchio_mmr", "bayes_bt"],
        "headline_budget": 5,
        "like_rate_bands": {"g2_heldout": [0.0, 1.0]},
        "bundle": {"source": "synthetic", "synthetic_n": 400, "synthetic_seed": 2},
        "schedule": {"swipes": 3, "pairs": 2, "grids": 0, "feed": 4, "budgets": [3, 5, 9]},
        "users": {
            "users_per_type": 3,
            "replicates": 1,
            "g1_min_support": 8,
            "g1_min_relevant": 8,
            "dense_kmeans_k": 6,
            "families": ["g2_heldout"],
            "types": {"g2_heldout": ["unimodal", "multimodal"]},
        },
        "runs": [
            {
                "name": "main",
                "strategies": ["random", "rocchio_mmr", "bayes_bt"],
                "headline": True,
            },
            {
                "name": "abl",
                "reference": "main",
                "exploration": 0.9,
                "strategies": ["bayes_bt"],
            },
        ],
        "gates": [
            {
                "name": "B vs random",
                "strategy": "bayes_bt",
                "baseline": "random",
                "metric": "ndcg@24",
            }
        ],
    }
    data.update(over)
    return parse_config(data)


@pytest.fixture(scope="module")
def p5_report() -> dict[str, Any]:
    return evaluate(_cfg(), command="pytest", workers=1)


def _rows(report: dict[str, Any], **match: Any) -> list[dict[str, Any]]:
    return [c for c in report["comparisons"] if all(c.get(k) == v for k, v in match.items())]


def test_cells_are_read_at_the_headline_budget(p5_report: dict[str, Any]) -> None:
    cell = next(
        c
        for c in p5_report["cells"]
        if (c["run"], c["strategy"], c["user_type"]) == ("main", "bayes_bt", "all")
    )
    assert cell["metrics_budget"] == 5
    point = next(p for p in cell["curves"]["ndcg@24"] if p["budget"] == 5)
    assert cell["metrics"]["ndcg@24"]["mean"] == pytest.approx(point["mean"])


def test_pooled_comparisons_cover_every_budget_and_per_type_only_the_headline(
    p5_report: dict[str, Any],
) -> None:
    pooled = _rows(
        p5_report,
        run="main",
        strategy="rocchio_mmr",
        baseline="bayes_bt",
        metric="ndcg@24",
        user_type="all",
    )
    assert sorted(c["budget"] for c in pooled) == [3, 5, 9]
    typed = _rows(p5_report, run="main", user_type="unimodal")
    assert typed
    assert {c["budget"] for c in typed} == {5}
    # Headline-budget rows come first, so a budget-blind lookup finds the headline row.
    first = next(c for c in p5_report["comparisons"] if c["user_type"] == "all")
    assert first["budget"] == 5


def test_every_comparison_and_ablation_has_a_cluster_ci(p5_report: dict[str, Any]) -> None:
    """Review P4-ML-07: per-type rows had user-level CIs only."""
    typed = _rows(p5_report, run="main", user_type="multimodal")
    assert typed
    assert all("cluster_ci_low" in c and "n_groups" in c for c in typed)
    abl = [a for a in p5_report["ablations"] if a["user_type"] == "unimodal"]
    assert abl
    assert all("cluster_ci_low" in a and a["budget"] == 5 for a in abl)


def test_gates_read_the_headline_budget(p5_report: dict[str, Any]) -> None:
    gate = p5_report["gates"][0]
    key = {
        "run": "main",
        "strategy": "bayes_bt",
        "baseline": "random",
        "metric": "ndcg@24",
        "user_type": "all",
    }
    at_head = _rows(p5_report, **key, budget=5)[0]
    at_last = _rows(p5_report, **key, budget=9)[0]
    assert at_head["mean"] != pytest.approx(at_last["mean"])  # the check can tell them apart
    assert gate["observed"]["mean"] == pytest.approx(at_head["mean"])


def test_category_reference_comparisons_are_paired_on_the_same_sessions(
    p5_report: dict[str, Any],
) -> None:
    rows = _rows(
        p5_report,
        run="main",
        strategy="bayes_bt",
        baseline="liked_category",
        metric="ndcg@24",
        user_type="all",
        budget=5,
    )
    assert len(rows) == 1
    cell = next(
        c
        for c in p5_report["cells"]
        if (c["run"], c["strategy"], c["user_type"]) == ("main", "bayes_bt", "all")
    )
    # One replicate: the paired mean equals the difference of the cell means.
    want = cell["metrics"]["ndcg@24"]["mean"] - cell["metrics"]["liked_category:ndcg@24"]["mean"]
    assert rows[0]["mean"] == pytest.approx(want)
    oracle = _rows(p5_report, run="main", baseline="category_oracle", metric="precision@10")
    assert oracle


def test_like_rate_checks_are_reported(p5_report: dict[str, Any]) -> None:
    checks = p5_report["like_rate_checks"]
    assert checks
    assert all(c["status"] == "pass" for c in checks)  # band [0, 1]


def test_like_rate_check_statuses_by_hand() -> None:
    cfg = _cfg(like_rate_bands={"g2_heldout": [0.2, 0.4]})
    users: Sequence[dict[str, Any]] = [
        {
            "run": "main",
            "family": "g2_heldout",
            "user_type": "a",
            "realized_swipe_like_rate_mean": 0.3,
        },
        {
            "run": "main",
            "family": "g2_heldout",
            "user_type": "b",
            "realized_swipe_like_rate_mean": 0.5,
        },
        {
            "run": "main",
            "family": "g2_heldout",
            "user_type": "c",
            "realized_swipe_like_rate_mean": None,
        },
        {
            "run": "main",
            "family": "g1_attributes",
            "user_type": "a",
            "realized_swipe_like_rate_mean": 0.9,
        },
    ]
    assert [c["status"] for c in like_rate_checks(cfg, users)] == ["pass", "fail", "skipped"]


def test_report_renders_the_new_sections(p5_report: dict[str, Any]) -> None:
    md = render_markdown(p5_report)
    assert "Learning curve of the paired differences" in md
    assert "| ndcg@24 | g2_heldout | rocchio_mmr | bayes_bt |" in md
    assert "## Category references" in md
    assert "## Diversity: served (0.3) vs secondary" in md
    assert "Like-rate calibration" in md
    assert "headline budget (5 interactions)" in md
    # Category references never appear as a head-to-head strategy.
    h2h = md.split("## Head-to-head paired differences", 1)[1].split("\n## ", 1)[0]
    assert "liked_category" not in h2h
    assert "category_oracle" not in h2h


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"headline_budget": 4}, "headline_budget"),
        ({"comparison_budgets": [4]}, "comparison_budgets"),
        ({"measure_diversity": 1.5}, "diversity"),
        ({"secondary_diversity": [0.3]}, "secondary_diversity"),
        ({"like_rate_bands": {"g9": [0.1, 0.2]}}, "unknown family"),
        ({"like_rate_bands": {"g2_heldout": [0.5, 0.2]}}, "low, high"),
        ({"like_rate_bands": {"g2_heldout": 0.5}}, "low, high"),
        ({"like_rate_bands": {"g2_heldout": ["x", 1]}}, "low, high"),
    ],
)
def test_measurement_config_is_validated(over: dict[str, Any], match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        _cfg(**over)


def test_comparison_grid_always_includes_the_headline() -> None:
    cfg = _cfg(comparison_budgets=[3])
    assert cfg.comparison_grid == (3, 5)
    assert _cfg().comparison_grid == (3, 5, 9)
    assert _cfg(headline_budget=None).headline == 9


# --------------------------------------------------------------- P3-INT-06: fresh salt


def test_evaluation_salt_draws_new_evaluation_users_only(bundle: EvalBundle) -> None:
    from tastegraph_eval.config import UsersConfig  # noqa: PLC0415

    def seed(split: str, salt: int) -> int:
        users = UsersConfig(
            split=split,
            evaluation_salt=salt,
            g1_min_support=10,
            g1_min_relevant=10,
            dense_kmeans_k=8,
        )
        f = UserFactory(bundle, users, ResponseConfig())
        return f.make("g2_heldout", "unimodal", 0).seed

    assert seed("evaluation", 0) != seed("evaluation", 7)
    assert seed("evaluation", 7) != seed("evaluation", 8)
    assert seed("tuning", 0) == seed("tuning", 7)
    with pytest.raises(ConfigError, match="evaluation_salt"):
        _cfg(users={"evaluation_salt": -1})


# ---------------------------------------------------- P4-ML-04: re-mixed hybrid weights


def test_mixed_hybrid_weight_parses_names() -> None:
    assert mixed_hybrid_weight("hybrid_w0.25") == 0.25
    assert mixed_hybrid_weight("hybrid_w1") == 1.0
    assert mixed_hybrid_weight("hybrid_w0") == 0.0
    assert mixed_hybrid_weight("hybrid") is None
    assert mixed_hybrid_weight("hybrid_w2") is None
    assert mixed_hybrid_weight("siglip2") is None


def test_mixed_hybrid_by_hand() -> None:
    s = np.array([[1.0, 0.0]])
    d = np.array([[0.0, 1.0]])
    # [sqrt(.25) * (1, 0); sqrt(.75) * (0, 1)] has norm 1 already.
    out = mixed_hybrid(s, d, 0.25)
    assert out[0].tolist() == pytest.approx([0.5, 0.0, 0.0, math.sqrt(0.75)])
    assert out.dtype == np.float32


def test_a_remixed_view_is_built_from_the_bundle_parts(bundle: EvalBundle) -> None:
    view = bundle.catalog_view("hybrid_w0.75")
    want = mixed_hybrid(bundle.embeddings["siglip2"], bundle.embeddings["dinov2"], 0.75)
    assert np.array_equal(view.embeddings, want)
    assert view.embeddings.shape[1] == (
        bundle.embeddings["siglip2"].shape[1] + bundle.embeddings["dinov2"].shape[1]
    )
    assert np.array_equal(view.cluster_labels, bundle.space_geometry("hybrid")[0])
    assert "hybrid_w0.75" in view.projection_version
    assert bundle.space_embeddings("hybrid_w0.75") is bundle.space_embeddings("hybrid_w0.75")


def test_a_remixed_run_evaluates() -> None:
    rep = evaluate(
        _cfg(
            runs=[{"name": "main", "space": "hybrid_w0.25", "strategies": ["bayes_bt"]}],
            gates=[],
            compare_against=["random", "popularity"],
        ),
        command="pytest",
        workers=1,
    )
    assert rep["n_errors"] == 0
    assert {c["space"] for c in rep["cells"]} == {"hybrid_w0.25"}


def test_the_served_hybrid_is_the_half_mix_when_built_that_way() -> None:
    b = synthetic_bundle(120, seed=4)
    half = mixed_hybrid(b.embeddings["siglip2"], b.embeddings["dinov2"], 0.5)
    emb = {**b.embeddings, "hybrid": half}
    mixed = EvalBundle(
        ids=b.ids,
        embeddings=emb,
        cluster=b.cluster,
        attributes=b.attributes,
        manifest=b.manifest,
        extras=b.extras,
    )
    assert np.allclose(mixed.catalog_view("hybrid_w0.5").embeddings, mixed.embeddings["hybrid"])


def test_a_remixed_view_uses_the_served_hybrid_geometry() -> None:
    b = synthetic_bundle(120, seed=4)
    n = len(b.ids)
    hybrid_clusters = np.arange(n, dtype=np.int64) % 5
    siglip_clusters = np.arange(n, dtype=np.int64) % 3
    per_space = EvalBundle(
        ids=b.ids,
        embeddings=b.embeddings,
        cluster=b.cluster,
        attributes=b.attributes,
        manifest=b.manifest,
        extras={**b.extras, "cluster_hybrid": hybrid_clusters, "cluster_siglip2": siglip_clusters},
    )
    view = per_space.catalog_view("hybrid_w0.25")
    assert np.array_equal(view.cluster_labels, hybrid_clusters)


# --------------------------------------------------------- P4-ML-09: no dirty result runs


@pytest.mark.parametrize(
    ("preliminary", "dirty", "allow", "refuse"),
    [
        (False, True, False, True),
        (False, True, True, False),
        (False, False, False, False),
        (False, None, False, False),
        (True, True, False, False),
    ],
)
def test_refuse_dirty_truth_table(
    preliminary: bool, dirty: bool | None, allow: bool, refuse: bool
) -> None:
    assert cli.refuse_dirty(preliminary=preliminary, dirty=dirty, allow=allow) is refuse


def test_the_cli_refuses_a_result_run_on_a_dirty_tree(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from tastegraph_eval import runner  # noqa: PLC0415

    cfg = tmp_path / "c.toml"
    cfg.write_text(
        'name = "r"\npreliminary = false\n[bundle]\nsource = "synthetic"\n'
        '[[runs]]\nname = "main"\nstrategies = ["random"]\n'
    )
    monkeypatch.setattr(runner, "git_dirty", lambda repo=None: True)
    code = cli.main(["run", "--config", str(cfg), "--out", str(tmp_path / "o"), "--quiet"])
    assert code == 2
    assert "dirty working tree" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()
