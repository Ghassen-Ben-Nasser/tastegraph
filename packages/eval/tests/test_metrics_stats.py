from __future__ import annotations

import math

import numpy as np
import pytest

from tastegraph_eval.metrics import (
    calibration,
    catalog_coverage,
    dcg_at_k,
    facet_precision_matrix,
    facet_recovery,
    interactions_to_threshold,
    intra_list_distance,
    linear_cka,
    mean_utility_at_k,
    ndcg_at_k,
    pairwise_accuracy,
    precision_at_k,
)
from tastegraph_eval.stats import bootstrap_mean, paired_comparison


def test_ndcg_hand_computed() -> None:
    gains = np.array([3.0, 0.0, 1.0])
    # DCG = 1/log2(2) + 3/log2(3); IDCG = 3 + 1/log2(3)
    expected = (1.0 + 3.0 / math.log2(3)) / (3.0 + 1.0 / math.log2(3))
    assert ndcg_at_k([2, 0], gains, 2) == pytest.approx(expected)
    assert ndcg_at_k([0, 2], gains, 2) == pytest.approx(1.0)
    assert dcg_at_k([], gains, 2) == 0.0
    assert ndcg_at_k([1], np.zeros(3), 2) == 0.0
    # Ideal restricted to available items: only item 2 is still available.
    avail = np.array([False, True, True])
    assert ndcg_at_k([2], gains, 2, available=avail) == pytest.approx(1.0)


def test_precision_utility_ild_coverage() -> None:
    rel = np.array([True, False, True, False])
    assert precision_at_k([0, 1, 2], rel, 3) == pytest.approx(2 / 3)
    assert precision_at_k([0], rel, 4) == pytest.approx(0.25)  # padded with misses
    u = np.array([1.0, 2.0, 3.0, 4.0])
    assert mean_utility_at_k([3, 2], u, 2) == pytest.approx(3.5)
    assert math.isnan(mean_utility_at_k([], u, 2))
    emb = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    # pairs: (0,1)=1, (0,2)=0, (1,2)=1 -> mean 2/3
    assert intra_list_distance([0, 1, 2], emb, 3) == pytest.approx(2 / 3)
    assert intra_list_distance([0], emb, 3) == 0.0
    assert catalog_coverage([[0, 1], [1, 2]], 4) == pytest.approx(0.75)
    assert catalog_coverage([], 0) == 0.0


def test_pairwise_accuracy() -> None:
    u = np.array([3.0, 2.0, 1.0, 0.0])
    pairs = np.array([[0, 1], [1, 2], [2, 3], [0, 3]])
    assert pairwise_accuracy([0, 1, 2, 3], u, pairs, 4) == pytest.approx(1.0)
    assert pairwise_accuracy([3, 2, 1, 0], u, pairs, 4) == pytest.approx(0.0)
    # only item 0 ranked; others tie below -> (0,1) ok, (1,2) tie, (2,3) tie, (0,3) ok
    assert pairwise_accuracy([0], u, pairs, 1) == pytest.approx((1 + 0.5 + 0.5 + 1) / 4)
    assert math.isnan(pairwise_accuracy([0], u, np.zeros((0, 2), np.int64), 1))


def test_hungarian_facet_recovery() -> None:
    m0 = np.array([True, True, False, False])
    m1 = np.array([False, False, True, True])
    prec = facet_precision_matrix([[0, 1], [2, 0]], [m0, m1], n=2)
    np.testing.assert_allclose(prec, [[1.0, 0.0], [0.5, 0.5]])
    # Greedy-by-row would also work here; the next matrix needs the optimal assignment.
    p = np.array([[0.9, 0.8], [0.6, 0.1]])
    r = facet_recovery(p, theta=0.5)
    assert {(f, m) for f, m, _ in r.assignment} == {(0, 1), (1, 0)}
    assert r.recovered_fraction == pytest.approx(1.0)
    assert r.mean_matched_precision == pytest.approx(0.7)
    one = facet_recovery(np.array([[0.9, 0.7]]), theta=0.5)  # a single-facet strategy
    assert one.recovered_fraction == pytest.approx(0.5)
    assert one.mean_matched_precision == pytest.approx(0.45)
    assert facet_recovery(np.zeros((0, 2)), 0.5).recovered_fraction == 0.0
    with pytest.raises(ValueError, match="at least one mode"):
        facet_recovery(np.zeros((1, 0)), 0.5)


def test_threshold_and_calibration() -> None:
    assert interactions_to_threshold([5, 10, 20], [0.1, 0.6, 0.9], 0.6) == 10
    assert interactions_to_threshold([5, 10], [0.1, 0.2], 0.6) is None
    cal = calibration([0.1, 0.9], [False, True], bins=10)
    assert cal["ece"] == pytest.approx(0.1)
    assert cal["n"] == 2
    assert len(cal["bins"]) == 2
    perfect = calibration([1.0, 1.0], [True, True], bins=5)
    assert perfect["ece"] == pytest.approx(0.0)
    assert calibration([], [], bins=5) == {"n": 0, "ece": None, "bins": []}


def test_linear_cka() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((50, 4))
    q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    assert linear_cka(x, x @ q) == pytest.approx(1.0)  # invariant to rotation
    assert linear_cka(x, 3.0 * x) == pytest.approx(1.0)  # and isotropic scale
    assert 0.0 <= linear_cka(x, rng.standard_normal((50, 3))) < 0.5
    assert linear_cka(np.ones((5, 2)), x[:5]) == 0.0


def test_bootstrap() -> None:
    const = bootstrap_mean([2.0] * 10, 200, seed=1)
    assert (const.mean, const.ci_low, const.ci_high, const.n) == (2.0, 2.0, 2.0, 10)
    est = bootstrap_mean([1.0, 2.0, 3.0, float("nan")], 2000, seed=1)
    assert est.n == 3
    assert est.mean == pytest.approx(2.0)
    assert est.ci_low is not None
    assert est.ci_high is not None
    assert 1.0 <= est.ci_low < 2.0 < est.ci_high <= 3.0
    assert bootstrap_mean([1.0, 2.0, 3.0], 2000, seed=1) == est  # deterministic
    assert bootstrap_mean([], 10, 0).to_dict() == {
        "mean": None,
        "ci_low": None,
        "ci_high": None,
        "n": 0,
    }
    assert bootstrap_mean([5.0], 10, 0).ci_low == 5.0
    big = bootstrap_mean(list(np.linspace(0, 1, 101)), 10000, seed=3)
    assert big.ci_low == pytest.approx(0.5 - 1.96 * 0.0293, abs=0.01)


def test_paired_comparison() -> None:
    rng = np.random.default_rng(0)
    b = rng.random(40)
    a = b + 0.1 + 0.01 * rng.standard_normal(40)
    pe = paired_comparison(a.tolist(), b.tolist(), 2000, seed=0)
    assert pe.diff.mean == pytest.approx(0.1, abs=0.01)
    assert pe.diff.ci_low is not None
    assert pe.diff.ci_low > 0
    assert pe.wilcoxon_p is not None
    assert pe.wilcoxon_p < 1e-6
    assert pe.wins == 40
    assert pe.losses == 0
    same = paired_comparison([1.0, 2.0], [1.0, 2.0], 100, 0)
    assert same.wilcoxon_p == 1.0
    assert same.ties == 2
    assert paired_comparison([1.0], [0.0], 100, 0).wilcoxon_p is None
    d = paired_comparison([1.0, float("nan"), 3.0], [0.0, 1.0, 1.0], 100, 0).to_dict()
    assert d["n"] == 2
    assert d["wins"] == 2
    with pytest.raises(ValueError, match="same length"):
        paired_comparison([1.0], [1.0, 2.0], 10, 0)
