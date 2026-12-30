"""Laplace / EIG / Thompson math shared by ``bayes_bt``, ``multifacet`` and ``hybrid``."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.optimize import minimize
from scipy.special import expit

from tastegraph_ml.strategies._posterior import (
    Posterior,
    binary_entropy_bits,
    expected_information_gain,
    feature_space,
    fit_laplace,
    prior_precision,
)
from tastegraph_ml.testing import synthetic_catalog

CATALOG = synthetic_catalog(n=60, dim=16, reduced_dim=5, seed=3)


@st.composite
def problems(draw: st.DrawFn, max_d: int = 4) -> tuple[np.ndarray, ...]:
    """Random small weighted logistic / BT problems (unary rows end in 1, pairwise in 0)."""
    d = draw(st.integers(1, max_d))
    n = draw(st.integers(0, 14))
    seed = draw(st.integers(0, 2**32 - 1))
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d + 1)) * draw(st.sampled_from([0.3, 1.0, 3.0]))
    x[:, d] = rng.integers(0, 2, n)  # unary (1) or pairwise (0)
    y = rng.integers(0, 2, n).astype(np.float64)
    c = rng.choice([0.25, 0.5, 1.0, 1.5], n)
    prior = prior_precision(d, draw(st.sampled_from([0.5, 4.0, 25.0])), 1.0, 1e-6)
    return x, y, c, prior


def objective(theta: np.ndarray, x: np.ndarray, y: np.ndarray, c: np.ndarray, prior: np.ndarray):
    a = x @ theta
    return 0.5 * float(np.sum(prior * theta**2)) + float(np.sum(c * (np.logaddexp(0.0, a) - y * a)))


@settings(max_examples=150, deadline=None)
@given(problem=problems())
def test_newton_converges_to_the_brute_force_optimum(problem: tuple[np.ndarray, ...]) -> None:
    """Enough Newton steps reach a tiny gradient and the optimum a quasi-Newton solver finds."""
    x, y, c, prior = problem
    fit = fit_laplace(x, y, c, prior, max_steps=50, tol=1e-12)
    assert fit.grad_norm < 1e-7
    ref = minimize(objective, np.zeros(prior.size), args=(x, y, c, prior), method="BFGS", tol=1e-12)
    assert np.allclose(fit.theta, ref.x, atol=1e-4)
    assert objective(fit.theta, x, y, c, prior) <= ref.fun + 1e-10


@settings(max_examples=150, deadline=None)
@given(problem=problems(max_d=6))
def test_hessian_is_the_exact_curvature_and_covariance_is_psd(
    problem: tuple[np.ndarray, ...],
) -> None:
    """L L^T equals the analytic Hessian at the MAP; H^{-1} is symmetric PSD and <= prior cov."""
    x, y, c, prior = problem
    fit = fit_laplace(x, y, c, prior, max_steps=50, tol=1e-12)
    p = expit(x @ fit.theta)
    h = np.diag(prior) + (x.T * (c * p * (1 - p))) @ x
    assert np.allclose(fit.chol @ fit.chol.T, h, rtol=1e-10, atol=1e-10)
    post = Posterior(fit=fit, space=feature_space(CATALOG), prior=prior)
    cov = post.covariance
    assert np.allclose(cov, cov.T)
    eig = np.linalg.eigvalsh(cov)
    assert eig.min() > 0.0
    # The posterior is never wider than the prior in any direction: Lambda0^{-1} - H^{-1} >= 0.
    assert np.linalg.eigvalsh(np.diag(1.0 / prior) - cov).min() > -1e-9


def test_default_five_steps_converge_on_typical_sessions() -> None:
    """ADR-0004's 5-step cap: 40 well-mixed rows at d = 64 converge to |g| < 1e-6."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(20):
        d = 64
        x = rng.standard_normal((40, d + 1)) / math.sqrt(d)
        x[:, d] = (np.arange(40) % 2).astype(float)
        w = rng.standard_normal(d + 1) * 2.0
        y = (rng.random(40) < expit(x @ w)).astype(float)
        fit = fit_laplace(x, y, np.ones(40), prior_precision(d, 4.0, 1.0, 1e-6))
        assert fit.steps <= 5
        worst = max(worst, fit.grad_norm)
    assert worst < 1e-6


def test_separable_data_and_backtracking_stay_finite() -> None:
    """Perfectly separable rows with a weak prior: the fit is finite and decreases f."""
    x = np.array([[5.0, 1.0], [-5.0, 1.0], [6.0, 1.0], [-7.0, 1.0]])
    y = np.array([1.0, 0.0, 1.0, 0.0])
    prior = prior_precision(1, 1e6, 1e6, 1e-6)
    fit = fit_laplace(x, y, np.ones(4), prior, max_steps=5)
    assert np.all(np.isfinite(fit.theta))
    assert np.all(np.isfinite(fit.chol))
    assert objective(fit.theta, x, y, np.ones(4), prior) < objective(
        np.zeros(2), x, y, np.ones(4), prior
    )


def test_no_rows_is_the_prior() -> None:
    prior = prior_precision(3, 4.0, 2.0, 0.0)
    fit = fit_laplace(np.zeros((0, 4)), np.zeros(0), np.zeros(0), prior)
    assert np.array_equal(fit.theta, np.zeros(4))
    assert np.allclose(fit.chol @ fit.chol.T, np.diag([0.25, 0.25, 0.25, 0.5]))
    assert fit.steps == 0
    assert fit.n_rows == 0
    assert fit.evidence == 0.0


def test_feature_space_is_centered_with_unit_rms_norm() -> None:
    space = feature_space(CATALOG)
    assert space is feature_space(CATALOG)  # cached per view
    assert np.allclose(space.z.mean(axis=0), 0.0, atol=1e-12)
    assert math.isclose(float(np.mean(np.sum(space.z**2, axis=1))), 1.0, rel_tol=1e-9)
    assert space.dim == 5
    assert space.z32.dtype == np.float32
    assert not space.z.flags.writeable


def test_constant_reduced_coordinates_do_not_divide_by_zero() -> None:
    cat = synthetic_catalog(n=6, dim=4, reduced_dim=2)
    flat = type(cat).from_arrays(
        item_ids=cat.item_ids,
        embeddings=cat.embeddings,
        reduced=np.ones((6, 2), dtype=np.float32),
        umap_xy=cat.umap_xy,
        cluster_labels=cat.cluster_labels,
        medoid_indices=cat.medoid_indices,
        categories=cat.categories,
        embedding_model="m",
        embedding_model_version="v",
        projection_version="p",
    )
    space = feature_space(flat)
    assert space.scale == 1.0
    assert np.array_equal(space.z, np.zeros((6, 2)))


# ------------------------------------------------------------------------------------- EIG


def mc_information_gain(mean: float, sd: float, n: int = 400_000, seed: int = 0) -> float:
    f = np.random.default_rng(seed).normal(mean, sd, n)
    p = expit(f)
    return float(binary_entropy_bits(np.array([p.mean()]))[0] - binary_entropy_bits(p).mean())


@pytest.mark.parametrize(
    ("mean", "sd"), [(0.0, 0.5), (0.0, 3.0), (1.5, 1.0), (-2.0, 4.0), (3.5, 2.0)]
)
def test_eig_matches_monte_carlo(mean: float, sd: float) -> None:
    """The default 32-node rule is within 2e-3 bits of a 400k-sample Monte Carlo estimate."""
    got = float(expected_information_gain(np.array([mean]), np.array([sd * sd]))[0])
    assert got == pytest.approx(mc_information_gain(mean, sd), abs=2e-3)


@settings(max_examples=200, deadline=None)
@given(
    mean=st.floats(-8.0, 8.0),
    var=st.floats(0.0, 50.0),
    nodes=st.sampled_from([2, 8, 16, 32]),
)
def test_eig_is_a_valid_mutual_information(mean: float, var: float, nodes: int) -> None:
    """0 <= I <= 1 bit, and I = 0 with no posterior uncertainty."""
    got = float(expected_information_gain(np.array([mean]), np.array([var]), nodes)[0])
    assert 0.0 <= got <= 1.0
    zero = float(expected_information_gain(np.array([mean]), np.array([0.0]), nodes)[0])
    assert zero == pytest.approx(0.0, abs=1e-12)


@settings(max_examples=150, deadline=None)
@given(var_lo=st.floats(0.01, 20.0), extra=st.floats(0.05, 20.0), mean=st.floats(0.0, 3.0))
def test_eig_is_larger_for_more_uncertain_and_less_predictable_pairs(
    var_lo: float, extra: float, mean: float
) -> None:
    """At m = 0 more variance means more information; at fixed variance |m| reduces it."""
    eig = expected_information_gain(
        np.array([0.0, 0.0, mean + 0.5]), np.array([var_lo, var_lo + extra, var_lo])
    )
    assert eig[1] > eig[0]
    if mean + 0.5 > 0:
        assert eig[2] < eig[0]


def test_binary_entropy_edges() -> None:
    h = binary_entropy_bits(np.array([0.0, 0.5, 1.0, 0.25]))
    assert h[0] == 0.0
    assert h[2] == 0.0
    assert h[1] == pytest.approx(1.0)
    assert h[3] == pytest.approx(-(0.25 * math.log2(0.25) + 0.75 * math.log2(0.75)))


# ---------------------------------------------------------------------- posterior helpers


def fitted(seed: int = 0) -> Posterior:
    space = feature_space(CATALOG)
    rng = np.random.default_rng(seed)
    rows = rng.choice(CATALOG.size, 12, replace=False)
    x = np.hstack([space.z[rows], np.ones((12, 1))])
    y = (np.arange(12) % 2).astype(float)
    prior = prior_precision(space.dim, 4.0, 1.0, 1e-6)
    fit = fit_laplace(x, y, np.ones(12), prior, max_steps=30)
    return Posterior(fit=fit, space=space, prior=prior)


def test_pair_eig_matrix_matches_the_scalar_formula() -> None:
    post = fitted()
    rows = np.array([3, 7, 11, 20], dtype=np.int64)
    eig, mean, var = post.pair_eig(rows)
    assert np.array_equal(np.diag(eig), np.zeros(4))
    assert np.allclose(eig, eig.T)
    z = post.space.z
    for a in range(4):
        for b in range(4):
            if a == b:
                continue
            dz = z[rows[a]] - z[rows[b]]
            assert mean[a, b] == pytest.approx(float(dz @ post.w))
            assert var[a, b] == pytest.approx(float(dz @ post.w_covariance @ dz))
            want = expected_information_gain(np.array([mean[a, b]]), np.array([var[a, b]]))[0]
            assert eig[a, b] == pytest.approx(float(want))


def test_predictive_helpers() -> None:
    post = fitted(1)
    rows = np.arange(CATALOG.size, dtype=np.int64)
    p = post.like_probability(rows)
    assert np.all((p > 0.0) & (p < 1.0))
    s2 = post.unary_var(rows)
    xs = np.hstack([post.space.z, np.ones((CATALOG.size, 1))])
    assert np.allclose(s2, np.einsum("ij,jk,ik->i", xs, post.covariance, xs))
    z = post.space.z
    assert np.allclose(post.utility_var(), np.einsum("ij,jk,ik->i", z, post.w_covariance, z))
    assert post.unary_var(rows[:0]).size == 0
    m = post.space.z @ post.w + post.b
    # Moderation shrinks toward 1/2 but never flips the side.
    assert np.all(np.sign(p - 0.5) == np.sign(expit(m) - 0.5))
    assert np.all(np.abs(p - 0.5) <= np.abs(expit(m) - 0.5) + 1e-12)
    k = post.fit.theta.size
    assert post.logdet_covariance() == pytest.approx(np.linalg.slogdet(post.covariance)[1])
    assert post.entropy_nats() == pytest.approx(
        0.5 * k * math.log(2 * math.pi * math.e) + 0.5 * post.logdet_covariance()
    )
    assert 0.0 < post.facet_confidence() < 1.0


def test_thompson_draws_are_deterministic_and_have_the_posterior_covariance() -> None:
    post = fitted(2)
    a = post.draw(np.random.default_rng(5), 1.0)
    b = post.draw(np.random.default_rng(5), 1.0)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, post.draw(np.random.default_rng(6), 1.0))
    assert np.array_equal(post.draw(np.random.default_rng(5), 0.0), post.fit.theta)
    gen = np.random.default_rng(9)
    draws = np.stack([post.draw(gen, 1.5) for _ in range(40_000)])
    assert np.allclose(draws.mean(axis=0), post.fit.theta, atol=0.05)
    emp = np.cov(draws.T)
    scale = 2.25 * float(np.abs(post.covariance).max())
    assert np.allclose(emp, 2.25 * post.covariance, atol=0.05 * scale)


def test_zero_mean_has_zero_confidence() -> None:
    space = feature_space(CATALOG)
    prior = prior_precision(space.dim, 4.0, 1.0, 1e-6)
    fit = fit_laplace(np.zeros((0, space.dim + 1)), np.zeros(0), np.zeros(0), prior)
    post = Posterior(fit=fit, space=space, prior=prior)
    assert post.facet_confidence() == 0.0


# ----------------------------------------------------------------- MLR-13 strict properties


def test_like_probability_is_the_mackay_moderated_sigmoid() -> None:
    """M7: P(like) = sigma(m / sqrt(1 + pi s^2 / 8)), strictly shrunk where s^2 > 0, m != 0."""
    post = fitted(1)
    rows = np.arange(CATALOG.size, dtype=np.int64)
    p = post.like_probability(rows)
    m = post.space.z @ post.w + post.b
    s2 = post.unary_var(rows)
    assert np.allclose(p, expit(m / np.sqrt(1.0 + math.pi * s2 / 8.0)), rtol=0, atol=1e-12)
    strict = (s2 > 1e-9) & (np.abs(m) > 1e-9)
    assert strict.any()
    assert np.all(np.abs(p[strict] - 0.5) < np.abs(expit(m[strict]) - 0.5))


def test_newton_backtracks_when_the_full_step_would_increase_the_objective() -> None:
    """M13: a problem whose 5th full Newton step overshoots; the damped iterates never go up."""
    x = np.array(
        [
            [0.4, 0.2, -1.0, 1.0],
            [0.1, 0.4, -0.6, 0.0],
            [-0.2, 0.1, 1.2, 1.0],
            [-1.4, 0.7, -0.3, 1.0],
            [-0.1, 0.6, 0.3, 0.0],
            [0.8, 0.1, -0.2, 1.0],
        ]
    )
    y = np.array([0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    c = np.array([1.0, 5.0, 0.25, 0.25, 5.0, 0.25])
    prior = prior_precision(3, 1e6, 1e6, 1e-6)
    # The undamped iteration: f goes up at step 5 (2.53 -> 6.72).
    from scipy.linalg import cho_solve, cholesky  # noqa: PLC0415

    theta = np.zeros(4)
    full = [objective(theta, x, y, c, prior)]
    for _ in range(5):
        a = x @ theta
        p = expit(a)
        g = prior * theta + x.T @ (c * (p - y))
        h = np.diag(prior) + (x.T * (c * p * (1 - p))) @ x
        theta = theta - cho_solve((cholesky(h, lower=True), True), g)
        full.append(objective(theta, x, y, c, prior))
    assert full[5] > full[4]
    damped = [
        objective(fit_laplace(x, y, c, prior, max_steps=k).theta, x, y, c, prior) for k in range(9)
    ]
    assert all(b <= a + 1e-12 for a, b in itertools.pairwise(damped))
    assert damped[5] < full[5]


def test_facet_confidence_matches_the_explicit_quadratic_form() -> None:
    """MLR-07: the triangular-solve form equals 1 - u^T Sigma_w u / sigma_w^2 and is repeatable."""
    for seed in range(4):
        post = fitted(seed)
        u = post.w / np.linalg.norm(post.w)
        ref = 1.0 - float(u @ post.w_covariance @ u) * float(post.prior[0])
        assert post.facet_confidence() == pytest.approx(ref, rel=0, abs=1e-12)
        again = Posterior(fit=post.fit, space=post.space, prior=post.prior)
        assert again.facet_confidence() == post.facet_confidence()
