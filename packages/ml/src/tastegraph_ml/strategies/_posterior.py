r"""Laplace-approximate Bayesian logistic / Bradley-Terry posterior (ADR-0004), shared by
``bayes_bt``, ``multifacet`` and ``hybrid``. Not part of the public API.

Feature space
=============

Model B runs in the PCA coordinates of the catalog (``CatalogView.reduced``, ``d`` columns, the
pipeline's PCA-``d``). They are **centered and globally rescaled** once per catalog,

.. math::

    z_i = (r_i - \bar r) / s, \qquad
    s = \sqrt{\tfrac1N \textstyle\sum_i \lVert r_i - \bar r\rVert^2},

so that an average item has ``||z|| = 1``. The rescaling is one scalar (not a whitening), so the
isotropic prior below is a prior on the utility function with covariance ``sigma_w^2 Z Z^T``
(a linear kernel in PCA space): the dominant PCA directions carry most of the prior utility
variance, and ``sigma_w^2`` reads directly as the prior variance of an average item's utility.

Likelihood and prior
====================

Parameters ``theta = [w; b]`` (``w in R^d``, bias ``b``). Each observation row is
``(x, y, c)`` with weight ``c > 0``:

* unary (like / dislike): ``x = [z_i; 1]``, ``p(y=1) = sigma(w^T z_i + b)``; ``b`` is the
  learned "neutral anchor" (the like threshold);
* pairwise (Bradley & Terry 1952, logistic link): ``x = [z_win - z_lose; 0]``, ``y = 1``,
  ``p = sigma(w^T (z_win - z_lose))`` (the bias cancels).

The negative log posterior is

.. math::

    f(\theta) = \tfrac12 \theta^\top \Lambda_0 \theta
                + \sum_i c_i \big[\operatorname{softplus}(x_i^\top\theta)
                - y_i\, x_i^\top\theta\big],
    \qquad \Lambda_0 = \operatorname{diag}(\sigma_w^{-2} I_d, \sigma_b^{-2}) + \varepsilon I.

It is strictly convex. :func:`fit_laplace` runs Newton/IRLS steps from ``theta = 0``,

.. math::

    g = \Lambda_0\theta - X^\top (c \odot (y - p)), \qquad
    H = \Lambda_0 + X^\top \operatorname{diag}(c\,p(1-p)) X, \qquad
    \theta \leftarrow \theta - t\, H^{-1} g,

with Armijo backtracking on ``t`` (halving), at most ``max_steps`` steps and a gradient-norm
tolerance. Once the predicted decrease ``g^T H^{-1} g / 2`` is below the float resolution of
``f`` (relative 1e-12), objective comparisons are rounding noise, so the full Newton step is
taken without a line search (Newton is locally quadratically convergent there).

The Laplace posterior (MacKay 1992) is ``q(theta) = N(theta_hat, H^{-1})`` with ``H``
evaluated at the returned mean; ``H = L L^T`` (Cholesky) is the only factorization kept.

Uses of the posterior
=====================

* **Predictive** (MacKay's probit approximation): with ``m = theta_hat^T x`` and
  ``s^2 = x^T H^{-1} x``, ``p(y=1 | x) ~= sigma(kappa(s^2) m)`` with
  ``kappa = (1 + pi s^2 / 8)^{-1/2}``.
* **Thompson draws** (Thompson 1933; Russo et al. 2018): ``theta~ = theta_hat + tau L^{-T} eps``,
  ``eps ~ N(0, I)``, so ``Cov(theta~) = tau^2 H^{-1}``; ``tau`` is the exploration temperature.
* **Expected information gain of a query** (BALD, Houlsby et al. 2011): for a binary answer
  ``y`` to a query with feature ``x``, the mutual information between ``y`` and ``theta`` is

  .. math::

      I(y; \theta) = h\big(\mathbb E_q[\sigma(f)]\big) - \mathbb E_q\big[h(\sigma(f))\big],
      \qquad f = x^\top\theta \sim \mathcal N(m, s^2),

  with ``h`` the binary entropy in bits. Both expectations are one-dimensional, and
  :func:`expected_information_gain` evaluates them with the **same** ``J``-node Gauss-Hermite
  rule. Because the rule's weights are positive and sum to one and ``h`` is concave, the
  computed value is a Jensen gap and therefore ``>= 0`` (up to float round-off, which is clipped
  at 0). This is the "BALD" form; we evaluate it by quadrature rather than with Houlsby et
  al.'s closed-form probit approximation, which is not guaranteed non-negative. For a pair
  query ``x = [z_a - z_b; 0]``. With ``m = 0`` the gain increases with ``s^2`` (most uncertain
  pair), and for fixed ``s^2`` it decreases with ``|m|`` (predictable pair).

References:
    Bradley, R. A. & Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The
    method of paired comparisons. *Biometrika* 39(3/4), 324-345.
    MacKay, D. J. C. (1992). The evidence framework applied to classification networks.
    *Neural Computation* 4(5), 720-736.
    Houlsby, N., Huszar, F., Ghahramani, Z. & Lengyel, M. (2011). Bayesian active learning for
    classification and preference learning. arXiv:1112.5745.
    Thompson, W. R. (1933). On the likelihood that one unknown probability exceeds another in
    view of the evidence of two samples. *Biometrika* 25(3/4), 285-294.
    Russo, D., Van Roy, B., Kazerouni, A., Osband, I. & Wen, Z. (2018). A tutorial on Thompson
    sampling. *Foundations and Trends in Machine Learning* 11(1), 1-96.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.special import expit

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.strategies._common import F32, F64, I64

__all__ = [
    "FeatureSpace",
    "LaplaceFit",
    "Posterior",
    "binary_entropy_bits",
    "expected_information_gain",
    "feature_space",
    "fit_laplace",
    "prior_precision",
]

_LOG2 = math.log(2.0)


@dataclass(frozen=True, eq=False)
class FeatureSpace:
    """Centered, rescaled PCA coordinates of one catalog (see the module docstring).

    Attributes:
        z: ``(N, d)`` float64 features.
        z32: The same as C-contiguous float32 (for fast catalog-wide scoring).
        mean: ``(d,)`` mean of ``CatalogView.reduced``.
        scale: The RMS norm ``s`` the centered rows were divided by.
    """

    z: F64
    z32: F32
    mean: F64
    scale: float

    @property
    def dim(self) -> int:
        """Feature dimension ``d``."""
        return int(self.z.shape[1])


_SPACES: weakref.WeakKeyDictionary[CatalogView, FeatureSpace] = weakref.WeakKeyDictionary()


def feature_space(catalog: CatalogView) -> FeatureSpace:
    """Return (and cache per catalog view) the :class:`FeatureSpace` of ``catalog``."""
    cached = _SPACES.get(catalog)
    if cached is not None:
        return cached
    r = catalog.reduced.astype(np.float64)
    mean = r.mean(axis=0)
    centered = r - mean
    rms = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    scale = rms if rms > 1e-12 else 1.0
    z = centered / scale
    z.setflags(write=False)
    z32 = np.ascontiguousarray(z, dtype=np.float32)
    z32.setflags(write=False)
    space = FeatureSpace(z=z, z32=z32, mean=mean, scale=scale)
    _SPACES[catalog] = space
    return space


def prior_precision(d: int, var_w: float, var_b: float, jitter: float) -> F64:
    """Diagonal of ``Lambda_0 = diag(1/var_w * I_d, 1/var_b) + jitter * I`` (length ``d + 1``)."""
    out = np.full(d + 1, 1.0 / var_w + jitter, dtype=np.float64)
    out[d] = 1.0 / var_b + jitter
    return out


def _objective(theta: F64, x: F64, y: F64, c: F64, prior: F64) -> float:
    a = x @ theta
    nll = float(np.sum(c * (np.logaddexp(0.0, a) - y * a)))
    return 0.5 * float(np.sum(prior * theta * theta)) + nll


def _grad_hess(theta: F64, x: F64, y: F64, c: F64, prior: F64) -> tuple[F64, F64]:
    p = expit(x @ theta)
    g = prior * theta - x.T @ (c * (y - p))
    w = c * p * (1.0 - p)
    h = (x.T * w) @ x
    h[np.diag_indices_from(h)] += prior
    return g, h


@dataclass(frozen=True, eq=False)
class LaplaceFit:
    """Result of :func:`fit_laplace`.

    Attributes:
        theta: ``(d + 1,)`` posterior mean / MAP ``[w; b]``.
        chol: Lower Cholesky factor ``L`` of the Hessian ``H`` at ``theta`` (``H = L L^T``).
        grad_norm: ``||g||_2`` of the negative log posterior at ``theta``.
        steps: Newton steps taken.
        n_rows: Number of observation rows.
        evidence: Sum of the row weights ``sum c_i``.
    """

    theta: F64
    chol: F64
    grad_norm: float
    steps: int
    n_rows: int
    evidence: float


def fit_laplace(
    x: F64,
    y: F64,
    c: F64,
    prior: F64,
    *,
    max_steps: int = 5,
    tol: float = 1e-8,
) -> LaplaceFit:
    """Laplace fit of the weighted logistic / Bradley-Terry model (Newton/IRLS from 0).

    Args:
        x: ``(n, d + 1)`` design matrix (unary rows end in 1, pairwise rows in 0).
        y: ``(n,)`` labels in {0, 1}.
        c: ``(n,)`` positive row weights.
        prior: ``(d + 1,)`` diagonal prior precision (:func:`prior_precision`).
        max_steps: Newton step cap (ADR-0004: 5).
        tol: Stop when the gradient norm is below ``tol``.

    Returns:
        The MAP, the Cholesky factor of the Hessian there, and convergence information.
    """
    theta = np.zeros(prior.shape[0], dtype=np.float64)
    steps = 0
    g, h = _grad_hess(theta, x, y, c, prior)
    if x.shape[0]:
        f = _objective(theta, x, y, c, prior)
        for _ in range(max_steps):
            if float(np.linalg.norm(g)) < tol:
                break
            chol = cholesky(h, lower=True, check_finite=False)
            delta = cho_solve((chol, True), g, check_finite=False)
            slope = float(g @ delta)  # > 0: H is SPD
            if 0.5 * slope <= 1e-12 * max(1.0, abs(f)):
                # Inside the quadratic region the predicted decrease is below the float
                # resolution of f, so comparing objective values is noise: take the full
                # Newton step (locally quadratically convergent) without a line search.
                theta = theta - delta
                f = _objective(theta, x, y, c, prior)
                steps += 1
                g, h = _grad_hess(theta, x, y, c, prior)
                continue
            t = 1.0
            for _ in range(30):  # Armijo backtracking (halving); never produces NaN
                cand = theta - t * delta
                f_cand = _objective(cand, x, y, c, prior)
                if f_cand <= f - 1e-4 * t * slope:
                    break
                t *= 0.5
            else:
                break  # no decrease possible at float precision: we are at the optimum
            theta, f = cand, f_cand
            steps += 1
            g, h = _grad_hess(theta, x, y, c, prior)
    chol = cholesky(h, lower=True, check_finite=False)
    return LaplaceFit(
        theta=theta,
        chol=chol,
        grad_norm=float(np.linalg.norm(g)),
        steps=steps,
        n_rows=int(x.shape[0]),
        evidence=float(c.sum()) if c.size else 0.0,
    )


def binary_entropy_bits(p: F64) -> F64:
    """``h(p) = -p log2 p - (1-p) log2 (1-p)`` elementwise, with ``h(0) = h(1) = 0``."""
    q = np.clip(p, 1e-300, 1.0)
    r = np.clip(1.0 - p, 1e-300, 1.0)
    out: F64 = -(p * np.log(q) + (1.0 - p) * np.log(r)) / _LOG2
    return out


_GH_CACHE: dict[int, tuple[F64, F64]] = {}


def _gauss_hermite(nodes: int) -> tuple[F64, F64]:
    """Nodes ``sqrt(2) t_j`` and normalized weights for ``E[g(f)]``, ``f ~ N(0, 1)``."""
    if nodes not in _GH_CACHE:
        t, w = hermgauss(nodes)
        _GH_CACHE[nodes] = (np.sqrt(2.0) * t, w / w.sum())
    return _GH_CACHE[nodes]


def expected_information_gain(mean: F64, var: F64, nodes: int = 32) -> F64:
    """BALD mutual information (bits) of binary answers with latent ``f ~ N(mean, var)``.

    ``I = h(E[sigma(f)]) - E[h(sigma(f))]`` with both expectations taken by the same
    ``nodes``-point Gauss-Hermite rule, hence ``I >= 0`` (Jensen; round-off clipped at 0).
    """
    t, w = _gauss_hermite(nodes)
    f = mean[..., None] + np.sqrt(np.maximum(var, 0.0))[..., None] * t
    p = expit(f)
    p_bar = p @ w
    expected_h = binary_entropy_bits(p) @ w
    out: F64 = np.maximum(binary_entropy_bits(p_bar) - expected_h, 0.0)
    return out


@dataclass(frozen=True, eq=False)
class Posterior:
    """A fitted Laplace posterior over ``theta = [w; b]`` in one :class:`FeatureSpace`."""

    fit: LaplaceFit
    space: FeatureSpace
    prior: F64

    @property
    def dim(self) -> int:
        """Feature dimension ``d`` (``theta`` has ``d + 1`` entries)."""
        return self.space.dim

    @property
    def w(self) -> F64:
        """Posterior mean taste weights ``w_hat`` (``(d,)``)."""
        return self.fit.theta[: self.dim]

    @property
    def b(self) -> float:
        """Posterior mean bias ``b_hat`` (the like threshold)."""
        return float(self.fit.theta[self.dim])

    @cached_property
    def covariance(self) -> F64:
        """Full posterior covariance ``H^{-1}`` (``(d + 1, d + 1)``)."""
        eye = np.eye(self.fit.chol.shape[0])
        cov: F64 = cho_solve((self.fit.chol, True), eye, check_finite=False)
        return 0.5 * (cov + cov.T)

    @cached_property
    def w_covariance(self) -> F64:
        """The ``w`` block of :attr:`covariance` (``(d, d)``)."""
        block: F64 = self.covariance[: self.dim, : self.dim]
        return block

    def utility(self, w: F64 | None = None) -> F32:
        """``z_i^T w`` for every catalog row (float32; ``w`` defaults to ``w_hat``)."""
        vec = self.w if w is None else w
        out: F32 = self.space.z32 @ vec.astype(np.float32)
        return out

    def unary_var(self, rows: I64) -> F64:
        """Predictive variance ``x^T H^{-1} x`` of the unary logit ``w^T z + b`` per row."""
        if rows.size == 0:
            return np.zeros(0)
        xs = np.hstack([self.space.z[rows], np.ones((rows.size, 1))])
        v = solve_triangular(self.fit.chol, xs.T, lower=True, check_finite=False)
        out: F64 = np.sum(v * v, axis=0)
        return out

    @cached_property
    def all_utility_var(self) -> F32:
        """``z_i^T Sigma_w z_i`` for every catalog row (float32 GEMM, computed once per state).

        The ``N x d x d`` product is the most expensive per-request quantity (ADR-0006), so it is
        cached on the posterior object and shared by every explore pick of one call.
        """
        cov32 = self.w_covariance.astype(np.float32)
        out: F32 = np.einsum("ij,ij->i", self.space.z32 @ cov32, self.space.z32)
        return np.maximum(out, 0.0)

    def utility_var(self, rows: I64 | None = None) -> F64:
        """Predictive variance ``z^T Sigma_w z`` of the utility (no bias) per row (all if None).

        Small row sets are computed exactly in float64; large ones (or all rows) are read from
        :attr:`all_utility_var`.
        """
        if rows is None or rows.size > 256:
            full = self.all_utility_var.astype(np.float64)
            return full if rows is None else full[rows]
        z = self.space.z[rows]
        out: F64 = np.einsum("ij,ij->i", z @ self.w_covariance, z)
        return np.maximum(out, 0.0)

    def like_probability(self, rows: I64) -> F64:
        """Moderated predictive ``P(like) = sigma(kappa(s^2) (w^T z + b))`` per row."""
        m = self.space.z[rows] @ self.w + self.b
        s2 = self.unary_var(rows)
        out: F64 = expit(m / np.sqrt(1.0 + math.pi * s2 / 8.0))
        return out

    def score_parts(self, rows: I64) -> dict[int, dict[str, float]]:
        """Additive parts of :meth:`like_probability` per row (``tastegraph_ml.score_parts``).

        ``taste_match = sigma(w^T z + b)`` and ``uncertainty = P(like) - taste_match``, so the two
        add up to the moderated ``P(like)`` that the strategies report as ``score``.
        """
        if rows.size == 0:
            return {}
        m = self.space.z[rows] @ self.w + self.b
        probs = self.like_probability(rows)
        plain = expit(m)
        return {
            int(r): {"taste_match": float(t), "uncertainty": float(p) - float(t)}
            for r, t, p in zip(rows, plain, probs, strict=True)
        }

    def draw(self, gen: np.random.Generator, tau: float) -> F64:
        """Thompson draw ``theta~ = theta_hat + tau L^{-T} eps`` (one ``standard_normal`` call)."""
        eps: F64 = gen.standard_normal((self.fit.theta.shape[0], 1))
        dev = solve_triangular(self.fit.chol, eps, lower=True, trans=1, check_finite=False)
        out: F64 = self.fit.theta + tau * dev[:, 0]
        return out

    def pair_eig(self, rows: I64, nodes: int = 32) -> tuple[F64, F64, F64]:
        """EIG (bits), mean and variance of ``w^T(z_a - z_b)`` for every pair of ``rows``.

        Returns three ``(M, M)`` matrices (``M = len(rows)``); entry ``[a, b]`` is the query
        "``rows[a]`` vs ``rows[b]``" (symmetric up to the sign of the mean). The diagonal is 0.
        """
        z = self.space.z[rows]
        # s^2(a, b) = (z_a - z_b)^T Sigma_w (z_a - z_b) = q_a + q_b - 2 z_a^T Sigma_w z_b.
        sz = z @ self.w_covariance
        quad = np.einsum("ij,ij->i", sz, z)
        cross = sz @ z.T
        var = np.maximum(quad[:, None] + quad[None, :] - 2.0 * cross, 0.0)
        u = z @ self.w
        mean = u[:, None] - u[None, :]
        eig = expected_information_gain(mean, var, nodes)
        np.fill_diagonal(eig, 0.0)
        return eig, mean, var

    def facet_confidence(self) -> float:
        r"""Confidence along the posterior-mean direction ``u = w_hat / ||w_hat||``.

        ``1 - (u^T Sigma_w u) / (u^T Lambda_{0,w}^{-1} u)``: the share of the prior variance of
        the utility along the learned taste direction that the evidence has removed. In [0, 1)
        because ``H >= Lambda_0``; 0 with no evidence (or ``w_hat = 0``).
        """
        norm = float(np.linalg.norm(self.w))
        if norm < 1e-12:
            return 0.0
        u = np.zeros(self.fit.theta.shape[0], dtype=np.float64)
        u[: self.dim] = self.w / norm
        # u^T Sigma_w u = [u; 0]^T H^{-1} [u; 0] = ||L^{-1} [u; 0]||^2 with H = L L^T: one
        # triangular solve, deterministic (no BLAS-order-dependent inverse; MLR-07).
        r = solve_triangular(self.fit.chol, u, lower=True, check_finite=False)
        v = float(r @ r)
        v0 = 1.0 / float(self.prior[0])
        return float(min(1.0, max(0.0, 1.0 - v / v0)))

    def entropy_nats(self) -> float:
        """Entropy of ``N(theta_hat, H^{-1})`` in nats: ``(k/2) log(2 pi e) - sum log L_ii``."""
        k = int(self.fit.theta.shape[0])
        half_logdet_h = float(np.sum(np.log(np.diag(self.fit.chol))))
        return 0.5 * k * math.log(2.0 * math.pi * math.e) - half_logdet_h

    def logdet_covariance(self) -> float:
        """``log det H^{-1} = -2 sum log L_ii``."""
        return -2.0 * float(np.sum(np.log(np.diag(self.fit.chol))))
