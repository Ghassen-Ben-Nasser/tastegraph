"""Uncertainty: percentile bootstrap CIs over users and paired comparisons.

The unit of resampling is the **user**: replicates (seeds) of one user are averaged first, so
the CI reflects variation across simulated designers, not across repeated draws of one.

Users are not fully independent: they are drawn from a limited set of hidden-taste seeds (G1
constraint sets, G2 / G3 seed clusters, persona prompts). :func:`cluster_bootstrap_mean` and
``paired_comparison(groups=...)`` resample **taste groups** first and users within each drawn
group second (a two-stage cluster bootstrap), so the CI also covers "a different set of taste
seeds" (MLR-08). :func:`holm` adjusts a family of p-values (Holm 1979; MLR-09).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon

__all__ = [
    "Estimate",
    "PairedEstimate",
    "bootstrap_mean",
    "cluster_bootstrap_mean",
    "format_p",
    "holm",
    "paired_comparison",
]


@dataclass(frozen=True)
class Estimate:
    """A mean with a percentile-bootstrap CI."""

    mean: float | None
    ci_low: float | None
    ci_high: float | None
    n: int

    def to_dict(self) -> dict[str, float | int | None]:
        """JSON form."""
        return {"mean": self.mean, "ci_low": self.ci_low, "ci_high": self.ci_high, "n": self.n}


@dataclass(frozen=True)
class PairedEstimate:
    """A paired difference (strategy minus baseline) with CI and Wilcoxon p-value."""

    diff: Estimate
    wilcoxon_p: float | None
    wins: int
    losses: int
    ties: int
    cluster: Estimate | None = None
    n_groups: int | None = None

    def to_dict(self) -> dict[str, object]:
        """JSON form (``cluster_ci_low`` / ``cluster_ci_high`` when groups were given)."""
        out: dict[str, object] = {
            **self.diff.to_dict(),
            "wilcoxon_p": self.wilcoxon_p,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
        }
        if self.cluster is not None:
            out["cluster_ci_low"] = self.cluster.ci_low
            out["cluster_ci_high"] = self.cluster.ci_high
            out["n_groups"] = self.n_groups
        return out


def _clean(values: Sequence[float]) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    arr = np.asarray(values, dtype=np.float64)
    return arr[np.isfinite(arr)]


def bootstrap_mean(
    values: Sequence[float], resamples: int, seed: int, alpha: float = 0.05
) -> Estimate:
    """Mean and ``1 - alpha`` percentile-bootstrap CI (non-finite values are dropped).

    With one value the CI collapses to the value; with none every field is ``None``.
    """
    x = _clean(values)
    n = int(x.size)
    if n == 0:
        return Estimate(None, None, None, 0)
    mean = float(x.mean())
    if n == 1 or resamples < 1:
        return Estimate(mean, mean, mean, n)
    rng = np.random.default_rng(seed)
    means = np.empty(resamples, dtype=np.float64)
    chunk = max(1, 2_000_000 // n)
    for start in range(0, resamples, chunk):
        stop = min(resamples, start + chunk)
        idx = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return Estimate(mean, float(lo), float(hi), n)


def cluster_bootstrap_mean(
    values: Sequence[float],
    groups: Sequence[str],
    resamples: int,
    seed: int,
    alpha: float = 0.05,
) -> Estimate:
    """Two-stage cluster bootstrap of the mean: resample groups, then users within each group.

    The statistic is the mean over all resampled users (groups weighted by their size), so the
    point estimate equals the plain mean. Non-finite values are dropped with their group label.
    """
    x = np.asarray(values, dtype=np.float64)
    g = np.asarray(list(groups), dtype=object)
    if x.shape != g.shape:
        raise ValueError("values and groups must have the same length")
    keep = np.isfinite(x)
    x, g = x[keep], g[keep]
    n = int(x.size)
    if n == 0:
        return Estimate(None, None, None, 0)
    mean = float(x.mean())
    labels = sorted(set(g.tolist()))
    members = [x[g == lab] for lab in labels]
    k = len(members)
    if n == 1 or resamples < 1 or k == 0:
        return Estimate(mean, mean, mean, n)
    rng = np.random.default_rng(seed)
    sizes = np.asarray([m.size for m in members], dtype=np.int64)
    # Stage 1: how often each group is drawn in each resample (k draws with replacement).
    picks = rng.integers(0, k, size=(resamples, k))
    counts = np.zeros((resamples, k), dtype=np.int64)
    np.add.at(counts, (np.repeat(np.arange(resamples), k), picks.ravel()), 1)
    totals = np.zeros(resamples, dtype=np.float64)
    # Stage 2: each draw of group c resamples its size_c users with replacement; the draws of
    # one resample are pooled, i.e. counts[t, c] * size_c uniform picks within the group.
    for c, m in enumerate(members):
        per = counts[:, c] * sizes[c]
        n_draws = int(per.sum())
        if n_draws == 0:
            continue
        vals = m[rng.integers(0, m.size, size=n_draws)]
        starts = np.concatenate([[0], np.cumsum(per)[:-1]])
        nz = per > 0
        totals[nz] += np.add.reduceat(vals, starts[nz])
    means = totals / (counts @ sizes)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return Estimate(mean, float(lo), float(hi), n)


def holm(pvalues: Sequence[float | None]) -> list[float | None]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1); None stays None."""
    idx = [i for i, p in enumerate(pvalues) if p is not None]
    m = len(idx)
    out: list[float | None] = [None] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: (pvalues[i], i))):
        p = pvalues[i]
        assert p is not None  # noqa: S101 (filtered above)
        running = max(running, min(1.0, (m - rank) * p))
        out[i] = running
    return out


def format_p(p: float | None, floor: float = 1e-4) -> str:
    """``"<1e-4"`` below ``floor``, else four decimals; ``"-"`` for None."""
    if p is None or not math.isfinite(p):
        return "-"
    return f"<{floor:.0e}".replace("e-0", "e-") if p < floor else f"{p:.4f}"


def paired_comparison(
    a: Sequence[float],
    b: Sequence[float],
    resamples: int,
    seed: int,
    alpha: float = 0.05,
    *,
    groups: Sequence[str] | None = None,
) -> PairedEstimate:
    """Paired bootstrap CI of ``mean(a - b)`` plus a two-sided Wilcoxon signed-rank test.

    Pairs where either side is non-finite are dropped. ``wilcoxon_p`` is ``None`` with fewer
    than 2 pairs and 1.0 when every difference is zero. With ``groups`` (one taste-group label
    per pair) a cluster-bootstrap CI is added (:func:`cluster_bootstrap_mean`).
    """
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    if xa.shape != xb.shape:
        raise ValueError("paired samples must have the same length")
    keep = np.isfinite(xa) & np.isfinite(xb)
    d = xa[keep] - xb[keep]
    est = bootstrap_mean(d.tolist(), resamples, seed, alpha)
    cluster: Estimate | None = None
    n_groups: int | None = None
    if groups is not None:
        g = [lab for lab, k in zip(groups, keep.tolist(), strict=True) if k]
        cluster = cluster_bootstrap_mean(d.tolist(), g, resamples, seed, alpha)
        n_groups = len(set(g))
    p: float | None
    if d.size < 2:
        p = None
    elif np.all(d == 0):
        p = 1.0
    else:
        res = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        p = float(res.pvalue)
        if math.isnan(p):
            p = None
    return PairedEstimate(
        diff=est,
        wilcoxon_p=p,
        wins=int((d > 0).sum()),
        losses=int((d < 0).sum()),
        ties=int((d == 0).sum()),
        cluster=cluster,
        n_groups=n_groups,
    )
