"""The ``summary`` view of the evaluation report (``GET /v1/eval/report?view=summary``).

The Evaluation page draws a summary of ``docs/eval/report.json``, but the full report is ~8 MB
(Phase 5): per-cell calibration tables, per-user counts, wins/losses and five decimal places
more than any number on the page. Lighthouse put the page's LCP at 2.1 s because the page cannot
paint until that response is parsed (docs/perf.md, DOD7-eval-lighthouse).

This view keeps exactly what ``apps/web/src/lib/eval-report.ts`` reads and nothing is invented:

* top-level keys are kept as they are, except ``cells`` and ``comparisons``;
* ``cells``: only the keys the page reads; estimates keep ``mean`` / ``ci_low`` / ``ci_high``;
* ``comparisons``: only the keys the page reads;
* floats in those two sections are written with 6 significant digits, unless that would change
  how the page prints them (3 or 4 decimals, or 2 significant digits): then the
  original float is kept. So every number on the page is the same as with the full report.

The full report stays the default (``view=full``) and is served byte for byte.
"""

from __future__ import annotations

from typing import Any

CELL_KEYS = (
    "run",
    "family",
    "user_type",
    "strategy",
    "n_users",
    "metrics",
    "coverage",
    "curves",
    "interactions_to_threshold",
    "facet_recovery",
    "space",
    "upper_bound",
)
COMPARISON_KEYS = (
    "run",
    "strategy",
    "baseline",
    "family",
    "user_type",
    "metric",
    "budget",
    "mean",
    "ci_low",
    "ci_high",
    "cluster_ci_low",
    "cluster_ci_high",
    "n",
    "wilcoxon_p",
)
ESTIMATE_KEYS = ("mean", "ci_low", "ci_high")
FACET_KEYS = ("n_users", "recovered_fraction", "matched_precision")
SIGNIFICANT = 6
# How the page prints a number: formatMetric (3 decimals), formatP and the served-rule margin
# (4 decimals), 2 significant digits.
PRINTED = (".3f", ".4f", ".2g")


def round_display_safe(x: float, digits: int = SIGNIFICANT) -> float:
    """``x`` at ``digits`` significant digits, or ``x`` if the page would print that differently."""
    r = float(f"{x:.{digits}g}")
    if any(f"{r:{spec}}" != f"{x:{spec}}" for spec in PRINTED):
        return x
    return r


def _round(v: Any) -> Any:
    if isinstance(v, float):
        return round_display_safe(v)
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_round(x) for x in v]
    return v


def _estimate(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: v[k] for k in ESTIMATE_KEYS if k in v}
    return v


def _cell(c: Any) -> Any:
    if not isinstance(c, dict):
        return c
    out = {k: c[k] for k in CELL_KEYS if k in c}
    metrics = out.get("metrics")
    if isinstance(metrics, dict):
        out["metrics"] = {k: _estimate(v) for k, v in metrics.items()}
    curves = out.get("curves")
    if isinstance(curves, dict):
        out["curves"] = {
            k: (
                [
                    {"budget": p.get("budget"), **_estimate(p)} if isinstance(p, dict) else p
                    for p in pts
                ]
                if isinstance(pts, list)
                else pts
            )
            for k, pts in curves.items()
        }
    thresholds = out.get("interactions_to_threshold")
    if isinstance(thresholds, dict):
        out["interactions_to_threshold"] = {
            k: {"reached_fraction": _estimate(t.get("reached_fraction"))}
            if isinstance(t, dict)
            else t
            for k, t in thresholds.items()
        }
    facets = out.get("facet_recovery")
    if isinstance(facets, dict):
        out["facet_recovery"] = {k: _estimate(facets[k]) for k in FACET_KEYS if k in facets}
    return _round(out)


def _comparison(c: Any) -> Any:
    if not isinstance(c, dict):
        return c
    return _round({k: c[k] for k in COMPARISON_KEYS if k in c})


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    """The summary view of a parsed report (a new dict; ``report`` is not modified)."""
    out = dict(report)
    if isinstance(report.get("cells"), list):
        out["cells"] = [_cell(c) for c in report["cells"]]
    if isinstance(report.get("comparisons"), list):
        out["comparisons"] = [_comparison(c) for c in report["comparisons"]]
    out["view"] = "summary"
    return out
