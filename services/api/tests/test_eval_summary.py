"""``GET /v1/eval/report?view=summary`` (Phase 6, DOD7-eval-lighthouse).

The summary keeps what the Evaluation page reads (apps/web/src/lib/eval-report.ts) and prints
every number the same way as the full report would.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from tastegraph_api import eval_summary
from tastegraph_api.eval_summary import round_display_safe, summarize

COMMITTED = Path(__file__).resolve().parents[3] / "docs" / "eval" / "report.json"


def _leaves(v: Any, path: tuple[Any, ...] = ()) -> Any:
    if isinstance(v, dict):
        for k, x in v.items():
            yield from _leaves(x, (*path, k))
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from _leaves(x, (*path, i))
    else:
        yield path, v


def _at(v: Any, path: tuple[Any, ...]) -> Any:
    for k in path:
        v = v[k]
    return v


def _printed_the_same(a: float, b: float) -> bool:
    """The page prints 3 or 4 decimals (formatMetric, formatP) or 2 significant digits."""
    return f"{a:.4f}" == f"{b:.4f}" and f"{a:.3f}" == f"{b:.3f}" and f"{a:.2g}" == f"{b:.2g}"


def _check_against(full: dict[str, Any], summary: dict[str, Any]) -> None:
    _check_leaves(full, summary)
    _check_kept_keys(full, summary)


def _check_leaves(full: dict[str, Any], summary: dict[str, Any]) -> None:
    assert summary["view"] == "summary"
    for key, value in full.items():
        if key not in ("cells", "comparisons"):
            assert summary[key] == value, key
    # Every leaf of the summary is the full report's leaf at the same place, printed the same.
    for path, value in _leaves({k: v for k, v in summary.items() if k != "view"}):
        original = _at(full, path)
        if isinstance(original, float):
            assert isinstance(value, float), path
            assert _printed_the_same(value, original), (path, value, original)
            assert abs(value - original) <= 1e-5 * max(abs(original), 1e-300), path
        else:
            assert value == original, path


def _check_kept_keys(full: dict[str, Any], summary: dict[str, Any]) -> None:
    """Nothing the page reads is dropped."""
    for c_full, c_sum in zip(full.get("cells", []), summary.get("cells", []), strict=True):
        for k in eval_summary.CELL_KEYS:
            assert (k in c_full) == (k in c_sum), k
        for name, est in c_full.get("metrics", {}).items():
            for k in eval_summary.ESTIMATE_KEYS:
                assert (k in est) == (k in c_sum["metrics"][name]), (name, k)
        for name, pts in c_full.get("curves", {}).items():
            assert len(pts) == len(c_sum["curves"][name])
            assert [p.get("budget") for p in pts] == [p["budget"] for p in c_sum["curves"][name]]
        for name, t in c_full.get("interactions_to_threshold", {}).items():
            if isinstance(t, dict) and "reached_fraction" in t:
                assert "reached_fraction" in c_sum["interactions_to_threshold"][name]
    for c_full, c_sum in zip(
        full.get("comparisons", []), summary.get("comparisons", []), strict=True
    ):
        for k in eval_summary.COMPARISON_KEYS:
            assert (k in c_full) == (k in c_sum), k


SMALL: dict[str, Any] = {
    "schema_version": 1,
    "generated_at": "2026-12-30T12:00:00Z",
    "command": "make eval",
    "git_sha": None,
    "config": {"runs": [{"name": "main", "headline": True}], "measure_diversity": 0.3},
    "gates": [{"name": "g", "status": "pass", "observed": {"mean": 0.123456789}}],
    "cells": [
        {
            "run": "main",
            "family": "g2_heldout",
            "user_type": "all",
            "strategy": "bayes_bt",
            "n_users": 900,
            "n_sessions": 4500,
            "calibration": {"bins": [0.1, 0.2]},
            "metrics": {
                "ndcg@24": {
                    "mean": 0.31234567891,
                    "ci_low": 0.2999999,
                    "ci_high": 0.3249,
                    "n": 900,
                }
            },
            "curves": {
                "ndcg@24": [
                    {"budget": 5, "mean": 0.1123456789, "ci_low": 0.1, "ci_high": 0.12, "n": 9}
                ]
            },
            "interactions_to_threshold": {
                "precision@10>=0.6": {
                    "reached_fraction": {"mean": 0.05875, "ci_low": 0.048, "ci_high": 0.07, "n": 9},
                    "censored_at": 40,
                }
            },
            "facet_recovery": {
                "n_users": 100,
                "recovered_fraction": {"mean": 0.0236666666, "ci_low": 0.0123, "ci_high": 0.037},
                "strategy_facets_mean": 1.0,
            },
            "coverage": 0.41234567,
            "space": "hybrid",
            "upper_bound": False,
        }
    ],
    "comparisons": [
        {
            "run": "main",
            "strategy": "bayes_bt",
            "baseline": "random",
            "family": "g2_heldout",
            "user_type": "all",
            "metric": "ndcg@24",
            "budget": 23,
            "mean": 0.0639893333384,
            "ci_low": 0.0584960555,
            "ci_high": 0.0693379212,
            "n": 800,
            "wilcoxon_p": 2.828596629707976e-90,
            "wins": 639,
            "losses": 147,
            "ties": 14,
            "cluster_ci_low": 0.0506168963,
            "cluster_ci_high": 0.0796444200,
            "n_groups": 24,
        }
    ],
}


def test_summary_drops_what_the_page_never_reads() -> None:
    out = summarize(SMALL)
    _check_against(SMALL, out)
    cell = out["cells"][0]
    assert "calibration" not in cell
    assert "n_sessions" not in cell
    assert "n" not in cell["metrics"]["ndcg@24"]
    assert "n" not in cell["curves"]["ndcg@24"][0]
    assert cell["interactions_to_threshold"]["precision@10>=0.6"] == {
        "reached_fraction": {"mean": 0.05875, "ci_low": 0.048, "ci_high": 0.07}
    }
    assert "strategy_facets_mean" not in cell["facet_recovery"]
    assert {"wins", "losses", "ties", "n_groups"}.isdisjoint(out["comparisons"][0])
    assert cell["metrics"]["ndcg@24"]["mean"] == 0.312346
    assert out["comparisons"][0]["wilcoxon_p"] == 2.8286e-90
    assert out["gates"] == SMALL["gates"]  # outside cells / comparisons: untouched
    assert "view" not in SMALL  # the input is not modified


@pytest.mark.parametrize(
    "x",
    [0.12345, 0.1234500001, 0.99995, 1.0, 0.0, -0.00049999999, 123.456789, 2.5e-90, 0.0625],
)
def test_rounding_never_changes_a_printed_number(x: float) -> None:
    assert _printed_the_same(round_display_safe(x), x)


@pytest.mark.skipif(not COMMITTED.exists(), reason="no committed evaluation report")
def test_committed_report_summary_prints_the_same_and_is_much_smaller() -> None:
    raw = COMMITTED.read_bytes()
    full = json.loads(raw)
    out = summarize(full)
    _check_against(full, out)
    body = json.dumps(out, separators=(",", ":"), ensure_ascii=False).encode()
    # Phase 5 report: 1,423,300 B gzipped in full, about 609 KB as a summary.
    assert len(gzip.compress(body, 6)) < 0.5 * len(gzip.compress(raw, 6))


@pytest.mark.anyio
async def test_endpoint_serves_both_views(make_client: Any, tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    path.write_text(json.dumps(SMALL))
    api = await make_client(eval_report_path=path)
    full = await api.http.get("/v1/eval/report")
    assert full.status_code == 200
    assert full.content == path.read_bytes()
    explicit = await api.http.get("/v1/eval/report", params={"view": "full"})
    assert explicit.content == full.content
    summary = await api.http.get("/v1/eval/report", params={"view": "summary"})
    assert summary.status_code == 200
    assert summary.json() == summarize(SMALL)
    tag = summary.headers["etag"]
    assert tag != full.headers["etag"]
    again = await api.http.get(
        "/v1/eval/report", params={"view": "summary"}, headers={"If-None-Match": tag}
    )
    assert again.status_code == 304
    # A new report version is summarized again.
    path.write_text(json.dumps({**SMALL, "command": "make eval-smoke"}))
    changed = await api.http.get(
        "/v1/eval/report", params={"view": "summary"}, headers={"If-None-Match": tag}
    )
    assert changed.status_code == 200
    assert changed.json()["command"] == "make eval-smoke"
    bad = await api.http.get("/v1/eval/report", params={"view": "everything"})
    assert bad.status_code == 422
