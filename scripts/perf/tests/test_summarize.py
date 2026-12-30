"""Tests for scripts/perf/summarize.py: ``uv run pytest scripts/perf/tests``."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import pytest

_SRC = Path(__file__).resolve().parents[1] / "summarize.py"
_spec = importlib.util.spec_from_file_location("perf_summarize", _SRC)
assert _spec is not None
assert _spec.loader is not None
summarize: Any = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(summarize)

NAME = "tastegraph_http_request_duration_seconds"


def _scrape(route: str, counts: dict[str, float]) -> str:
    lines = [f"# TYPE {NAME} histogram"]
    for le, n in counts.items():
        lines.append(f'{NAME}_bucket{{le="{le}",method="GET",route="{route}",status="200"}} {n}')
    return "\n".join(lines) + "\n"


def test_histogram_delta_and_exact_budget_share() -> None:
    route = "/v1/sessions/{session_id}/next"
    before = _scrape(route, {"0.025": 1, "0.05": 2, "0.12": 2, "0.3": 2, "+Inf": 2})
    after = _scrape(route, {"0.025": 51, "0.05": 82, "0.12": 101, "0.3": 102, "+Inf": 102})
    delta = summarize.histogram_delta(
        summarize.parse_histogram(before, NAME), summarize.parse_histogram(after, NAME)
    )
    (row,) = summarize.server_table(delta)
    assert row["count"] == 100
    assert row["le_25ms"] == pytest.approx(0.50)
    assert row["le_120ms"] == pytest.approx(0.99)
    assert row["budget_s"] == 0.12
    assert row["within_budget"] == pytest.approx(0.99)


def test_series_without_new_observations_are_dropped() -> None:
    text = _scrape("/v1/health", {"0.025": 3, "0.05": 3, "0.12": 3, "0.3": 3, "+Inf": 3})
    parsed = summarize.parse_histogram(text, NAME)
    assert summarize.histogram_delta(parsed, parsed) == {}


def test_render_reads_a_run_directory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trend = {"med": 10.0, "p(95)": 20.0, "p(99)": 30.0, "max": 40.0, "count": 5}
    summary = {
        "state": {"testRunDurationMs": 1000},
        "metrics": {
            "ep_recommendations": {"values": trend, "thresholds": {"p(95)<300": {"ok": True}}},
            "fail_recommendations": {"values": {"count": 0}},
            "http_reqs": {"values": {"count": 5, "rate": 5.0}},
            "http_req_failed": {"values": {"rate": 0.0}},
            "http_req_duration": {"values": trend},
            "journeys_completed": {"values": {"count": 1}},
        },
    }
    (tmp_path / "k6-summary.json").write_text(json.dumps(summary))
    route = "/v1/sessions/{session_id}/recommendations"
    (tmp_path / "metrics-before.txt").write_text("")
    (tmp_path / "metrics-after.txt").write_text(
        _scrape(route, {"0.025": 4, "0.05": 5, "0.12": 5, "0.3": 5, "+Inf": 5})
    )
    (tmp_path / "samples.csv").write_text(
        "ts,api_cpu_pct,api_mem_mib\n1,10.0,400.0\n2,30.0,410.0\n3,,\n"
    )
    out = summarize.render(tmp_path)
    assert out["overall"]["thresholds"] == {"ep_recommendations": True}
    assert out["endpoints"][0]["p95_ms"] == 20.0
    assert out["server"][0]["within_budget"] == pytest.approx(1.0)
    assert out["resources"]["api_cpu_pct"] == {"mean": 20.0, "max": 30.0, "n": 2}
    assert "GET …/recommendations?n=24" in capsys.readouterr().out
    assert math.isnan(summarize.within({"+Inf": 0.0, "0.12": 0.0}, 0.12))


def test_perf_stack_can_scrape_metrics() -> None:
    """Phase 5 (SEC-P4-03 follow-up): /metrics is 404 without a bearer token, so the load-test
    override must set one and the documented scrapes must send it; otherwise summarize.py gets a
    404 body instead of the before / after histograms."""
    root = Path(__file__).resolve().parents[3]
    override = (root / "scripts" / "perf" / "docker-compose.perf.yml").read_text()
    assert "TASTEGRAPH_METRICS_TOKEN: ${PERF_METRICS_TOKEN:-" in override
    default = override.split("TASTEGRAPH_METRICS_TOKEN: ${PERF_METRICS_TOKEN:-", 1)[1].split("}")[0]
    assert default, "the perf override must default to a non-empty metrics token"
    doc = (root / "docs" / "perf.md").read_text()
    scrapes = [ln for ln in doc.splitlines() if "/metrics >" in ln]
    assert len(scrapes) == 2
    assert all('-H "$T"' in ln for ln in scrapes)
    assert f"PERF_METRICS_TOKEN:-{default}" in doc
