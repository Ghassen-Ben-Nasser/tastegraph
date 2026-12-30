"""Summarise one load-test run into the Markdown tables of docs/perf.md (stdlib only).

Inputs (all written by the run in docs/perf.md):
  <run>/k6-summary.json     k6 handleSummary output (scripts/perf/journey.js)
  <run>/samples.csv         scripts/perf/sample.sh (docker stats, pg connections, host load)
  <run>/metrics-before.txt  GET /metrics before the run
  <run>/metrics-after.txt   GET /metrics after the run

Server-side budget compliance comes from the API's own Prometheus histogram
(``tastegraph_http_request_duration_seconds``), whose buckets include the two ADR-0006 budgets
(0.12 s and 0.3 s) exactly, so "share within budget" is exact, not interpolated.

    python3 -I scripts/perf/summarize.py <run dir> [--json out.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

ENDPOINT_LABELS = {
    "create_session": "POST /v1/sessions",
    "next_swipe": "GET …/next?mode=swipe&k=3",
    "event_swipe": "POST …/events (swipe, next_mode=swipe)",
    "next_pair": "GET …/next?mode=pair&k=1",
    "event_pair": "POST …/events (pair, next_mode=pair)",
    "next_grid": "GET …/next?mode=grid&k=9",
    "event_grid": "POST …/events (grid)",
    "recommendations": "GET …/recommendations?n=24",
    "explanation": "GET …/items/{id}/explanation",
    "profile_get": "GET …/profile",
    "catalog_map": "GET /v1/catalog/map (ETag)",
    "profile_patch": "PATCH …/profile (1 edit)",
}
BUDGET_S = {"next": 0.12, "events": 0.12, "recommendations": 0.3}
_LINE = re.compile(r"^(\w+)\{(.*)\}\s+([0-9.eE+-]+|NaN)$")
_LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def parse_histogram(text: str, name: str) -> dict[tuple[str, str, str], dict[str, float]]:
    """``{(route, method, status): {le: cumulative count}}`` of one histogram family."""
    out: dict[tuple[str, str, str], dict[str, float]] = defaultdict(dict)
    for line in text.splitlines():
        m = _LINE.match(line.strip())
        if not m or m.group(1) != f"{name}_bucket":
            continue
        labels = dict(_LABEL.findall(m.group(2)))
        key = (labels.get("route", ""), labels.get("method", ""), labels.get("status", ""))
        out[key][labels["le"]] = float(m.group(3))
    return dict(out)


def histogram_delta(
    before: dict[tuple[str, str, str], dict[str, float]],
    after: dict[tuple[str, str, str], dict[str, float]],
) -> dict[tuple[str, str, str], dict[str, float]]:
    """Per-series bucket counts observed between the two scrapes."""
    delta: dict[tuple[str, str, str], dict[str, float]] = {}
    for key, buckets in after.items():
        prev = before.get(key, {})
        d = {le: n - prev.get(le, 0.0) for le, n in buckets.items()}
        if d.get("+Inf", 0.0) > 0:
            delta[key] = d
    return delta


def within(buckets: dict[str, float], le: float) -> float:
    """Share of observations <= ``le`` (``le`` must be a bucket bound)."""
    total = buckets["+Inf"]
    return buckets[repr(le) if repr(le) in buckets else str(le)] / total if total else float("nan")


def server_table(delta: dict[tuple[str, str, str], dict[str, float]]) -> list[dict[str, Any]]:
    rows = []
    for (route, method, status), b in sorted(delta.items()):
        kind = route.rsplit("/", 1)[-1]
        budget = BUDGET_S.get(kind) if route.startswith("/v1/sessions/") else None
        rows.append(
            {
                "route": route,
                "method": method,
                "status": status,
                "count": int(b["+Inf"]),
                "le_25ms": within(b, 0.025),
                "le_50ms": within(b, 0.05),
                "le_120ms": within(b, 0.12),
                "le_300ms": within(b, 0.3),
                "budget_s": budget,
                "within_budget": within(b, budget) if budget else None,
            }
        )
    return rows


def load_samples(path: Path) -> dict[str, dict[str, float]]:
    cols: dict[str, list[float]] = defaultdict(list)
    with path.open() as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                if k != "ts" and v not in ("", None):
                    try:
                        cols[k].append(float(v))
                    except ValueError:
                        continue
    return {
        k: {"mean": statistics.fmean(v), "max": max(v), "n": len(v)} for k, v in cols.items() if v
    }


def k6_table(summary: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    m = summary["metrics"]
    rows = []
    for ep, label in ENDPOINT_LABELS.items():
        t = m.get(f"ep_{ep}", {}).get("values")
        if not t:
            continue
        fails = m.get(f"fail_{ep}", {}).get("values", {}).get("count", 0)
        rows.append(
            {
                "endpoint": label,
                "count": int(t["count"]),
                "failed": int(fails),
                "p50_ms": t["med"],
                "p95_ms": t["p(95)"],
                "p99_ms": t["p(99)"],
                "max_ms": t["max"],
            }
        )
    reqs = m["http_reqs"]["values"]
    overall = {
        "http_reqs": int(reqs["count"]),
        "http_rps": reqs["rate"],
        "http_req_failed_rate": m["http_req_failed"]["values"]["rate"],
        "journeys_completed": int(
            m.get("journeys_completed", {}).get("values", {}).get("count", 0)
        ),
        "http_429": int(m.get("http_429", {}).get("values", {}).get("count", 0)),
        "iterations": int(m.get("iterations", {}).get("values", {}).get("count", 0)),
        "duration_p50_ms": m["http_req_duration"]["values"]["med"],
        "duration_p95_ms": m["http_req_duration"]["values"]["p(95)"],
        "duration_p99_ms": m["http_req_duration"]["values"]["p(99)"],
        "vus_max": int(m.get("vus_max", {}).get("values", {}).get("max", 0)),
        "test_run_duration_ms": summary.get("state", {}).get("testRunDurationMs"),
        "thresholds": {
            name: all(t.get("ok", True) for t in v.get("thresholds", {}).values())
            for name, v in m.items()
            if v.get("thresholds")
        },
    }
    return rows, overall


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.1f} %"


def render(run: Path) -> dict[str, Any]:
    summary = json.loads((run / "k6-summary.json").read_text())
    rows, overall = k6_table(summary)
    name = "tastegraph_http_request_duration_seconds"
    delta = histogram_delta(
        parse_histogram((run / "metrics-before.txt").read_text(), name),
        parse_histogram((run / "metrics-after.txt").read_text(), name),
    )
    server = server_table(delta)
    samples = load_samples(run / "samples.csv")

    print("### Overall (k6)\n")
    for k, v in overall.items():
        print(f"- {k}: {v}")
    print("\n### Per endpoint, client side (k6 `http_req_duration`, ms)\n")
    print("| Endpoint | Requests | Failed | p50 | p95 | p99 | max |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['endpoint']} | {r['count']:,} | {r['failed']} | {r['p50_ms']:.1f} | "
            f"{r['p95_ms']:.1f} | {r['p99_ms']:.1f} | {r['max_ms']:.1f} |"
        )
    print("\n### Per route, server side (API histogram, share of requests within)\n")
    print("| Route | Method | Status | Requests | ≤ 25 ms | ≤ 50 ms | ≤ 120 ms | ≤ 300 ms |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for r in server:
        print(
            f"| `{r['route']}` | {r['method']} | {r['status']} | {r['count']:,} | "
            f"{_pct(r['le_25ms'])} | {_pct(r['le_50ms'])} | {_pct(r['le_120ms'])} | "
            f"{_pct(r['le_300ms'])} |"
        )
    print("\n### Resources (sampled every 5 s)\n")
    print("| Series | mean | max | samples |")
    print("|---|---:|---:|---:|")
    for k, v in samples.items():
        print(f"| {k} | {v['mean']:.1f} | {v['max']:.1f} | {v['n']} |")
    return {"overall": overall, "endpoints": rows, "server": server, "resources": samples}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    out = render(a.run)
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, sort_keys=True, default=str) + "\n")


if __name__ == "__main__":
    main()
