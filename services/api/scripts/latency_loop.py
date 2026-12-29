"""Quick sequential latency loop against a running API (Phase 1 smoke; Phase 3 does the real
load test).

For each of ``--sessions`` sessions it does ``--steps`` rounds of
``GET /next?mode=swipe&k=3`` -> ``POST /events`` (swipe the first card) ->
``GET /recommendations?n=24`` (``n`` changes every round so the memo never answers), and
reports p50 / p95 / max of the client-observed wall time per endpoint plus the server-side
strategy time (``latency_ms`` in the response bodies). One request at a time: this measures
per-request cost, not throughput.

Usage::

    uv run python -I services/api/scripts/latency_loop.py --base-url http://127.0.0.1:55443 \\
        --sessions 10 --steps 20 --strategy rocchio_mmr
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import uuid

import httpx


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[idx]


def _summary(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "p50_ms": round(statistics.median(values), 2),
        "p95_ms": round(_pct(values, 0.95), 2),
        "max_ms": round(max(values), 2),
    }


def main() -> None:
    """Run the loop and print a JSON summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--sessions", type=int, default=10)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--strategy", default="rocchio_mmr")
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    wall: dict[str, list[float]] = {"next": [], "events": [], "recommendations": []}
    server: dict[str, list[float]] = {"next": [], "events": [], "recommendations": []}
    with httpx.Client(base_url=args.base_url, timeout=10) as client:
        for s in range(args.sessions):
            created = client.post("/v1/sessions", json={"strategy": args.strategy, "seed": s})
            created.raise_for_status()
            sid = created.json()["session"]["id"]
            auth = {"Authorization": f"Bearer {created.json()['resume_token']}"}
            for step in range(args.steps):
                record = s > 0 or step >= args.warmup
                t0 = time.perf_counter()
                nxt = client.get(f"/v1/sessions/{sid}/next?mode=swipe&k=3", headers=auth)
                t1 = time.perf_counter()
                nxt.raise_for_status()
                sel = nxt.json()
                verdict = "like" if step % 3 else "dislike"
                ev = client.post(
                    f"/v1/sessions/{sid}/events",
                    json={
                        "event": {
                            "kind": "swipe",
                            "item_id": sel["items"][0]["item"]["id"],
                            "verdict": verdict,
                        },
                        "expected_state_version": sel["state_version"],
                    },
                    headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
                )
                t2 = time.perf_counter()
                ev.raise_for_status()
                recs = client.get(
                    f"/v1/sessions/{sid}/recommendations?n={24 + step % 2}", headers=auth
                )
                t3 = time.perf_counter()
                recs.raise_for_status()
                if record:
                    wall["next"].append((t1 - t0) * 1000)
                    wall["events"].append((t2 - t1) * 1000)
                    wall["recommendations"].append((t3 - t2) * 1000)
                    server["next"].append(sel["latency_ms"])
                    server["events"].append(ev.json()["latency_ms"])
                    server["recommendations"].append(recs.json()["latency_ms"])
    print(
        json.dumps(
            {
                "base_url": args.base_url,
                "strategy": args.strategy,
                "sessions": args.sessions,
                "steps": args.steps,
                "client_wall_ms": {k: _summary(v) for k, v in wall.items()},
                "server_strategy_ms": {k: _summary(v) for k, v in server.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
