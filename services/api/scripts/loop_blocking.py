"""Event-loop blocking load test (review SEC-P4-01) against a running API.

1. Fills one "heavy" session: ``GET /next?mode=swipe&k=3`` then a like / dislike swipe of each
   served card, until ``--evidence`` swipes are logged or the API answers 422 (evidence cap).
2. Creates a small "bystander" session.
3. For ``--seconds``, ``--hammers`` client threads loop ``GET /v1/sessions/{heavy}/profile``
   while the main thread probes ``GET /v1/health`` and the bystander's ``GET /next`` (its
   pending selection, so a cheap call) every ``--interval-ms``.

It prints one JSON object: p50 / p95 / max of the probes, the heavy session's profile latency,
and the status counts (429 / 503 are expected shedding, not errors). Rate limiting should be
off on the server for the blocking measurement (``TASTEGRAPH_RATE_LIMIT_ENABLED=false``),
otherwise the cost-aware limiter (also SEC-P4-01) throttles the hammering client.

Usage::

    uv run python -I services/api/scripts/loop_blocking.py --base-url http://127.0.0.1:55811
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import uuid
from collections import Counter

import httpx


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))]


def _summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "p50_ms": round(statistics.median(values), 2),
        "p95_ms": round(_pct(values, 0.95), 2),
        "max_ms": round(max(values), 2),
    }


def _session(client: httpx.Client, strategy: str) -> tuple[str, dict[str, str]]:
    resp = client.post("/v1/sessions", json={"strategy": strategy, "seed": 7})
    resp.raise_for_status()
    data = resp.json()
    return data["session"]["id"], {"Authorization": f"Bearer {data['resume_token']}"}


def _fill_grids(
    client: httpx.Client, sid: str, auth: dict[str, str], rounds: int, k: int
) -> tuple[int, int]:
    """``rounds`` grid rounds of ``k`` cells (3 picked); returns (accepted, first refusal)."""
    done = 0
    for _ in range(rounds):
        sel = client.get(f"/v1/sessions/{sid}/next", params={"mode": "grid", "k": k}, headers=auth)
        if sel.status_code != 200:
            return done, sel.status_code
        shown = [i["item"]["id"] for i in sel.json()["items"]]
        resp = client.post(
            f"/v1/sessions/{sid}/events",
            json={"event": {"kind": "grid", "shown_ids": shown, "picked_ids": shown[:3]}},
            headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
        )
        if resp.status_code != 201:
            return done, resp.status_code
        done += 1
    return done, 0


def _fill(client: httpx.Client, sid: str, auth: dict[str, str], evidence: int) -> int:
    logged = 0
    while logged < evidence:
        sel = client.get(f"/v1/sessions/{sid}/next", params={"mode": "swipe", "k": 3}, headers=auth)
        if sel.status_code != 200:
            break
        items = sel.json()["items"]
        if not items:
            break
        for n, item in enumerate(items):
            body = {
                "event": {
                    "kind": "swipe",
                    "item_id": item["item"]["id"],
                    "verdict": "like" if (logged + n) % 3 else "dislike",
                }
            }
            resp = client.post(
                f"/v1/sessions/{sid}/events",
                json=body,
                headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
            )
            if resp.status_code != 201:
                return logged
            logged += 1
            if logged >= evidence:
                break
    return logged


def _measure(
    args: argparse.Namespace,
    heavy_session: tuple[str, dict[str, str]],
    bystander_session: tuple[str, dict[str, str]],
) -> dict[str, object]:
    """Hammer the heavy session's profile while probing health and the bystander."""
    heavy, heavy_auth = heavy_session
    bystander, by_auth = bystander_session
    stop = threading.Event()
    profile_ms: list[float] = []
    statuses: Counter[str] = Counter()
    lock = threading.Lock()

    def hammer() -> None:
        with httpx.Client(base_url=args.base_url, timeout=60) as c:
            while not stop.is_set():
                start = time.perf_counter()
                resp = c.get(f"/v1/sessions/{heavy}/profile", headers=heavy_auth)
                elapsed = (time.perf_counter() - start) * 1000
                with lock:
                    statuses[f"profile:{resp.status_code}"] += 1
                    if resp.status_code == 200:
                        profile_ms.append(elapsed)

    threads = [threading.Thread(target=hammer, daemon=True) for _ in range(args.hammers)]
    for t in threads:
        t.start()
    time.sleep(0.5)
    health_ms: list[float] = []
    bystander_ms: list[float] = []
    deadline = time.monotonic() + args.seconds
    with httpx.Client(base_url=args.base_url, timeout=60) as probe:
        while time.monotonic() < deadline:
            start = time.perf_counter()
            resp = probe.get("/v1/health")
            health_ms.append((time.perf_counter() - start) * 1000)
            statuses[f"health:{resp.status_code}"] += 1
            start = time.perf_counter()
            resp = probe.get(
                f"/v1/sessions/{bystander}/next", params={"mode": "swipe"}, headers=by_auth
            )
            bystander_ms.append((time.perf_counter() - start) * 1000)
            statuses[f"bystander:{resp.status_code}"] += 1
            time.sleep(args.interval_ms / 1000)
    stop.set()
    for t in threads:
        t.join()
    return {
        "health_under_load": _summary(health_ms),
        "bystander_next_under_load": _summary(bystander_ms),
        "heavy_profile": _summary(profile_ms),
        "statuses": dict(sorted(statuses.items())),
    }


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--strategy", default="bayes_bt")
    parser.add_argument("--evidence", type=int, default=500)
    parser.add_argument("--grid-rounds", type=int, default=0, help="grid rounds before swipes")
    parser.add_argument("--grid-k", type=int, default=12)
    parser.add_argument("--hammers", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--interval-ms", type=float, default=20.0)
    args = parser.parse_args()

    with httpx.Client(base_url=args.base_url, timeout=60) as client:
        heavy, heavy_auth = _session(client, args.strategy)
        grids = _fill_grids(client, heavy, heavy_auth, args.grid_rounds, args.grid_k)
        logged = _fill(client, heavy, heavy_auth, args.evidence)
        bystander, by_auth = _session(client, args.strategy)
        client.get(f"/v1/sessions/{bystander}/next", params={"mode": "swipe"}, headers=by_auth)
        idle_health = []
        for _ in range(50):
            start = time.perf_counter()
            client.get("/v1/health")
            idle_health.append((time.perf_counter() - start) * 1000)

    measured = _measure(args, (heavy, heavy_auth), (bystander, by_auth))
    print(
        json.dumps(
            {
                "strategy": args.strategy,
                "heavy_session_grids": {
                    "k": args.grid_k,
                    "accepted": grids[0],
                    "refused": grids[1],
                },
                "heavy_session_swipes": logged,
                "hammers": args.hammers,
                "seconds": args.seconds,
                "idle_health": _summary(idle_health),
                **measured,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
