"""Sequential per-endpoint latency loop for the Phase 2 API (one request at a time).

For each of ``--sessions`` sessions (strategy ``--strategy``) it runs ``--steps`` rounds of:

* ``GET /next?mode=swipe&k=3`` -> ``POST /events`` (swipe the first card)
* ``GET /next?mode=pair&k=1`` -> ``POST /events`` (pick the left item)
* ``GET /next?mode=grid&k=9`` -> ``POST /events`` (pick two cells)
* ``GET /recommendations?n=24|25`` (``n`` alternates so the memo never answers)
* ``GET /items/{id}/explanation`` of the first recommendation
* ``GET /lab``
* ``POST /lab`` comparing ``--compare`` strategies (``n=12``; the log grew by 7 rows since the
  previous round, so every non-active strategy is caught up with that tail: a cache miss)
* ``GET /catalog/map`` (gzip accepted, no ``If-None-Match``) and once more with the ETag (304)

and reports p50 / p95 / max of the client wall time per endpoint, plus the server-side strategy
time (``latency_ms`` in the bodies) for next / events / recommendations. With the defaults
(10 sessions x 20 steps) every endpoint gets 200 samples (events: 200 per kind). The first
session runs ``--warmup`` extra, unrecorded rounds first.

At the end of every session (``7 * steps`` log rows) it switches the session to each
``--compare`` strategy in turn with ``PUT .../strategy`` (no stored state yet: a full replay of
the log) and back, recording ``strategy_switch_full_replay`` with ``replayed_events``.

Usage::

    uv run python -I services/api/scripts/latency_phase2.py --base-url http://127.0.0.1:55531 \\
        --sessions 10 --steps 20 --strategy hybrid
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import uuid
from collections import defaultdict
from typing import Any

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


class Timer:
    """Records wall time per endpoint label."""

    def __init__(self) -> None:
        self.wall: dict[str, list[float]] = defaultdict(list)
        self.server: dict[str, list[float]] = defaultdict(list)
        self.record = True

    def call(self, label: str, fn: Any, *args: Any, **kwargs: Any) -> httpx.Response:
        t0 = time.perf_counter()
        resp: httpx.Response = fn(*args, **kwargs)
        elapsed = (time.perf_counter() - t0) * 1000
        if resp.status_code >= 400:
            raise RuntimeError(f"{label}: {resp.status_code} {resp.text[:300]}")
        if self.record:
            self.wall[label].append(elapsed)
        return resp

    def server_ms(self, label: str, value: float) -> None:
        if self.record:
            self.server[label].append(value)


def main() -> None:  # noqa: PLR0915 - one linear measurement script
    """Run the loop and print a JSON summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--sessions", type=int, default=10)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--strategy", default="hybrid")
    parser.add_argument(
        "--compare", default="hybrid,rocchio_mmr,bayes_bt,multifacet", help="POST /lab strategies"
    )
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    compare = [c for c in args.compare.split(",") if c]

    t = Timer()
    lab_replayed: list[int] = []
    switch_replayed: list[int] = []
    with httpx.Client(base_url=args.base_url, timeout=30) as client:
        etag = None
        for s in range(args.sessions):
            created = client.post("/v1/sessions", json={"strategy": args.strategy, "seed": s})
            created.raise_for_status()
            sid = created.json()["session"]["id"]
            auth = {"Authorization": f"Bearer {created.json()['resume_token']}"}

            def event(label: str, body: dict[str, Any], auth: dict[str, str] = auth) -> None:
                ev = t.call(
                    label,
                    client.post,
                    f"/v1/sessions/{sid}/events",  # noqa: B023 - sid is fixed per session
                    json={"event": body},
                    headers={**auth, "Idempotency-Key": str(uuid.uuid4())},
                )
                t.server_ms(label, ev.json()["latency_ms"])

            warm = args.warmup if s == 0 else 0
            for raw_step in range(args.steps + warm):
                step = raw_step - warm
                t.record = step >= 0
                base = f"/v1/sessions/{sid}"
                sel = t.call("next_swipe", client.get, f"{base}/next?mode=swipe&k=3", headers=auth)
                t.server_ms("next_swipe", sel.json()["latency_ms"])
                verdict = "like" if step % 3 else "dislike"
                item = sel.json()["items"][0]["item"]["id"]
                event("events_swipe", {"kind": "swipe", "item_id": item, "verdict": verdict})

                sel = t.call("next_pair", client.get, f"{base}/next?mode=pair&k=1", headers=auth)
                t.server_ms("next_pair", sel.json()["latency_ms"])
                left, right = (i["item"]["id"] for i in sel.json()["items"][:2])
                event(
                    "events_pair",
                    {"kind": "pair", "left_id": left, "right_id": right, "outcome": "left"},
                )

                sel = t.call("next_grid", client.get, f"{base}/next?mode=grid&k=9", headers=auth)
                t.server_ms("next_grid", sel.json()["latency_ms"])
                shown = [i["item"]["id"] for i in sel.json()["items"]]
                event("events_grid", {"kind": "grid", "shown_ids": shown, "picked_ids": shown[:2]})

                recs = t.call(
                    "recommendations",
                    client.get,
                    f"{base}/recommendations?n={24 + step % 2}",
                    headers=auth,
                )
                t.server_ms("recommendations", recs.json()["latency_ms"])
                first = recs.json()["items"][0]["item"]["id"]
                t.call("explanation", client.get, f"{base}/items/{first}/explanation", headers=auth)
                t.call("lab_get", client.get, f"{base}/lab", headers=auth)
                cmp = t.call(
                    "lab_compare",
                    client.post,
                    f"{base}/lab",
                    json={"strategies": compare, "n": 12},
                    headers=auth,
                )
                if t.record:
                    lab_replayed += [r["replayed_events"] for r in cmp.json()["results"]]
                headers = {"Accept-Encoding": "gzip"}
                cmap = t.call("catalog_map", client.get, "/v1/catalog/map", headers=headers)
                etag = cmap.headers["etag"]
                t0 = time.perf_counter()
                not_modified = client.get("/v1/catalog/map", headers={"If-None-Match": etag})
                if t.record:
                    t.wall["catalog_map_304"].append((time.perf_counter() - t0) * 1000)
                if not_modified.status_code != 304:
                    raise RuntimeError(f"catalog map revalidation: {not_modified.status_code}")
            t.record = True
            active = args.strategy
            for target in [c for c in compare if c != args.strategy]:
                put = t.call(
                    "strategy_switch_full_replay",
                    client.put,
                    f"/v1/sessions/{sid}/strategy",
                    json={"strategy": target},
                    headers=auth,
                )
                switch_replayed.append(put.json()["replayed_events"])
                active = target
            if active != args.strategy:
                client.put(
                    f"/v1/sessions/{sid}/strategy", json={"strategy": args.strategy}, headers=auth
                ).raise_for_status()
        map_bytes = len(client.get("/v1/catalog/map").content)
        with client.stream("GET", "/v1/catalog/map", headers={"Accept-Encoding": "gzip"}) as raw:
            map_gzip = len(b"".join(raw.iter_raw()))
    print(
        json.dumps(
            {
                "base_url": args.base_url,
                "strategy": args.strategy,
                "compare": compare,
                "sessions": args.sessions,
                "steps": args.steps,
                "client_wall_ms": {k: _summary(v) for k, v in t.wall.items()},
                "server_strategy_ms": {k: _summary(v) for k, v in t.server.items()},
                "lab_compare_replayed_events_per_strategy": _summary(
                    [float(x) for x in lab_replayed]
                ),
                "strategy_switch_replayed_events": _summary([float(x) for x in switch_replayed]),
                "catalog_map_bytes": {"identity": map_bytes, "gzip_on_wire": map_gzip},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
