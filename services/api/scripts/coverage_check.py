"""Category coverage on served pages (Phase 5 re-review UX4-04 / N1) on the real eval bundle.

Two synthetic sessions, each run through ``serving.recommend_page`` with coverage off and on
(the strategy, its seed and the events are the same), in the hybrid space:

1. *lights + rugs* (the UX4-04 session): 3 lamp likes, a won pair with a rug, "both" on a rug
   and a lamp, a grid with 2 lamp picks.
2. *wood + chair passes* (the N1 session): 2 likes in each of table, bed, cabinet, shelving
   and chair (titles with wood / teak / rattan / oak / walnut), then passes on the first 7
   chairs the served pages show.

It prints, per strategy and session, the category counts of the first 12 items and the page
build time. Read-only; needs only the bundle on disk.

Usage::

    uv run python -I services/api/scripts/coverage_check.py \\
        --bundle data/derived/eval_bundle/pv2-af83dde02a35 hybrid bayes_bt
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from typing import Any

from tastegraph_api import serving
from tastegraph_api.catalog_store import LoadedCatalog, family_key
from tastegraph_api.schemas import EmbeddingModelName
from tastegraph_eval.bundle import load_bundle
from tastegraph_ml import registry
from tastegraph_ml.types import (
    FeedEvent,
    FeedVerdict,
    GridEvent,
    PairEvent,
    PairOutcome,
    SwipeEvent,
    SwipeVerdict,
)

WOOD = ("wood", "teak", "rattan", "oak", "walnut")


def _page(strategy: Any, state: Any, cat: LoadedCatalog, coverage: bool) -> tuple[list[str], float]:
    original = serving.liked_groups
    if not coverage:
        serving.liked_groups = lambda s, c: {}  # type: ignore[assignment]
    try:
        start = time.perf_counter()
        page = serving.recommend_page(strategy, state, 24, 0.3, cat)
        ms = (time.perf_counter() - start) * 1000
    finally:
        serving.liked_groups = original
    return [r.item_id for r in page], ms


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bundle", required=True)
    ap.add_argument("strategies", nargs="+")
    args = ap.parse_args()
    bundle = load_bundle(args.bundle)
    attrs = dict(zip(bundle.ids, bundle.attributes, strict=True))
    view = bundle.catalog_view("hybrid")
    cat = LoadedCatalog(
        name=EmbeddingModelName.SIGLIP2_BASE,
        view=view,
        summaries={},
        families={i: family_key(a.brand, a.display_name) for i, a in attrs.items()},
    )

    def of(category: str, words: tuple[str, ...] = ()) -> list[str]:
        return [
            i
            for i in bundle.ids
            if attrs[i].category == category
            and (not words or any(w in (attrs[i].display_name or "").lower() for w in words))
        ]

    def counts(ids: list[str]) -> dict[str, int]:
        return dict(Counter(attrs[i].category for i in ids[:12]).most_common())

    out: list[dict[str, Any]] = []
    for name in args.strategies:
        strategy = registry.create(name)
        lamps, rugs, others = of("lamp")[:6], of("rug")[:2], (of("bed") + of("table"))[:2]
        st = strategy.init_state(view, 11)
        for i in lamps[:3]:
            st = strategy.update(st, SwipeEvent(item_id=i, verdict=SwipeVerdict.LIKE))
        st = strategy.update(
            st, PairEvent(left_id=rugs[0], right_id=others[0], outcome=PairOutcome.LEFT)
        )
        st = strategy.update(
            st, PairEvent(left_id=rugs[1], right_id=lamps[3], outcome=PairOutcome.BOTH)
        )
        st = strategy.update(
            st,
            GridEvent(shown_ids=(lamps[4], lamps[5], others[1]), picked_ids=(lamps[4], lamps[5])),
        )
        sessions = {"lights_rugs": st}
        st = strategy.init_state(view, 7)
        for c in ("table", "bed", "rug", "cabinet", "chair", "shelving", "chair"):
            for i in of(c, WOOD)[:2]:
                st = strategy.update(st, SwipeEvent(item_id=i, verdict=SwipeVerdict.LIKE))
        passes = 0
        for _ in range(6):
            ids, _ms = _page(strategy, st, cat, coverage=True)
            for i in ids:
                if attrs[i].category == "chair" and passes < 7:
                    st = strategy.update(st, FeedEvent(item_id=i, verdict=FeedVerdict.DISLIKE))
                    passes += 1
        sessions[f"wood_{passes}_chair_passes"] = st
        for label, state in sessions.items():
            before, ms_before = _page(strategy, state, cat, coverage=False)
            after, ms_after = _page(strategy, state, cat, coverage=True)
            out.append(
                {
                    "strategy": name,
                    "session": label,
                    "groups": serving.liked_groups(state, cat),
                    "first12_without_coverage": counts(before),
                    "first12_with_coverage": counts(after),
                    "ms_without": round(ms_before, 1),
                    "ms_with": round(ms_after, 1),
                }
            )
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
