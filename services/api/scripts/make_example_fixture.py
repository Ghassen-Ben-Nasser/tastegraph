"""Build (or check) the example-session fixture against a seeded catalog.

The landing page's "See an example result" clones a fresh session from
``services/api/src/tastegraph_api/example_fixture.json`` (``tastegraph_api.example``). This
script wrote that file from the real catalog (``pv2-af83dde02a35``, hybrid space), and checks
it: it folds the fixture into a fresh state of the served default strategy exactly as the API
does (``example.build_log``) and prints the profile's looks and the first recommendations.

The visitor it describes furnishes a living room: they like soft upholstered sofas (k-medoids
cluster 12, category ``sofa``) and globe / pendant ceiling lights (cluster 18,
``light_fixture``), and pass on outdoor wicker, rugs, wall art, beds and the like. Items are
taken nearest the centre of each group, so the pick is deterministic. 28 swipes, 12 pairs and
one grid of nine (the three stage targets, plus extra swipes so two looks form: QA3-X06).

``--auto`` builds the same visitor on any catalog (the CI e2e stack's synthetic one, review
QA-ER-01): the two largest k-medoids clusters are the liked looks, the others the passes, with
no category filter. ``--check`` exits 1 if fewer than two looks form, so CI fails loudly.

Usage (a seeded stack; owner or app role)::

    TASTEGRAPH_DATABASE_URL=postgresql+asyncpg://tastegraph:tastegraph@localhost:5432/tastegraph \\
        uv run python -I services/api/scripts/make_example_fixture.py --check
    ... make_example_fixture.py --write   # rewrite the fixture from the catalog
    ... make_example_fixture.py --write --auto --out <dir>/example_fixture.json   # any catalog
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from tastegraph_api.catalog_store import CatalogStore, LoadedCatalog
from tastegraph_api.db.engine import create_engine
from tastegraph_api.example import FIXTURE_PATH, build_log, load_fixture, plan
from tastegraph_api.schemas import EmbeddingModelName
from tastegraph_api.settings import Settings
from tastegraph_ml import create, event_to_dict
from tastegraph_ml.defaults import DEFAULT_DIVERSITY
from tastegraph_ml.types import GridEvent, PairEvent, PairOutcome, SwipeEvent, SwipeVerdict

FIXTURE_ID = "living-room-2026-12-31"
SEED = 20261231
LOOK_A = (12, "sofa")
LOOK_B = (18, "light_fixture")
PASS_CLUSTERS = (16, 25, 6, 14, 45, 33, 10, 29, 44, 3, 37, 8, 2, 19)
SWIPES = "AOBAOBBAOABOABBAOBAAOBOABBAO"
PAIRS = ("AO", "OB", "AB", "BO", "OA", "AO", "BA", "OB", "AO", "BO", "OA", "AB")
GRID = "AOBOOAOBO"
OUTCOME = {"AO": "left", "OA": "right", "BO": "left", "OB": "right", "AB": "both", "BA": "both"}


def _nearest(cat: LoadedCatalog, rows: np.ndarray[Any, Any], n: int) -> list[str]:
    emb = cat.view.embeddings[rows]
    centre = emb.mean(axis=0)
    centre /= np.linalg.norm(centre)
    order = rows[np.argsort(-(emb @ centre), kind="stable")]
    return [cat.view.item_ids[i] for i in order if cat.servable(cat.view.item_ids[i])][:n]


def _uses(look: str) -> int:
    """How many items of ``look`` (A, B or O) the visitor reacts to."""
    return SWIPES.count(look) + "".join(PAIRS).count(look) + GRID.count(look)


def _auto_clusters(cat: LoadedCatalog) -> tuple[int, int, tuple[int, ...]]:
    """Largest two clusters (ties: lower label) as the looks; the others, largest first."""
    labels = np.asarray(cat.view.cluster_labels)
    sizes = Counter(int(c) for c in labels if c >= 0)
    order = sorted(sizes, key=lambda c: (-sizes[c], c))
    if len(order) < 3 or sizes[order[1]] < max(_uses("A"), _uses("B")):
        raise SystemExit(f"--auto: clusters too small for the example ({dict(sizes)})")
    return order[0], order[1], tuple(order[2:])


def build_fixture(cat: LoadedCatalog, *, auto: bool = False) -> dict[str, Any]:
    """The fixture dict for ``cat`` (deterministic). ``auto``: pick the clusters from ``cat``."""
    labels = np.asarray(cat.view.cluster_labels)
    cats = np.asarray(cat.view.categories)
    if auto:
        look_a, look_b, passes = _auto_clusters(cat)
        rows_a, rows_b = np.where(labels == look_a)[0], np.where(labels == look_b)[0]
    else:
        passes = PASS_CLUSTERS
        rows_a = np.where((labels == LOOK_A[0]) & (cats == LOOK_A[1]))[0]
        rows_b = np.where((labels == LOOK_B[0]) & (cats == LOOK_B[1]))[0]
    pools = {"A": _nearest(cat, rows_a, 24), "B": _nearest(cat, rows_b, 24)}
    per_pass = max(3, -(-_uses("O") // max(1, len(passes))))
    others: list[str] = []
    for c in passes:
        others += _nearest(cat, np.where(labels == c)[0], per_pass)
    pools["O"] = [o for o in others if o not in pools["A"] and o not in pools["B"]]
    used = dict.fromkeys(pools, 0)

    def take(look: str) -> str:
        used[look] += 1
        return pools[look][used[look] - 1]

    reactions: list[Any] = []
    for look in SWIPES:
        liked = look != "O"
        verdict = SwipeVerdict.LIKE if liked else SwipeVerdict.DISLIKE
        reactions.append(SwipeEvent(take(look), verdict, 1600 if liked else 900))
    for p in PAIRS:
        reactions.append(PairEvent(take(p[0]), take(p[1]), PairOutcome(OUTCOME[p]), 2100))
    shown = [(look, take(look)) for look in GRID]
    picked = tuple(i for look, i in shown if look != "O")
    reactions.append(GridEvent(tuple(i for _, i in shown), picked, 7000))
    return {
        "id": FIXTURE_ID,
        "catalog": cat.view.projection_version,
        "seed": SEED,
        "reactions": [event_to_dict(e) for e in reactions],
    }


def report(cat: LoadedCatalog, store: CatalogStore, strategy_name: str, path: Path) -> int:
    """Print what the fixture at ``path`` gives on ``cat``; 1 if fewer than two looks form."""
    fixture = load_fixture(path)
    chosen = plan(fixture, cat.servable)
    strategy = create(strategy_name, label_vocabulary=store.label_vocabulary)
    state, log = build_log(strategy, cat.view, fixture.seed, chosen.reactions)
    profile = strategy.profile(state)
    print(
        f"fixture {fixture.id} (made on {fixture.catalog}, loaded {cat.view.projection_version}):"
        f" {chosen.applied} reactions applied, {chosen.skipped} skipped, {len(log)} log rows"
    )
    looks = [f for f in profile.facets if not f.muted]
    for f in looks:
        titles = [cat.summary(i).title[:32] for i in f.representative_item_ids[:3]]
        print(
            f"  look {f.label!r}: weight {f.weight:.2f}, {f.supporting_interactions} ints, {titles}"
        )
    recs, _ = strategy.recommend(state, 12, DEFAULT_DIVERSITY)
    counts = Counter(cat.view.categories[cat.view.index_of(r.item_id)] for r in recs)
    print(f"  first 12 recommendations by category: {dict(counts)}")
    return 0 if len(looks) >= 2 else 1


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--write", action="store_true", help="rewrite the fixture file")
    parser.add_argument("--check", action="store_true", help="print looks and recommendations")
    parser.add_argument("--out", type=Path, default=FIXTURE_PATH, help="fixture to write/check")
    parser.add_argument(
        "--auto", action="store_true", help="pick the looks from this catalog's clusters"
    )
    args = parser.parse_args()
    settings = Settings()
    store = CatalogStore(settings.embedding_space_map, settings.media_base_url)
    engine = create_engine(settings.database_url)
    try:
        await store.ensure_loaded(engine)
    finally:
        await engine.dispose()
    cat = store.get(EmbeddingModelName(settings.default_embedding))
    if cat is None:
        raise SystemExit(f"catalog {settings.default_embedding!r} is not loaded")
    if args.write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fixture = build_fixture(cat, auto=args.auto)
        args.out.write_text(json.dumps(fixture, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    if args.check or not args.write:
        return report(cat, store, settings.default_strategy, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
