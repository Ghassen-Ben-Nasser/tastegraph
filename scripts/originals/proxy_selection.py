"""Build a *proxy* of the catalog selection to size the originals download before the real
pipeline selection exists, and report the originals' pixel dimensions.

It applies the Phase 0 survey's inclusion rules (ADR-0001; ``tastegraph_pipeline.abo_rules``):
candidate product type, not rejected, super-category not excluded, English ``item_name``,
a ``main_image_id``, unique ``item_id``, unique ``main_image_id``, at most
``MAX_VARIANTS_PER_FAMILY`` colour variants per family, then ``PROPOSED_CAPS`` per
super-category (a seeded uniform sample within each over-cap category). The real pipeline adds
image-quality filters and embedding dedupe, so its selection is a subset of a pool like this.

Writes one image id per line to ``--out`` (feed it to ``fetch_selected.py --dry-run`` for the
exact byte total) and prints dimension statistics from ``images.csv.gz`` (which records the
*original* height/width).

Usage (repository root; needs the workspace venv for ``tastegraph_pipeline``):

    uv run python -I scripts/originals/proxy_selection.py \\
        --out data/derived/originals_index/proxy_selection.txt
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import statistics
import sys
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from fetch_selected import DEFAULT_IMAGES_CSV, load_images_csv

from tastegraph_pipeline import abo_rules

DEFAULT_LISTINGS = pathlib.Path("data/raw/abo/listings/metadata")


def build_pool(records: Any) -> list[dict[str, str]]:
    """Survey-equivalent candidate pool (before category caps), in input order."""
    candidate = abo_rules.all_candidate_types()
    pool: list[dict[str, str]] = []
    seen_items: set[str] = set()
    seen_imgs: set[str] = set()
    families: collections.Counter[str] = collections.Counter()
    for rec in records:
        ptype = abo_rules.product_type(rec)
        if ptype not in candidate or ptype in abo_rules.REJECTED_TYPES:
            continue
        name = abo_rules.english_value(rec, "item_name")
        _sub, sup = abo_rules.super_category(ptype, name)
        if sup in ("", "exclude") or name is None:
            continue
        mimg = rec.get("main_image_id")
        iid = str(rec.get("item_id", ""))
        if not mimg or iid in seen_items:
            continue
        seen_items.add(iid)
        if mimg in seen_imgs:
            continue
        seen_imgs.add(mimg)
        fam = abo_rules.family_key(
            name, abo_rules.english_value(rec, "brand"), abo_rules.english_value(rec, "color")
        )
        if families[fam] >= abo_rules.MAX_VARIANTS_PER_FAMILY:
            continue
        families[fam] += 1
        pool.append({"item_id": iid, "main_image_id": str(mimg), "super": sup})
    return pool


def apply_caps(pool: list[dict[str, str]], caps: dict[str, int], seed: int) -> list[dict[str, str]]:
    by_super: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for row in pool:
        by_super[row["super"]].append(row)
    rng = random.Random(seed)
    out: list[dict[str, str]] = []
    for sup in sorted(by_super):
        rows = by_super[sup]
        cap = caps.get(sup, 0)
        out.extend(rows if len(rows) <= cap else rng.sample(rows, cap))
    return out


def dim_stats(long_edges: list[int]) -> dict[str, object]:
    if not long_edges:
        return {"n": 0}
    qs = statistics.quantiles(long_edges, n=20)
    n = len(long_edges)
    return {
        "n": n,
        "long_edge_median": int(statistics.median(long_edges)),
        "long_edge_p05": int(qs[0]),
        "long_edge_p95": int(qs[-1]),
        "pct_long_edge_gt_256": round(100 * sum(e > 256 for e in long_edges) / n, 1),
        "pct_long_edge_ge_640": round(100 * sum(e >= 640 for e in long_edges) / n, 1),
        "pct_long_edge_ge_1024": round(100 * sum(e >= 1024 for e in long_edges) / n, 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--listings", type=pathlib.Path, default=DEFAULT_LISTINGS)
    ap.add_argument("--images-csv", type=pathlib.Path, default=DEFAULT_IMAGES_CSV)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    pool = build_pool(abo_rules.iter_listings(args.listings))
    selected = apply_caps(pool, abo_rules.PROPOSED_CAPS, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(f"{r['main_image_id']}\n" for r in selected), encoding="utf-8")

    metas = load_images_csv(args.images_csv, {r["main_image_id"] for r in selected})
    edges = [max(m.width, m.height) for m in metas.values()]
    report = {
        "pool_before_caps": len(pool),
        "selected": len(selected),
        "per_super": dict(collections.Counter(r["super"] for r in selected).most_common()),
        "found_in_images_csv": len(metas),
        "original_dims": dim_stats(edges),
        "out": str(args.out),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
