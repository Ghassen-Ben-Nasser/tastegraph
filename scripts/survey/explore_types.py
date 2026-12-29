"""Exploratory pass over ABO listings: product_type counts, key coverage, languages.

Usage (from repo root):
    python3 -I scripts/survey/explore_types.py data/raw/abo/listings/metadata
"""

from __future__ import annotations

import collections
import gzip
import json
import pathlib
import sys


def iter_listings(meta_dir: pathlib.Path):
    for path in sorted(meta_dir.glob("listings_*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                yield json.loads(line)


def main() -> None:
    meta_dir = pathlib.Path(sys.argv[1])
    n = 0
    types: collections.Counter[str] = collections.Counter()
    keys: collections.Counter[str] = collections.Counter()
    domains: collections.Counter[str] = collections.Counter()
    name_langs: collections.Counter[str] = collections.Counter()
    for rec in iter_listings(meta_dir):
        n += 1
        for k in rec:
            keys[k] += 1
        pts = rec.get("product_type") or [{"value": "<none>"}]
        types[pts[0]["value"]] += 1
        domains[rec.get("domain_name", "<none>")] += 1
        for nm in rec.get("item_name", []):
            name_langs[nm.get("language_tag", "<none>")] += 1
    print("total_listings", n)
    print("distinct_product_types", len(types))
    print("\n## keys")
    for k, c in keys.most_common():
        print(f"{k}\t{c}")
    print("\n## domains")
    for k, c in domains.most_common():
        print(f"{k}\t{c}")
    print("\n## item_name language tags")
    for k, c in name_langs.most_common():
        print(f"{k}\t{c}")
    print("\n## product_types")
    for k, c in types.most_common():
        print(f"{k}\t{c}")


if __name__ == "__main__":
    main()
