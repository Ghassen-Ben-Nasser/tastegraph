"""Find the brand-leak artefact: English `material == "stone"` grouped by (product_type, brand).

python3 -I scripts/survey/stone_material_leak.py data/raw/abo/listings/metadata
"""

from __future__ import annotations

import collections
import gzip
import json
import pathlib
import sys


def main() -> None:
    meta_dir = pathlib.Path(sys.argv[1])
    groups: collections.Counter[tuple[str, str | None]] = collections.Counter()
    for path in sorted(meta_dir.glob("listings_*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                for m in rec.get("material", []):
                    if not str(m.get("language_tag", "")).startswith("en_"):
                        continue
                    if str(m.get("value", "")).strip().lower() == "stone":
                        brand = next((b.get("value") for b in rec.get("brand", [])), None)
                        groups[(rec["product_type"][0]["value"], brand)] += 1
                    break
    total = sum(groups.values())
    stone_brand = sum(c for (_, b), c in groups.items() if (b or "").lower().startswith("stone"))
    print(
        json.dumps(
            {"listings_material_stone_en": total, "of_which_brand_stone_and_beam": stone_brand}
        )
    )
    for (ptype, brand), c in groups.most_common(15):
        print(f"{ptype}\t{brand}\t{c}")


if __name__ == "__main__":
    main()
