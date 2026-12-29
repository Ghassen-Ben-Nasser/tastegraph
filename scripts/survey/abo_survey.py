"""Survey of ABO listings metadata for the Tastegraph catalog.

Reads the 16 gzipped NDJSON listing files and reports, for furniture / lighting / decor /
rug / storage candidates:

* total listings, item_id uniqueness, main_image_id sharing (duplicates across
  marketplaces / languages / variants),
* counts per product_type,
* keyword sub-classification of the generic types (HOME, HOME_FURNITURE_AND_DECOR,
  FURNITURE, OUTDOOR_LIVING, HOME_BED_AND_BATH) using the English item_name,
* attribute coverage (material, color, style, brand, ...) per type,
* English item_name availability, main_image_id / spin / 3D coverage,
* the proposed inclusion list with caps and the resulting expected item count
  before image-quality filtering.

Only the standard library is used (the shared rules module
`services/pipeline/src/tastegraph_pipeline/abo_rules.py` is stdlib-only too).
Run with an isolated interpreter (the data is untrusted):

    python3 -I scripts/survey/abo_survey.py data/raw/abo/listings/metadata \
        --out docs/data/abo_survey_output.json

The JSON written to --out is the source of every number in docs/data/abo_survey.md.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
from typing import Any

# The inclusion / routing / bucket rules live in the pipeline package (single source of truth,
# stdlib-only) so the survey and `tastegraph-pipeline ingest` can never drift apart.
_PIPELINE_SRC = pathlib.Path(__file__).resolve().parents[2] / "services" / "pipeline" / "src"
if str(_PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_SRC))

from tastegraph_pipeline.abo_rules import (  # noqa: E402
    ATTRS,
    KEYWORD_RULES,
    MATERIAL_BUCKETS,
    MULTILINGUAL_ATTRS,
    PROPOSED_CAPS,
    REJECTED_TYPES,
    STYLE_VOCAB,
    TYPE_GROUPS,
    any_value,
    clean_material,
    color_standardized,
    english_value,
    iter_listings,
    material_bucket,
    product_type,
    style_bucket,
    super_category,
)
from tastegraph_pipeline.abo_rules import family_key as _family_key  # noqa: E402

Record = dict[str, Any]


def pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 1) if den else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("meta_dir", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    total = 0
    item_id_counts: collections.Counter[str] = collections.Counter()
    main_img_items: dict[str, set[str]] = collections.defaultdict(set)
    all_candidate_types = {t for ts in TYPE_GROUPS.values() for t in ts} | set(REJECTED_TYPES)

    per_type: dict[str, dict[str, Any]] = {}
    generic_sub: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    generic_unmatched_samples: dict[str, list[str]] = collections.defaultdict(list)
    generic_sub_samples: dict[str, list[str]] = collections.defaultdict(list)

    # Candidate pool rows for the inclusion simulation.
    pool: list[dict[str, Any]] = []

    style_values: collections.Counter[str] = collections.Counter()
    material_values: collections.Counter[str] = collections.Counter()
    color_std_values: collections.Counter[str] = collections.Counter()
    color_std_present = 0
    furniture_listings = 0

    for rec in iter_listings(args.meta_dir):
        total += 1
        iid = rec.get("item_id", "")
        item_id_counts[iid] += 1
        mimg = rec.get("main_image_id")
        if mimg:
            main_img_items[mimg].add(iid)

        ptype = product_type(rec)
        if ptype not in all_candidate_types:
            continue
        name_en = english_value(rec, "item_name")
        st = per_type.setdefault(
            ptype,
            {
                "listings": 0,
                "item_ids": set(),
                "english_name": 0,
                "main_image": 0,
                "other_images": 0,
                "spin": 0,
                "model_3d": 0,
                "attr_any": collections.Counter(),
                "attr_en": collections.Counter(),
                "domains": collections.Counter(),
            },
        )
        st["listings"] += 1
        st["item_ids"].add(iid)
        st["english_name"] += int(name_en is not None)
        st["main_image"] += int(bool(mimg))
        st["other_images"] += int(bool(rec.get("other_image_id")))
        st["spin"] += int(bool(rec.get("spin_id")))
        st["model_3d"] += int(bool(rec.get("3dmodel_id")))
        st["domains"][rec.get("domain_name", "<none>")] += 1
        for a in ATTRS:
            if any_value(rec, a):
                st["attr_any"][a] += 1
            if a in MULTILINGUAL_ATTRS and english_value(rec, a) is not None:
                st["attr_en"][a] += 1

        if ptype in REJECTED_TYPES:
            continue
        sub, sup = super_category(ptype, name_en)
        if ptype in TYPE_GROUPS["generic"]:
            generic_sub[ptype][f"{sup}/{sub}"] += 1
            if sub == "unmatched" and len(generic_unmatched_samples[ptype]) < 25:
                generic_unmatched_samples[ptype].append(name_en or "")
            key = f"{ptype}:{sup}/{sub}"
            if len(generic_sub_samples[key]) < 4 and name_en:
                generic_sub_samples[key].append(name_en[:110])
        if sup in ("", "exclude"):
            continue
        furniture_listings += 1
        sv = english_value(rec, "style")
        if sv:
            style_values[sv.strip().lower()] += 1
        mv = english_value(rec, "material")
        if mv:
            material_values[mv.strip().lower()] += 1
        has_std = False
        for c in rec.get("color") or []:
            for s in c.get("standardized_values") or []:
                color_std_values[str(s).lower()] += 1
                has_std = True
        color_std_present += int(has_std)
        pool.append(
            {
                "item_id": iid,
                "main_image_id": mimg,
                "ptype": ptype,
                "super": sup,
                "sub": sub,
                "english": name_en is not None,
                "domain": rec.get("domain_name"),
                "brand": english_value(rec, "brand"),
                "name": name_en,
                "color_en": english_value(rec, "color"),
                "color_std": color_standardized(rec),
                "material_en": clean_material(
                    english_value(rec, "material"), english_value(rec, "brand")
                ),
                "material_raw_stone_leak": (english_value(rec, "material") or "").strip().lower()
                == "stone"
                and (english_value(rec, "brand") or "").lower().startswith("stone"),
                "material_any": any_value(rec, "material"),
                "style_en": english_value(rec, "style"),
                "has_3d": bool(rec.get("3dmodel_id")),
                "has_spin": bool(rec.get("spin_id")),
                "n_other_images": len(rec.get("other_image_id") or []),
            }
        )

    # ---------------- global duplicate statistics ----------------
    dup_item_ids = {k: v for k, v in item_id_counts.items() if v > 1}
    shared_imgs = {k: v for k, v in main_img_items.items() if len(v) > 1}
    global_stats = {
        "total_listings": total,
        "unique_item_ids": len(item_id_counts),
        "item_ids_listed_more_than_once": len(dup_item_ids),
        "max_listings_per_item_id": max(item_id_counts.values()) if item_id_counts else 0,
        "unique_main_image_ids": len(main_img_items),
        "main_image_ids_shared_by_multiple_item_ids": len(shared_imgs),
        "item_ids_involved_in_shared_main_images": len(set().union(*shared_imgs.values()))
        if shared_imgs
        else 0,
    }

    # ---------------- inclusion simulation ----------------
    funnel: dict[str, Any] = {"candidate_listings": len(pool)}
    step = [r for r in pool if r["english"]]
    funnel["with_english_name"] = len(step)
    step = [r for r in step if r["main_image_id"]]
    funnel["with_main_image"] = len(step)
    seen_ids: set[str] = set()
    dedup: list[dict[str, Any]] = []
    for r in step:
        if r["item_id"] in seen_ids:
            continue
        seen_ids.add(r["item_id"])
        dedup.append(r)
    funnel["unique_item_id"] = len(dedup)
    seen_imgs: set[str] = set()
    dedup2: list[dict[str, Any]] = []
    for r in dedup:
        if r["main_image_id"] in seen_imgs:
            continue
        seen_imgs.add(r["main_image_id"])
        dedup2.append(r)
    funnel["unique_main_image_id"] = len(dedup2)

    # variant families: same brand + item_name with the English colour string removed
    def family_key(r: dict[str, Any]) -> str:
        return _family_key(r["name"], r["brand"], r["color_en"])

    families: dict[str, int] = collections.Counter(family_key(r) for r in dedup2)
    funnel["variant_families_brand_name_minus_color"] = len(families)
    funnel["families_with_more_than_one_member"] = sum(1 for v in families.values() if v > 1)

    per_super_pre_cap: collections.Counter[str] = collections.Counter(r["super"] for r in dedup2)
    per_sub_pre_cap: collections.Counter[str] = collections.Counter(
        f"{r['super']}/{r['sub']}" for r in dedup2
    )
    per_super_after_cap = {
        s: min(per_super_pre_cap.get(s, 0), cap) for s, cap in PROPOSED_CAPS.items()
    }
    # Family-level cap: max 2 colour variants per family, applied before category caps.
    fam_seen: collections.Counter[str] = collections.Counter()
    fam_capped: list[dict[str, Any]] = []
    for r in dedup2:
        k = family_key(r)
        if fam_seen[k] >= 2:
            continue
        fam_seen[k] += 1
        fam_capped.append(r)
    funnel["after_max_2_variants_per_family"] = len(fam_capped)
    per_super_fam = collections.Counter(r["super"] for r in fam_capped)
    per_super_fam_after_cap = {
        s: min(per_super_fam.get(s, 0), cap) for s, cap in PROPOSED_CAPS.items()
    }
    funnel["after_family_and_category_caps"] = sum(per_super_fam_after_cap.values())
    funnel["domains_of_kept"] = collections.Counter(r["domain"] for r in dedup2).most_common(12)

    # ---------------- attribute usability on the deduplicated pool ----------------
    def coverage(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        mat_b = collections.Counter(material_bucket(r["material_en"]) for r in rows)
        brands = collections.Counter(r["brand"] or "<none>" for r in rows)
        styles = collections.Counter((r["style_en"] or "").strip().lower() for r in rows)
        colors = collections.Counter(r["color_std"] for r in rows if r["color_std"])
        return {
            "n": n,
            "brand_en_pct": pct(sum(1 for r in rows if r["brand"]), n),
            "material_en_pct": pct(sum(1 for r in rows if r["material_en"]), n),
            "material_any_lang_pct": pct(sum(1 for r in rows if r["material_any"]), n),
            "material_stone_brand_leak_dropped": sum(
                1 for r in rows if r["material_raw_stone_leak"]
            ),
            "material_bucket_counts": {str(k): v for k, v in mat_b.most_common()},
            "color_en_pct": pct(sum(1 for r in rows if r["color_en"]), n),
            "color_standardized_pct": pct(sum(1 for r in rows if r["color_std"]), n),
            "color_standardized_distinct": len(colors),
            "top_color_standardized": colors.most_common(20),
            "style_en_pct": pct(sum(1 for r in rows if r["style_en"]), n),
            "style_en_distinct": len([k for k in styles if k]),
            "style_vocab_pct": pct(sum(1 for r in rows if style_bucket(r["style_en"])), n),
            "style_vocab_counts": dict(
                collections.Counter(
                    style_bucket(r["style_en"]) for r in rows if style_bucket(r["style_en"])
                ).most_common()
            ),
            "interpretable_attr_count_hist": dict(
                sorted(
                    collections.Counter(
                        int(material_bucket(r["material_en"]) not in (None, "other"))
                        + int(bool(r["color_std"]) and r["color_std"] not in ("multi",))
                        + int(style_bucket(r["style_en"]) is not None)
                        for r in rows
                    ).items()
                )
            ),
            "top_style_en": [kv for kv in styles.most_common(25) if kv[0]],
            "distinct_brands": len(brands),
            "top_brands": brands.most_common(20),
            "top10_brand_share_pct": pct(sum(c for _, c in brands.most_common(10)), n),
            "has_3d_pct": pct(sum(1 for r in rows if r["has_3d"]), n),
            "has_spin_pct": pct(sum(1 for r in rows if r["has_spin"]), n),
            "median_other_images": sorted(r["n_other_images"] for r in rows)[n // 2] if n else 0,
        }

    pool_coverage = coverage(fam_capped)

    # ---------------- feasibility of attribute-defined hidden tastes (ADR-0007) -------------
    def attr_tokens(r: dict[str, Any]) -> dict[str, str]:
        out: dict[str, str] = {}
        mb = material_bucket(r["material_en"])
        if mb not in (None, "other"):
            out["material"] = str(mb)
        col = r["color_std"]
        if col and col not in ("multi", "multi-colored"):
            out["color"] = "grey" if col == "gray" else col
        sb = style_bucket(r["style_en"])
        if sb:
            out["style"] = sb
        if r["brand"]:
            out["brand"] = r["brand"]
        return out

    min_support = 30
    toks = [attr_tokens(r) for r in fam_capped]
    single: collections.Counter[str] = collections.Counter()
    pairs: collections.Counter[str] = collections.Counter()
    triples: collections.Counter[str] = collections.Counter()
    for t in toks:
        items = sorted(f"{k}={v}" for k, v in t.items())
        visual = [x for x in items if not x.startswith("brand=")]
        single.update(items)
        for i in range(len(visual)):
            for j in range(i + 1, len(visual)):
                pairs[f"{visual[i]} & {visual[j]}"] += 1
                for k in range(j + 1, len(visual)):
                    triples[f"{visual[i]} & {visual[j]} & {visual[k]}"] += 1
    feasibility = {
        "min_support": min_support,
        "pool_n": len(fam_capped),
        "single_values_with_support": {
            f: sum(1 for k, v in single.items() if k.startswith(f + "=") and v >= min_support)
            for f in ("material", "color", "style", "brand")
        },
        "visual_pairs_with_support": sum(1 for v in pairs.values() if v >= min_support),
        "visual_triples_with_support": sum(1 for v in triples.values() if v >= min_support),
        "top_visual_pairs": pairs.most_common(15),
        "top_visual_triples": triples.most_common(10),
        "items_with_any_visual_attr": sum(1 for t in toks if any(k != "brand" for k in t)),
    }
    pool_coverage_by_super = {
        s: coverage([r for r in fam_capped if r["super"] == s]) for s in PROPOSED_CAPS
    }
    for s_cov in pool_coverage_by_super.values():
        for k in ("top_brands", "top_style_en", "top_color_standardized"):
            s_cov[k] = s_cov[k][:8]

    # ---------------- serialise ----------------
    types_out = {}
    for t, st in sorted(per_type.items(), key=lambda kv: -kv[1]["listings"]):
        n = st["listings"]
        types_out[t] = {
            "listings": n,
            "unique_item_ids": len(st["item_ids"]),
            "english_name_pct": pct(st["english_name"], n),
            "main_image_pct": pct(st["main_image"], n),
            "other_images_pct": pct(st["other_images"], n),
            "spin_count": st["spin"],
            "model_3d_count": st["model_3d"],
            "attr_any_pct": {a: pct(st["attr_any"][a], n) for a in ATTRS},
            "attr_english_pct": {a: pct(c, n) for a, c in sorted(st["attr_en"].items())},
            "top_domains": st["domains"].most_common(5),
            "rejected_reason": REJECTED_TYPES.get(t),
        }

    out = {
        "global": global_stats,
        "types": types_out,
        "generic_subclassification": {k: dict(v.most_common()) for k, v in generic_sub.items()},
        "generic_unmatched_samples": generic_unmatched_samples,
        "generic_sub_samples": generic_sub_samples,
        "funnel": funnel,
        "per_super_pre_cap": dict(per_super_pre_cap.most_common()),
        "per_sub_pre_cap": dict(per_sub_pre_cap.most_common()),
        "proposed_caps": PROPOSED_CAPS,
        "per_super_after_cap_no_family_cap": per_super_after_cap,
        "per_super_after_family_cap": dict(per_super_fam.most_common()),
        "per_super_after_family_and_category_caps": per_super_fam_after_cap,
        "furniture_pool_listings": furniture_listings,
        "furniture_color_standardized_present": color_std_present,
        "top_style_values_en": style_values.most_common(40),
        "top_material_values_en": material_values.most_common(40),
        "top_color_standardized_values": color_std_values.most_common(30),
        "pool_attribute_coverage": pool_coverage,
        "attribute_taste_feasibility": feasibility,
        "pool_attribute_coverage_by_super": pool_coverage_by_super,
        "material_buckets": MATERIAL_BUCKETS,
        "style_vocab": STYLE_VOCAB,
        "keyword_rules": [[s, p, r] for s, p, r in KEYWORD_RULES],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"global": global_stats, "funnel": funnel}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
