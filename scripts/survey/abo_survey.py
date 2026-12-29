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

Only the standard library is used. Run with an isolated interpreter (the data is untrusted):

    python3 -I scripts/survey/abo_survey.py data/raw/abo/listings/metadata \
        --out docs/data/abo_survey_output.json

The JSON written to --out is the source of every number in docs/data/abo_survey.md.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import pathlib
import re
import sys
from collections.abc import Iterator
from typing import Any

Record = dict[str, Any]

# --------------------------------------------------------------------------------------
# Candidate product types, grouped into the Tastegraph super-categories.
# "generic" types are mixed bags; they are routed to a super-category by item_name keyword.
# --------------------------------------------------------------------------------------
TYPE_GROUPS: dict[str, list[str]] = {
    "seating": ["CHAIR", "SOFA", "OTTOMAN", "STOOL_SEATING", "BENCH", "BEAN_BAG_CHAIR"],
    "tables": ["TABLE", "DESK"],
    "beds": ["BED", "BED_FRAME", "HEADBOARD"],
    "storage": [
        "SHELF",
        "CABINET",
        "DRESSER",
        "STORAGE_DRAWER",
        "AV_FURNITURE",
        "MEDIA_STORAGE",
        "CLOTHES_RACK",
        "STORAGE_RACK",
        "JEWELRY_STORAGE",
    ],
    "lighting": ["LAMP", "LIGHT_FIXTURE", "HOME_LIGHTING_AND_LAMPS", "STRING_LIGHT"],
    "rugs": ["RUG"],
    "decor": [
        "HOME_MIRROR",
        "VASE",
        "PLANTER",
        "WALL_ART",
        "CLOCK",
        "CANDLE_HOLDER",
        "PICTURE_FRAME",
        "BOOKEND",
        "FIGURINE",
        "SCULPTURE",
        "ARTIFICIAL_PLANT",
        "ARTIFICIAL_TREE",
        "BASKET",
        "PILLOW",
        "ROOM_DIVIDER",
        "FOUNTAIN",
    ],
    "generic": [
        "HOME",
        "HOME_FURNITURE_AND_DECOR",
        "FURNITURE",
        "OUTDOOR_LIVING",
        "HOME_BED_AND_BATH",
    ],
}

# Types inspected and explicitly rejected (functional, not aesthetic, or not furniture).
REJECTED_TYPES: dict[str, str] = {
    "LIGHT_BULB": "consumable; no visual aesthetic beyond the bulb",
    "HOME_LIGHTING_ACCESSORY": "parts / shades / cords",
    "FURNITURE_COVER": "slipcovers; image shows a cover, not a piece",
    "FURNITURE_LINER": "liners",
    "RUG_PAD": "under-rug pad",
    "MATTRESS": "no visible design language",
    "AIR_MATTRESS": "no visible design language",
    "CURTAIN": "textile, out of scope for a furniture demo",
    "WINDOW_SHADE": "textile, out of scope",
    "STORAGE_HOOK": "hardware",
    "STORAGE_BOX": "mostly plastic bins",
    "STORAGE_BAG": "mostly bags",
    "TRASH_CAN": "utility",
    "LAUNDRY_HAMPER": "utility",
    "DRYING_RACK": "utility",
    "CANDLE": "consumable",
}

# Keyword router for generic types (first match wins; order matters: specific before broad).
KEYWORD_RULES: list[tuple[str, str, str]] = [
    # (subcategory, super-category, regex on lower-cased English item_name)
    ("exclude_swatch", "exclude", r"\bswatch(es)?\b"),
    (
        "exclude_textile",
        "exclude",
        r"\b(sheet sets?|fitted sheets?|flat sheets?|sheets|duvets?|comforters?|quilts?|"
        r"bedspreads?|pillow ?cases?|shams?|towels?|wash ?cloths?|bath mats?|"
        r"shower curtains?|blankets?|mattress(es)?|mattress toppers?|mattress protectors?|"
        r"curtains?|drapes?|valances?|tablecloths?|placemats?|napkins?|slipcovers?|"
        r"sofa covers?|chair covers?|aprons?|oven gloves?)\b",
    ),
    (
        "exclude_kitchen",
        "exclude",
        r"\b(mugs?|cups?|plates?|dinnerware|cookware|pans?|knife|knives|cutlery|"
        r"flatware|glassware|tumblers?|kettles?|containers?|lunch|soap dish)\b",
    ),
    (
        "exclude_utility",
        "exclude",
        r"\b(hangers?|hooks?|bins?|trash|waste|hampers?|organi[sz]ers?|caddy|caddies|liners?|"
        r"bulbs?|batter(y|ies)|adapters?|cables?|chargers?|mounts?|brackets?|hardware|screws?|"
        r"wall plates?|switch plates?|door ?mats?|latch(es)?|storage box(es)?|pouch(es)?|"
        r"airer|dryer|hose|nozzle|stakes?|umbrellas?|heaters?|tools?|photo albums?|"
        r"scrapbooks?|wall stickers?|decals?)\b",
    ),
    (
        "sofa",
        "seating",
        r"\b(sofas?|couch(es)?|loveseats?|love seats?|sectionals?|futons?|settees?|chaises?)\b",
    ),
    ("ottoman_stool", "seating", r"\b(ottomans?|poufs?|pouffes?|footstools?|stools?)\b"),
    ("bench", "seating", r"\bbench(es)?\b"),
    (
        "chair",
        "seating",
        r"\b(chairs?|armchairs?|recliners?|rockers?|seats?|lounge sets?|dining sets?)\b",
    ),
    (
        "headboard_bed",
        "beds",
        r"\b(headboards?|bed ?frames?|platform beds?|bunk beds?|daybeds?|beds?)\b",
    ),
    ("desk", "tables", r"\bdesks?\b"),
    ("table", "tables", r"\b(tables?|nightstands?|night stands?|bedside|carts?|trolley)\b"),
    (
        "dresser_cabinet",
        "storage",
        r"\b(dressers?|chest of drawers|cabinets?|sideboards?|buffets?|credenzas?|armoires?|"
        r"wardrobes?|cupboards?|tv stands?|media consoles?|consoles?)\b",
    ),
    (
        "shelf",
        "storage",
        r"\b(shelf|shelves|shelving|bookcases?|bookshelf|bookshelves|etageres?|racks?)\b",
    ),
    (
        "lighting",
        "lighting",
        r"\b(lamps?|lights?|lighting|chandeliers?|pendants?|sconces?|lanterns?|fixtures?)\b",
    ),
    ("rug", "rugs", r"\b(rugs?|carpets?|runners?)\b"),
    ("mirror", "decor", r"\bmirrors?\b"),
    ("vase_planter", "decor", r"\b(vases?|planters?|plant pots?|flower pots?|pots?)\b"),
    (
        "wall_art",
        "decor",
        r"\b(wall art|canvas|prints?|posters?|paintings?|wall decor|wall sculptures?|"
        r"tapestr(y|ies)|murals?|blueprints?)\b",
    ),
    ("clock", "decor", r"\bclocks?\b"),
    ("candle_holder", "decor", r"\b(candle holders?|candleholders?|candlesticks?)\b"),
    ("frame", "decor", r"\b(picture frames?|photo frames?|frames?)\b"),
    (
        "decor_object",
        "decor",
        r"\b(sculptures?|figurines?|statues?|decorative|bookends?|trays?|baskets?|bowls?)\b",
    ),
    ("cushion", "decor", r"\b(throw[- ]pillows?|cushions?|pillows?)\b"),
]
_COMPILED_RULES = [(sub, sup, re.compile(rx)) for sub, sup, rx in KEYWORD_RULES]

ATTRS = [
    "brand",
    "material",
    "color",
    "color_code",
    "style",
    "fabric_type",
    "finish_type",
    "item_shape",
    "pattern",
    "item_dimensions",
    "item_keywords",
    "bullet_point",
    "node",
]

MULTILINGUAL_ATTRS = frozenset(
    {"brand", "material", "color", "style", "fabric_type", "finish_type", "item_shape", "pattern"}
)

# Proposed caps per super-category (applied after English + image + dedupe filters).
PROPOSED_CAPS: dict[str, int] = {
    "seating": 1800,
    "tables": 900,
    "beds": 500,
    "storage": 700,
    "lighting": 900,
    "rugs": 600,
    "decor": 1200,
}


def iter_listings(meta_dir: pathlib.Path) -> Iterator[Record]:
    for path in sorted(meta_dir.glob("listings_*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                yield json.loads(line)


def product_type(rec: Record) -> str:
    pts = rec.get("product_type") or []
    if isinstance(pts, list) and pts:
        return str(pts[0].get("value", "<none>"))
    if isinstance(pts, str):
        return pts
    return "<none>"


def english_value(rec: Record, key: str) -> str | None:
    """First value of a multilingual field whose language_tag starts with 'en_'."""
    for entry in rec.get(key) or []:
        if isinstance(entry, dict) and str(entry.get("language_tag", "")).startswith("en_"):
            val = entry.get("value")
            if val:
                return str(val)
    return None


def any_value(rec: Record, key: str) -> bool:
    val = rec.get(key)
    if val is None:
        return False
    if isinstance(val, list | dict | str):
        return len(val) > 0
    return True


def classify_generic(name_en: str | None) -> tuple[str, str]:
    if not name_en:
        return ("no_english_name", "exclude")
    low = name_en.lower()
    for sub, sup, rx in _COMPILED_RULES:
        if rx.search(low):
            return (sub, sup)
    return ("unmatched", "exclude")


# Applied to every candidate type: fabric swatches and covers sold without the piece.
_GLOBAL_EXCLUDE = re.compile(
    r"\bswatch(es)?\b|\bbean bag covers?\b|\bcovers? without beans\b|\bslipcovers?\b"
)

# Coarse material vocabulary used to measure how usable `material` is as ground truth.
MATERIAL_BUCKETS: list[tuple[str, str]] = [
    ("rattan_wicker", r"rattan|wicker|cane|seagrass|jute|bamboo"),
    ("leather", r"leather"),
    ("velvet", r"velvet"),
    (
        "wood",
        r"wood|oak|walnut|pine|acacia|mango|teak|birch|beech|mdf|particle ?board|"
        r"plywood|engineered|rubberwood|ash|elm|veneer",
    ),
    ("metal", r"metal|steel|iron|alumin|brass|copper|chrome"),
    ("glass", r"glass"),
    ("stone_ceramic", r"marble|stone|ceramic|concrete|porcelain|terracotta|granite|resin"),
    ("plastic", r"plastic|polypropylene|acrylic|pvc|abs|polycarbonate"),
    (
        "fabric",
        r"fabric|polyester|cotton|linen|wool|textile|microfiber|chenille|boucle|"
        r"nylon|viscose|upholster|polyethylene|olefin|sisal",
    ),
]
_MATERIAL_RX = [(b, re.compile(rx)) for b, rx in MATERIAL_BUCKETS]


def material_bucket(value: str | None) -> str | None:
    if not value:
        return None
    low = value.lower()
    for bucket, rx in _MATERIAL_RX:
        if rx.search(low):
            return bucket
    return "other"


# Curated aesthetic vocabulary: the raw `style` field mixes styles with sub-types
# ("coffee table", "floor lamp", "0"); only these tokens count as an aesthetic style.
STYLE_VOCAB: list[tuple[str, str]] = [
    ("mid_century", r"mid[- ]?century"),
    ("industrial", r"industrial"),
    ("farmhouse_rustic", r"farmhouse|rustic|cottage|country"),
    ("traditional_classic", r"traditional|classic|antique|victorian|vintage|french"),
    ("bohemian", r"bohemian|boho|global|moroccan"),
    ("glam", r"glam|art deco|deco|luxe"),
    ("coastal", r"coastal|nautical|beach"),
    ("scandinavian_minimal", r"scandinavian|nordic|minimal"),
    ("transitional", r"transitional"),
    ("contemporary_modern", r"contemporary|modern"),
]
_STYLE_RX = [(b, re.compile(rx)) for b, rx in STYLE_VOCAB]


def style_bucket(value: str | None) -> str | None:
    if not value:
        return None
    low = value.lower()
    for bucket, rx in _STYLE_RX:
        if rx.search(low):
            return bucket
    return None


def color_standardized(rec: Record) -> str | None:
    """First standardized colour value from an English-tagged colour entry."""
    for c in rec.get("color") or []:
        if not str(c.get("language_tag", "")).startswith("en_"):
            continue
        for s in c.get("standardized_values") or []:
            return str(s).lower()
    return None


def clean_material(material_en: str | None, brand_en: str | None) -> str | None:
    """Drop the brand-leak artefact: material == 'stone' on 'Stone & Beam' listings."""
    if material_en is None:
        return None
    if material_en.strip().lower() == "stone" and (brand_en or "").lower().startswith("stone"):
        return None
    return material_en


def super_category(ptype: str, name_en: str | None) -> tuple[str, str]:
    if name_en and _GLOBAL_EXCLUDE.search(name_en.lower()):
        return ("global_exclude", "exclude")
    for group, types in TYPE_GROUPS.items():
        if ptype in types:
            if group == "generic":
                return classify_generic(name_en)
            return (ptype.lower(), group)
    return ("", "")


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
        name = (r["name"] or "").lower()
        color = (r["color_en"] or "").lower().strip()
        if color and len(color) >= 3:
            name = name.replace(color, " ")
        name = re.sub(r"[^a-z0-9 ]+", " ", name)
        name = re.sub(r"\s+", " ", name).strip()
        return f"{(r['brand'] or '').lower()}|{name}"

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
