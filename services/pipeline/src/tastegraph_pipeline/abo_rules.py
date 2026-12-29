"""ABO inclusion, routing and attribute-bucket rules (ADR-0001). Standard library only.

This module is the single source of truth for which ABO listings Tastegraph uses. It is shared
by the pipeline ``ingest`` stage and by ``scripts/survey/abo_survey.py`` (which imports it so the
Phase 0 survey numbers and the pipeline can never drift apart). It must stay stdlib-only so the
survey can still run under ``python3 -I`` without the workspace virtualenv.
"""

from __future__ import annotations

import gzip
import json
import pathlib
import re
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

SUPER_CATEGORIES: tuple[str, ...] = (
    "seating",
    "tables",
    "beds",
    "storage",
    "lighting",
    "rugs",
    "decor",
)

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

MAX_VARIANTS_PER_FAMILY = 2
"""ADR-0001 dedupe step 4: at most two colour variants per brand + name family."""


def iter_listings(meta_dir: pathlib.Path) -> Iterator[Record]:
    """Yield every listing record from ``listings_*.json.gz`` in sorted file order."""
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
GLOBAL_EXCLUDE = re.compile(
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
    """Return ``(subcategory, super_category)``; ``("", "")`` for non-candidate types and
    ``(..., "exclude")`` for excluded candidates."""
    if name_en and GLOBAL_EXCLUDE.search(name_en.lower()):
        return ("global_exclude", "exclude")
    for group, types in TYPE_GROUPS.items():
        if ptype in types:
            if group == "generic":
                return classify_generic(name_en)
            return (ptype.lower(), group)
    return ("", "")


def family_key(name: str | None, brand: str | None, color_en: str | None) -> str:
    """Variant family: same brand + item_name with the English colour string removed."""
    low = (name or "").lower()
    color = (color_en or "").lower().strip()
    if color and len(color) >= 3:
        low = low.replace(color, " ")
    low = re.sub(r"[^a-z0-9 ]+", " ", low)
    low = re.sub(r"\s+", " ", low).strip()
    return f"{(brand or '').lower()}|{low}"


def all_candidate_types() -> set[str]:
    return {t for ts in TYPE_GROUPS.values() for t in ts} | set(REJECTED_TYPES)
