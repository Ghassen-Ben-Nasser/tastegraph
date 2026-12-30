"""Catalog curation for the gallery look (Phase 2 review UX2-07, UX2-24). Standard library only.

Two rules, applied by the ingest stage after the ADR-0001 inclusion rules (``abo_rules`` stays
the frozen Phase 0 survey rule set, so the survey numbers do not move):

* **Exclusion** (:func:`exclusion_reason`): listings that are not a piece of furniture or decor
  someone would judge on looks, but slipped through the type groups or the keyword router:
  light bulbs, string / fairy lights, security / flood / motion-sensor lights, night lights,
  bedding sets (bed-in-a-bag, duvet / comforter / sheet sets), cushions, pads and covers,
  sleeping pillows (not decor throw pillows) and phone / tablet / monitor stands. The
  rule is a regex on the *head* of the display title (the text before a "with / for ..."
  clause, so "Floor Lamp with LED Bulb" and "Sofa with Cushions" stay) that only fires when no
  furniture / decor noun follows the match ("Removable Cushion Modern Sofa" stays), plus the
  ``STRING_LIGHT`` product type; every exclusion is counted per rule in the ingest funnel.
* **Category override** (:func:`override_category`): the fine ``category`` (the wall label in
  the UI) comes from ``product_type`` or the keyword sub-category, which is sometimes wrong
  ("Teak Bar Stool" typed ``OTTOMAN``). The override takes the *head noun* of the display
  title (the last product noun before a "with / for ..." clause) and, when it names a
  different fine category of the **same** super-category, uses that instead. Super-categories
  (and so the ADR-0001 caps) never change. Remaps are counted in the ingest manifest.
"""

from __future__ import annotations

import collections
import re
from typing import Any

EXCLUDED_TYPES: dict[str, str] = {
    "STRING_LIGHT": "string_lights",
}
"""Product types excluded outright (rule name per type)."""

EXCLUSION_RULES: tuple[tuple[str, str], ...] = (
    # Integration gate: bare bulb listings titled only by wattage ("40 Watt Equivalent",
    # "4.7W to 50W LED GU10") and patio party lights survived v1 on the full catalog.
    ("light_bulb", r"\b(bulbs?|br\d{2}|par\d{2}|gu10|watt equivalent)\b"),
    (
        "string_lights",
        r"\b(string lights?|fairy lights?|twinkle lights?|rope lights?|strip lights?|"
        r"light strips?|led strips?|curtain lights?|christmas lights?|party lights?|"
        r"patio lights?)\b",
    ),
    (
        "security_light",
        r"\b(security lights?|flood ?lights?|motion[- ]activated|motion[- ]sensor|"
        r"motion[- ]sensing|dusk[- ]to[- ]dawn|work lights?)\b",
    ),
    ("night_light", r"\bnight[- ]?lights?\b"),
    (
        "bedding",
        r"\b(bed[- ]in[- ]a[- ]bag|bedding|duvet|comforters?|quilts?|sheet sets?|sheets|"
        r"coverlets?|bedspreads?|pillow ?cases?|shams?|bed ?skirts?|dust ?ruffles?)\b",
    ),
    (
        "cushion_cover",
        r"\b(cushions?|seat pads?|chair pads?|covers?|slipcovers?|protectors?|"
        r"replacement (seat|back|slings?))\b",
    ),
    # Second fixer pass (UX2-07): sleeping pillows reached the "bed" wall label ("Down
    # Alternative Bed Pillows", "Ultra Soft Bed Pillow Set") and the decor pillow pool
    # ("... Therapy Pillow", "Memory-Foam-Pillow"). A pillow is a sleeping pillow when a
    # bedding word precedes it; decor pillows ("throw", "decorative", "lumbar", "accent")
    # never match, so "Velvet Throw Pillow" and "Rivet Bohemian Stripe Pillow" stay.
    (
        "bed_pillow",
        r"^(?!.*\b(throw|decorative|lumbar|accent)\b).*?"
        r"(\b(bed|down|down[- ]alternative|feather|memory[- ]foam|gel|cooling|therapy|"
        r"contour|gusseted|hypoallergenic|wedge|king|queen|standard|jumbo|hotel[- ]style|"
        r"micro ?bead|microfiber|insulator)\b[\w\s&/-]*?"
        r"\bpillows?(?![- ]?top)( sets?| collection)?\b|"
        r"\bpillow inserts?\b|\bair ?beds?\b)",
    ),
    # Phone / tablet / monitor stands and holders, and bathroom holders, routed to desk /
    # shelving by the "desk" / "stand" keywords ("] Eono Smartphone Stand Holder", three
    # listings). "TV Stand", "Plant Stand" and "Night Stand" never match.
    (
        "device_holder",
        r"\b(smart ?phones?|cell ?phones?|phones?|mobile|tablets?|ipads?|laptops?|monitors?|"
        r"speakers?|headphones?|headsets?|desktop|discs?|cds?|dvds?|"
        r"toilet (bowl )?brush(es)?|toothbrush(es)?)( \w+)?( and)? "
        r"(stands?|holders?|risers?|docks?|mounts?)\b",
    ),
)
"""``(rule, regex)`` on the lower-cased head of the display title; first match wins."""
_EXCLUSION_RX = tuple((name, re.compile(rx)) for name, rx in EXCLUSION_RULES)
_CLAUSE = re.compile(r"\s(?:with|for|featuring|including|made of|plus)\s")
_PLACE = re.compile(r"\s(?:in|on|inside)\s")


def title_head(title: str) -> str:
    """Lower-cased ``title`` up to its first "with / for / and ..." clause."""
    low = title.lower()
    m = _CLAUSE.search(low)
    return low[: m.start()] if m and m.start() > 0 else low


def exclusion_reason(product_type: str, title: str) -> str | None:
    """The curation rule that excludes this listing, or ``None`` if it stays."""
    if product_type in EXCLUDED_TYPES:
        return EXCLUDED_TYPES[product_type]
    head = title_head(title)
    for name, rx in _EXCLUSION_RX:
        m = rx.search(head)
        # Only when the matched thing is the product: no furniture / decor noun follows it
        # ("Exposed Bulb Table Lamp", "Removable Cushion Modern Sofa" stay).
        if m and _ANY_NOUN.search(head, m.end()) is None:
            return name
    return None


# (fine category, super-category, head-noun regex). Order matters only for ties at the same
# position, which the alternations below do not produce.
HEAD_NOUNS: tuple[tuple[str, str, str], ...] = (
    ("stool", "seating", r"(bar |counter |step )?stools?"),
    ("ottoman", "seating", r"ottomans?|poufs?|pouffes?|footstools?|foot rests?|footrests?"),
    ("bench", "seating", r"bench(es)?"),
    ("sofa", "seating", r"sofas?|couch(es)?|loveseats?|sectionals?|settees?|futons?"),
    ("chair", "seating", r"(arm)?chairs?|recliners?|rockers?|chaise lounges?|chaises?"),
    ("desk", "tables", r"desks?"),
    ("table", "tables", r"tables?|nightstands?|night stands?"),
    ("shelving", "storage", r"bookcases?|bookshel(f|ves)|shel(f|ves)|shelving|etageres?"),
    ("dresser", "storage", r"dressers?|chests? of drawers"),
    ("cabinet", "storage", r"cabinets?|sideboards?|buffets?|credenzas?|armoires?|wardrobes?"),
    ("media_console", "storage", r"tv stands?|media (consoles?|cabinets?|stands?)"),
    ("rack", "storage", r"racks?"),
    ("lamp", "lighting", r"lamps?"),
    (
        "light_fixture",
        "lighting",
        r"chandeliers?|pendants?|sconces?|flush mounts?|ceiling lights?|light fixtures?",
    ),
    ("mirror", "decor", r"mirrors?"),
    ("vase", "decor", r"vases?"),
    ("planter", "decor", r"planters?|plant pots?|flower pots?"),
    ("wall_art", "decor", r"wall art|canvas|prints?|posters?|paintings?"),
    ("clock", "decor", r"clocks?"),
    ("candle_holder", "decor", r"candle ?holders?|candlesticks?|lanterns?"),
    ("frame", "decor", r"(picture |photo )?frames?"),
    ("basket", "decor", r"baskets?"),
    ("pillow", "decor", r"(throw )?pillows?"),
)
STICKY_CATEGORIES = frozenset({"wall_art", "mirror", "rug"})
"""Categories from an explicit product type that the override never changes (their clean
titles are often just the frame: "White Frame" is a framed print, not a frame)."""
_HEAD_RX = tuple((cat, sup, re.compile(rf"\b(?:{rx})\b")) for cat, sup, rx in HEAD_NOUNS)
_NOUN_OF = {cat: rx for cat, _, rx in _HEAD_RX}
_ANY_NOUN = re.compile(r"\b(?:" + "|".join(rx for _, _, rx in HEAD_NOUNS) + r"|beds?|rugs?|art)\b")


def head_noun_category(title: str, super_category: str) -> str | None:
    """Fine category of the title's head noun within ``super_category`` (``None`` if none).

    The head is :func:`title_head` cut again at " in / on " ("Art Print in Black Frame" ->
    "art print"); the head noun is the product noun that ends last in it."""
    head = title_head(title)
    m = _PLACE.search(head)
    head = head[: m.start()] if m and m.start() > 0 else head
    best: tuple[int, str] | None = None
    for cat, sup, rx in _HEAD_RX:
        if sup != super_category:
            continue
        for hit in rx.finditer(head):
            if best is None or hit.end() > best[0]:
                best = (hit.end(), cat)
    return best[1] if best else None


def override_category(category: str, super_category: str, title: str) -> str:
    """``category``, or the head noun's category when it differs within the super-category.

    Conservative: when the title head still names the current category anywhere ("Storage
    Ottoman Bench" stays ``ottoman``, "Mirror Wall Art" stays ``mirror``), nothing changes."""
    if category in STICKY_CATEGORIES:
        return category
    head = head_noun_category(title, super_category)
    if head is None or head == category:
        return category
    own = _NOUN_OF.get(category)
    if own is not None and own.search(title_head(title)):
        return category
    return head


def curate(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply both rules to normalized ingest rows (``product_type``, ``title``, ``category``,
    ``super_category``); return the kept rows (category possibly overridden, the original in
    ``category_source``) and the counts for the ingest manifest."""
    excluded: collections.Counter[str] = collections.Counter()
    excluded_by_type: collections.Counter[str] = collections.Counter()
    remaps: collections.Counter[str] = collections.Counter()
    kept: list[dict[str, Any]] = []
    for row in rows:
        why = exclusion_reason(str(row["product_type"]), str(row["title"]))
        if why is not None:
            excluded[why] += 1
            excluded_by_type[str(row["product_type"])] += 1
            continue
        new = override_category(str(row["category"]), str(row["super_category"]), str(row["title"]))
        if new != row["category"]:
            remaps[f"{row['category']}->{new}"] += 1
            row = {**row, "category": new, "category_source": row["category"]}  # noqa: PLW2901
        kept.append(row)
    return kept, {
        "excluded": sum(excluded.values()),
        "excluded_by_rule": dict(excluded.most_common()),
        "excluded_by_product_type": dict(excluded_by_type.most_common()),
        "category_overrides": sum(remaps.values()),
        "category_overrides_by_pair": dict(remaps.most_common()),
    }
