"""Metadata normalization for ingested ABO listings.

* ``category``: a fixed, human-readable fine category (``chair``, ``sofa``, ``table``, ...)
  derived from ``product_type`` or, for the generic types, from the keyword sub-category.
* ``super_category``: one of :data:`~tastegraph_pipeline.abo_rules.SUPER_CATEGORIES`.
* ``material``: the ADR-0001 material bucket (``wood``, ``metal``, ...; brand leak removed).
* ``color``: ABO's English *standardized* colour, lower-cased, ``gray`` merged into ``grey``.
* ``style``: the curated style vocabulary bucket (``mid_century``, ``industrial``, ...).
* ``brand``: canonical brand with the store-brand prefixes / suffixes stripped.
* ``title``: a short display name. ABO ``item_name`` is keyword-stuffed
  ("Amazon Brand - Rivet Uptown Mid-Century Velvet Tufted Customizable Daybed Sofa, 78"W,
  Navy & Brass"); the display title drops the store-brand prefix, the brand, sizes, colour
  suffixes and pack counts ("Uptown Mid-Century Velvet Tufted Daybed Sofa").
"""

from __future__ import annotations

import html
import re

TITLE_MAX_WORDS = 7
TITLE_MAX_CHARS = 60

# Fine category per explicit product_type.
TYPE_CATEGORY: dict[str, str] = {
    "CHAIR": "chair",
    "SOFA": "sofa",
    "OTTOMAN": "ottoman",
    "STOOL_SEATING": "stool",
    "BENCH": "bench",
    "BEAN_BAG_CHAIR": "chair",
    "TABLE": "table",
    "DESK": "desk",
    "BED": "bed",
    "BED_FRAME": "bed",
    "HEADBOARD": "bed",
    "SHELF": "shelving",
    "CABINET": "cabinet",
    "DRESSER": "dresser",
    "STORAGE_DRAWER": "dresser",
    "AV_FURNITURE": "media_console",
    "MEDIA_STORAGE": "media_console",
    "CLOTHES_RACK": "rack",
    "STORAGE_RACK": "rack",
    "JEWELRY_STORAGE": "storage",
    "LAMP": "lamp",
    "LIGHT_FIXTURE": "light_fixture",
    "HOME_LIGHTING_AND_LAMPS": "lamp",
    "STRING_LIGHT": "light_fixture",
    "RUG": "rug",
    "HOME_MIRROR": "mirror",
    "VASE": "vase",
    "PLANTER": "planter",
    "WALL_ART": "wall_art",
    "CLOCK": "clock",
    "CANDLE_HOLDER": "candle_holder",
    "PICTURE_FRAME": "frame",
    "BOOKEND": "decor_object",
    "FIGURINE": "decor_object",
    "SCULPTURE": "decor_object",
    "ARTIFICIAL_PLANT": "plant",
    "ARTIFICIAL_TREE": "plant",
    "BASKET": "basket",
    "PILLOW": "pillow",
    "ROOM_DIVIDER": "room_divider",
    "FOUNTAIN": "decor_object",
}

# Fine category per keyword sub-category of the generic types (abo_rules.KEYWORD_RULES).
SUB_CATEGORY: dict[str, str] = {
    "sofa": "sofa",
    "ottoman_stool": "ottoman",
    "bench": "bench",
    "chair": "chair",
    "headboard_bed": "bed",
    "desk": "desk",
    "table": "table",
    "dresser_cabinet": "cabinet",
    "shelf": "shelving",
    "lighting": "lamp",
    "rug": "rug",
    "mirror": "mirror",
    "vase_planter": "vase",
    "wall_art": "wall_art",
    "clock": "clock",
    "candle_holder": "candle_holder",
    "frame": "frame",
    "decor_object": "decor_object",
    "cushion": "pillow",
}


def fine_category(ptype: str, sub: str, super_cat: str) -> str:
    """Fine display category; falls back to the super-category."""
    return TYPE_CATEGORY.get(ptype) or SUB_CATEGORY.get(sub) or super_cat


def normalize_color(color_std: str | None) -> str | None:
    """Lower-case, trim and merge ``gray`` into ``grey``; ``multi-colored`` -> ``multi``."""
    if not color_std:
        return None
    c = re.sub(r"\s+", " ", color_std.strip().lower())
    c = re.sub(r"\bgray\b", "grey", c)
    if c in ("multi-colored", "multicolored", "multicolor", "multi-color"):
        c = "multi"
    return c or None


_STORE_PREFIX = re.compile(
    r"^\s*(\(renewed\)\s*)?(amazon\s+brand|amazon\s*basics|amazonbasics)"
    r"\s*[-\u2013\u2014:]?\s*",
    re.I,
)
_BY_AMAZON = re.compile(r"\s*[.,]?\s*by\s+amazon(\.com)?\b\.?", re.I)
_BRAND_CANON: dict[str, str] = {
    "amazonbasics": "Amazon Basics",
    "amazon basics": "Amazon Basics",
    "umi": "UMI",
    "umi essentials": "UMI",
    "amazon brand solimo": "Solimo",
}


def normalize_brand(brand_en: str | None) -> str | None:
    """Canonical brand: ``Amazon Brand - Solimo`` -> ``Solimo``; ``Pinzon by Amazon`` ->
    ``Pinzon``; ``AmazonBasics`` -> ``Amazon Basics``; ``Umi. by Amazon`` -> ``UMI``."""
    if not brand_en:
        return None
    b = html.unescape(brand_en).strip()
    simple = " ".join(re.sub(r"[^a-z0-9 ]+", " ", b.lower()).split())
    if simple in _BRAND_CANON:
        return _BRAND_CANON[simple]
    b = re.sub(r"^\s*amazon\s+brand\s*[-\u2013\u2014:]?\s*", "", b, flags=re.I)
    b = _BY_AMAZON.sub("", b).strip(" .-\u2013\u2014")
    simple = " ".join(re.sub(r"[^a-z0-9 ]+", " ", b.lower()).split())
    if simple in _BRAND_CANON:
        return _BRAND_CANON[simple]
    if simple.startswith("umi"):
        return "UMI"
    return b or None


_RENEWED = re.compile(r"\(\s*renewed\s*\)", re.I)
# Sizes: 78"W, 20 x 23 x 33 Inches, 8 x 10 Foot, 4' x 6', 127 * 178cm, 5'3" Round, 13.0" ...
_NUM = r"\d+(?:\.\d+)?"
_UNIT = (
    r"(?:\s*(?:inch(?:es)?\b|in\b|cm\b|mm\b|ft\b|feet\b|foot\b|''|['\"\u201d\u2033\u2032])"
    r"(?:\s*[WHDL]\b)?)"
)
_DIM = re.compile(
    rf"\b{_NUM}{_UNIT}?(?:\s*[x\u00d7*]\s*{_NUM}{_UNIT}?)+|\b{_NUM}{_UNIT}(?:\s*{_NUM}{_UNIT})?",
    re.I,
)
_SET_OF = re.compile(r"\b(set|pack)\s+of\s+\d+\b|\b\d+\s*-?\s*(pack|pcs?|pieces?)\b", re.I)
_FILLER = re.compile(
    r"\b(customizable|with bulb|includes? bulb|renewed|by amazon|amazon brand)\b", re.I
)
_SEPARATORS = re.compile(r"\s*(?:,|\s[-\u2013\u2014|]\s|\(|\[|;|:|\s/\s)\s*")


_PRODUCT_NOUN = re.compile(
    r"\b(arm)?chairs?\b|\b(stools?|benches|bench|sofas?|couch(es)?|sectionals?|loveseats?|"
    r"ottomans?|poufs?|recliners?|rockers?|seating|tables?|desks?|beds?|headboards?|daybeds?|"
    r"futons?|bookcases?|bookshel(f|ves)|shel(f|ves)|shelving|cabinets?|dressers?|chests?|"
    r"nightstands?|carts?|consoles?|stands?|racks?|organi[sz]ers?|lamps?|lights?|lighting|"
    r"sconces?|chandeliers?|pendants?|lanterns?|fixtures?|flush mount|rugs?|runners?|mats?|"
    r"mirrors?|vases?|planters?|pots?|art|prints?|canvas(es)?|maps?|posters?|paintings?|"
    r"photographs?|clocks?|holders?|candles?|frames?|sculptures?|figurines?|bookends?|plants?|"
    r"trees?|baskets?|pillows?|cushions?|throws?|dividers?|screens?|fountains?|hangers?|hooks?|"
    r"bins?|box(es)?|trays?|bag|wardrobes?|hutch|sideboards?|buffets?|credenzas?|vanity|"
    r"trunks?|drawers?)\b",
    re.I,
)
"""Furniture / decor nouns: the display title is the segment that names the product."""
_CLAUSE = re.compile(r"\s+(?:with|made of|for|featuring|including|that)\s+", re.I)


def _strip_suffix_ci(t: str, suffix: str | None) -> str:
    if not suffix:
        return t
    suf = html.unescape(suffix).strip()
    if len(suf) < 3 or not t.lower().endswith(suf.lower()):
        return t
    head = t[: len(t) - len(suf)].rstrip(" -\u2013\u2014,/&")
    return head if len(head.split()) >= 2 else t


def clean_title(
    item_name: str,
    brand: str | None = None,
    *,
    color: str | None = None,
    max_words: int = TITLE_MAX_WORDS,
) -> str:
    """Short display name from a keyword-stuffed ABO ``item_name`` (``title/v2``, review UX-08).

    Steps: HTML-unescape; drop "(Renewed)" and the store-brand prefix; drop the brand name
    (canonical and raw) at the start; split on separators (comma, " - ", "(", ...; sizes /
    colours / pack counts follow a separator in ABO) and keep, among the first three segments,
    the **earliest one that names a product** (:data:`_PRODUCT_NOUN`; v1 took the wordiest,
    which picked colour segments such as "Wood and Dark Metal"), else the wordiest; remove
    dimension and pack tokens and a trailing colour equal to the listing's colour; if still
    longer than ``max_words``, cut a trailing "with ... / for ..." clause after the noun, then
    keep the first word (often the model name) and the trailing words (which carry the noun).
    """
    t = html.unescape(item_name).replace("\xa0", " ")
    t = _RENEWED.sub(" ", t)
    t = _STORE_PREFIX.sub("", t)
    for b in {brand or "", normalize_brand(brand) or ""}:
        if b and t.lower().startswith(b.lower()):
            t = t[len(b) :].lstrip(" .-\u2013\u2014:")
    t = re.sub(r"^\s*(umi\.?\s+(by\s+amazon\s*)?(essentials\s*)?)", "", t, flags=re.I)
    t = re.sub(r"^\s*by\s+amazon(\.com)?\b", "", t, flags=re.I).lstrip(" .-\u2013\u2014:")
    segments = [seg for seg in _SEPARATORS.split(t) if seg and seg.strip()][:3]
    if segments:
        named = [seg for seg in segments if _PRODUCT_NOUN.search(_DIM.sub(" ", seg))]
        t = (
            named[0]
            if named
            else max(
                segments, key=lambda seg: (len(_DIM.sub(" ", seg).split()), -segments.index(seg))
            )
        )
    t = _SET_OF.sub(" ", t)
    t = _DIM.sub(" ", t)
    t = _FILLER.sub(" ", t)
    t = re.sub(r"[\s\-\u2013\u2014,./&]+$", "", re.sub(r"\s+", " ", t)).strip(
        " -\u2013\u2014,.;:/&"
    )
    t = _strip_suffix_ci(t, color)
    if len(t.split()) > max_words:
        m = _PRODUCT_NOUN.search(t)
        c = _CLAUSE.search(t, m.end()) if m else None
        if c and len(t[: c.start()].split()) >= 2:
            t = t[: c.start()]
    words = t.split()
    if len(words) > max_words:
        words = [words[0], *words[-(max_words - 1) :]]
    t = " ".join(words)
    if len(t) > TITLE_MAX_CHARS:
        cut = t[:TITLE_MAX_CHARS].rsplit(" ", 1)[0]
        t = cut or t[:TITLE_MAX_CHARS]
    t = _strip_stray_punctuation(t)
    if not t:
        t = html.unescape(item_name).strip()[:TITLE_MAX_CHARS]
    return t[:1].upper() + t[1:]


_LEADING_PUNCT = re.compile(r"^[\]\)\}>.,;:!?*/\\|~_\-\u2013\u2014\s]+")


def _strip_stray_punctuation(t: str) -> str:
    """Drop leading punctuation left by the source ("] Eono Smartphone Stand" -> "Eono ...",
    review UX2-17) and unbalanced trailing closers ("Disc Holder Capacity)" -> "... Capacity")."""
    t = _LEADING_PUNCT.sub("", t)
    for opener, closer in (("(", ")"), ("[", "]"), ("{", "}")):
        while t.endswith(closer) and t.count(closer) > t.count(opener):
            t = t[:-1].rstrip()
    return t


def variant_key(brand: str | None, title: str) -> str:
    """Variant family of an item for the dedupe stage's variant collapse: canonical brand +
    lower-cased display title with punctuation removed (colours and sizes are already gone
    from the display title)."""
    low = re.sub(r"[^a-z0-9 ]+", " ", title.lower())
    return f"{(brand or '').lower()}|{' '.join(low.split())}"


_STEM_DROP = frozenset(
    {
        "a", "an", "and", "by", "count", "for", "in", "inch", "inches", "cm", "mm", "ft",
        "feet", "foot", "of", "pack", "pc", "pcs", "piece", "pieces", "renewed", "set",
        "the", "with", "x",
    }
)  # fmt: skip
"""Words a title stem ignores: pack / size words left once the numbers are gone."""


def title_stem(title: str) -> str:
    """Design stem of a display title (Phase 5 variant collapse, QA3-X02 / UX4-01).

    Lower-cased, punctuation removed, every token that contains a digit dropped ("12-inch",
    "3-Door", "5x8"), the size / pack words of :data:`_STEM_DROP` dropped and a plural ``s``
    removed, so "12-inch Wall Clock", "11-inch Wall Clock" and "Wall Clock" share the stem
    ``wall clock`` and "End Tables" matches "End Table"."""
    low = re.sub(r"[^a-z0-9 ]+", " ", title.lower().replace("'s", ""))
    out: list[str] = []
    for tok in low.split():
        if any(c.isdigit() for c in tok) or tok in _STEM_DROP:
            continue
        plural = len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss")
        out.append(tok[:-1] if plural else tok)
    return " ".join(out)


def design_family(brand: str | None, title: str) -> str:
    """``brand|stem``: items that are one product line listed again in another size, colour,
    pack or print (the dedupe variant collapse and family cap). Brandless items get the
    empty brand; the dedupe stage never caps those by family (unrelated sellers)."""
    return f"{(brand or '').lower()}|{title_stem(title)}"


_WORD = re.compile(r"[A-Za-z][A-Za-z-]+")
MODEL_NAME_MIN_LEN = 3


def model_line_vocabulary(rows: list[dict[str, object]]) -> dict[str, set[str]]:
    """Lower-cased title word -> the canonical brands whose display titles use it."""
    brands: dict[str, set[str]] = {}
    for r in rows:
        for w in _WORD.findall(str(r.get("title") or "")):
            brands.setdefault(w.lower(), set()).add(str(r.get("brand") or ""))
    return brands


def model_line(
    brand: str | None, title: str, category: str, vocabulary: dict[str, set[str]]
) -> str | None:
    """``brand|model|category`` when the title starts with a model name, else ``None``.

    A model name ("Decatur", "Andover", "Kaden") is a capitalised first word that only one
    brand uses anywhere in the candidate titles (``vocabulary``, from
    :func:`model_line_vocabulary`): generic descriptors ("Modern", "Classic", "Round") are
    used by several brands. The key groups one collection's pieces of one fine category
    ("Decatur Modern Faux Leather Kitchen Bar Stool" and "Decatur Modern Kitchen Bar Stool")."""
    if not brand:
        return None
    words = _WORD.findall(title)
    if not words:
        return None
    first = words[0]
    if len(first) < MODEL_NAME_MIN_LEN or not first[0].isupper():
        return None
    if vocabulary.get(first.lower(), set()) != {brand}:
        return None
    return f"{brand.lower()}|{first.lower()}|{category}"
