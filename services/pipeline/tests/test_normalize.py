from __future__ import annotations

import pytest

from tastegraph_pipeline import abo_rules as rules
from tastegraph_pipeline.normalize import (
    TITLE_MAX_CHARS,
    clean_title,
    fine_category,
    normalize_brand,
    normalize_color,
)


@pytest.mark.parametrize(
    ("name", "brand", "expected"),
    [
        (
            "Amazon Brand \u2013 Rivet Uptown Mid-Century Velvet Tufted Customizable Daybed Sofa, "
            '78"W, Navy &amp; Brass',
            "Rivet",
            "Uptown Mid-Century Velvet Tufted Daybed Sofa",
        ),
        (
            "Amazon Brand \u2013 Rivet Weedin Contemporary Upholstered Dining Chair - Set of 2, "
            "20 x 23 x 33 Inches, Juniper Blue",
            "Rivet",
            "Weedin Contemporary Upholstered Dining Chair",
        ),
        (
            "Amazon Brand \u2013 Stone & Beam Glass Column Brass Floor Lamp, With Bulb, "
            'Linen Shade, 13.0" x 13.0" x 59.0", Brushed Brass',
            "Stone & Beam",
            "Glass Column Brass Floor Lamp",
        ),
        (
            "Pinzon Kinzie Leather Dining Chair, Cream",
            "Pinzon by Amazon",
            "Kinzie Leather Dining Chair",
        ),
        (
            "Amazon Brand - Alkove - Hayes - Modern Coffee Table with Shelf - Beech Heartwood",
            None,
            "Modern Coffee Table with Shelf",
        ),
        ("Umi. by Amazon - Cotton Rope Basket, Baby Laundry Basket", "UMI", "Cotton Rope Basket"),
        (
            "Amazon Brand -\u00a0Alkove Porto Hand-Crafted Leather Sofa, 3 Seater",
            "Alkove",
            "Porto Hand-Crafted Leather Sofa",
        ),
        (
            "Nourison Passion Modern Abstract Area Rug, 6'7\" x 9'6\"",
            "Nourison",
            "Passion Modern Abstract Area Rug",
        ),
    ],
)
def test_clean_title(name: str, brand: str | None, expected: str) -> None:
    assert clean_title(name, brand) == expected


def test_clean_title_caps_words_and_chars() -> None:
    t = clean_title("Zeta one two three four five six seven eight nine Chair")
    words = t.split()
    assert len(words) <= 7
    assert words[0] == "Zeta"
    assert words[-1] == "Chair"
    assert len(clean_title("X" * 200)) <= TITLE_MAX_CHARS


def test_clean_title_never_empty() -> None:
    assert clean_title("12 x 12") != ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Amazon Brand - Solimo", "Solimo"),
        ("Pinzon by Amazon.com", "Pinzon"),
        ("Umi. by Amazon", "UMI"),
        ("AmazonBasics", "Amazon Basics"),
        ("Amazon Basics", "Amazon Basics"),
        ("Rivet", "Rivet"),
        (None, None),
        ("", None),
    ],
)
def test_normalize_brand(raw: str | None, expected: str | None) -> None:
    assert normalize_brand(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Gray", "grey"),
        ("grey", "grey"),
        (" Light Gray ", "light grey"),
        ("multi-colored", "multi"),
        (None, None),
        ("", None),
    ],
)
def test_normalize_color_merges_grey(raw: str | None, expected: str | None) -> None:
    assert normalize_color(raw) == expected


def test_fine_category() -> None:
    assert fine_category("CHAIR", "chair", "seating") == "chair"
    assert fine_category("HOME", "sofa", "seating") == "sofa"
    assert fine_category("HOME", "vase_planter", "decor") == "vase"
    assert fine_category("HOME", "unknown_sub", "decor") == "decor"


def test_super_category_routing() -> None:
    assert rules.super_category("CHAIR", "Nice chair") == ("chair", "seating")
    assert rules.super_category("HOME", "Walnut Coffee Table") == ("table", "tables")
    assert rules.super_category("HOME", "Cotton Bath Towel") == ("exclude_textile", "exclude")
    assert rules.super_category("CHAIR", "Navy Swatch, Rivet") == ("global_exclude", "exclude")
    assert rules.super_category("SHOES", "Loafer") == ("", "")
    assert rules.super_category("HOME", None) == ("no_english_name", "exclude")


def test_buckets_and_material_leak() -> None:
    assert rules.material_bucket("Solid Oak") == "wood"
    assert rules.material_bucket("Unobtainium") == "other"
    assert rules.material_bucket(None) is None
    assert rules.style_bucket("Mid-Century Modern") == "mid_century"
    assert rules.style_bucket("coffee table") is None
    assert rules.clean_material("Stone", "Stone & Beam") is None
    assert rules.clean_material("Stone", "Rivet") == "Stone"


def test_family_key_ignores_colour() -> None:
    a = rules.family_key("Rivet Family Sofa Red", "Rivet", "Red")
    b = rules.family_key("Rivet Family Sofa Green", "Rivet", "Green")
    assert a == b == "rivet|rivet family sofa"
