"""Stage 1 — ingest: ADR-0001 inclusion + dedupe rules, metadata normalization, image join,
category caps and an optional category-balanced ``--limit`` sample.

Curation (:mod:`tastegraph_pipeline.curation`, review UX2-07 / UX2-24, and the Phase 5
furniture / design-decor allowlist, QA3-X01) runs after the ADR-0001 dedupe steps 1-3 and
before the family cap; its counts are in ``manifest["curation"]``.

Phase 5 (QA3-X02 / UX4-01): every row carries ``design_family`` (brand + title stem,
:func:`tastegraph_pipeline.normalize.design_family`) and ``model_line`` (brand + model name +
fine category, or ``None``), which the dedupe stage's variant collapse uses. Before the
category caps, a branded design family keeps at most ``DESIGN_FAMILY_INGEST_CAP`` listings (first
in listing order), so one product printed in 158 dial designs ("12-inch Wall Clock") cannot
fill the decor quota and the freed slots go to other pieces.

Output (``<derived>/ingest/<key>/``): ``items.jsonl`` (one normalized record per kept item,
sorted by item id) and ``manifest.json`` (funnel counts, per-category counts, parameters).
"""

from __future__ import annotations

import collections
import json
import re
import sys
import time
from typing import Any

from tastegraph_pipeline import abo_rules as _abo_rules
from tastegraph_pipeline import abo_rules as rules
from tastegraph_pipeline import curation as _curation
from tastegraph_pipeline import normalize as _normalize
from tastegraph_pipeline import sampling as _sampling
from tastegraph_pipeline import tarindex as _tarindex
from tastegraph_pipeline.cache import StageDir, code_digest, file_fingerprint, stage_dir, stage_key
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.normalize import (
    clean_title,
    design_family,
    fine_category,
    model_line,
    model_line_vocabulary,
    normalize_brand,
    normalize_color,
)
from tastegraph_pipeline.sampling import balanced_sample
from tastegraph_pipeline.tarindex import IMAGES_PREFIX, TarIndex

STAGE = "ingest"
CODE_VERSION_BASE = "ingest/v4"
CODE_VERSION = (
    CODE_VERSION_BASE
    + "+"
    + code_digest(sys.modules[__name__], _abo_rules, _curation, _normalize, _sampling, _tarindex)
)


def normalize_record(rec: rules.Record, sub: str, sup: str) -> dict[str, Any]:
    """Normalized item record from a raw ABO listing that passed inclusion."""
    ptype = rules.product_type(rec)
    name_en = rules.english_value(rec, "item_name") or ""
    brand_raw = rules.english_value(rec, "brand")
    material_raw = rules.clean_material(rules.english_value(rec, "material"), brand_raw)
    style_raw = rules.english_value(rec, "style")
    color_raw = rules.english_value(rec, "color")
    mat = rules.material_bucket(material_raw)
    return {
        "item_id": rec.get("item_id", ""),
        "main_image_id": rec.get("main_image_id"),
        "product_type": ptype,
        "super_category": sup,
        "subcategory": sub,
        "category": fine_category(ptype, sub, sup),
        "title": clean_title(name_en, brand_raw, color=color_raw),
        "item_name": name_en,
        "brand": normalize_brand(brand_raw),
        "brand_raw": brand_raw,
        "color": normalize_color(rules.color_standardized(rec)),
        "color_raw": color_raw,
        "material": None if mat == "other" else mat,
        "material_raw": material_raw,
        "style": rules.style_bucket(style_raw),
        "style_raw": style_raw,
        "domain": rec.get("domain_name"),
        "family": rules.family_key(name_en, brand_raw, color_raw),
        "has_3d": bool(rec.get("3dmodel_id")),
        "has_spin": bool(rec.get("spin_id")),
        "n_other_images": len(rec.get("other_image_id") or []),
        "other_image_ids": _safe_image_ids(rec.get("other_image_id")),
    }


DESIGN_FAMILY_INGEST_CAP = 4
"""Listings kept per branded design family before the category caps (Phase 5, UX4-01). Above
the dedupe stage's final cap (``dedupe.FAMILY_CAP``) so the image-aware step still chooses."""

MAX_ALTERNATES = 8
"""At most this many ``other_image_id`` entries are kept as studio-alternate candidates (the
images stage, review UX2-07); on the full catalog the first studio alternate sat at position
0-5."""


def _safe_image_ids(value: Any) -> list[str]:
    """``other_image_id`` entries that are safe file names, in ABO order, deduplicated."""
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for x in value:
        if isinstance(x, str) and SAFE_IMAGE_ID.fullmatch(x) and x not in out:
            out.append(x)
        if len(out) >= MAX_ALTERNATES:
            break
    return out


SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
"""The API's ``ItemId`` pattern. Item ids from the untrusted listings that do not match are
dropped: they would not be addressable through ``/v1/items/{id}``."""
SAFE_IMAGE_ID = re.compile(r"[A-Za-z0-9+_-]{1,64}")
"""ABO image ids (``71+ab3c...``) use ``+``; they are never API-addressed, only used as a file
name under ``<stage>/src/`` (also guarded by ``images.source_path``). No ``/``, ``.`` or ``\\``,
so they cannot escape a directory. The Phase 1 SEC-09 fix applied ``SAFE_ID`` to image ids too,
which silently dropped 17,226 listings (every image id with a ``+``)."""


def _ids_ok(rec: Any) -> bool:
    item_id, image_id = rec.get("item_id"), rec.get("main_image_id")
    return (
        isinstance(item_id, str)
        and SAFE_ID.fullmatch(item_id) is not None
        and isinstance(image_id, str)
        and SAFE_IMAGE_ID.fullmatch(image_id) is not None
    )


def select_candidates(
    listings: Any, curation_stats: dict[str, Any] | None = None
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply inclusion + ADR-0001 dedupe steps 1-3, the curation rules (UX2-07 exclusions,
    UX2-24 category overrides; counts into ``curation_stats``), then dedupe step 4 (max two
    variants per family); return rows + funnel."""
    funnel: dict[str, int] = collections.Counter()
    candidates: list[tuple[rules.Record, str, str]] = []
    rejected_types = set(rules.REJECTED_TYPES)
    for rec in listings:
        funnel["total_listings"] += 1
        ptype = rules.product_type(rec)
        if ptype in rejected_types:
            continue
        name_en = rules.english_value(rec, "item_name")
        sub, sup = rules.super_category(ptype, name_en)
        if sup in ("", "exclude"):
            continue
        candidates.append((rec, sub, sup))
    funnel["candidate_listings"] = len(candidates)
    step = [c for c in candidates if rules.english_value(c[0], "item_name") is not None]
    funnel["with_english_name"] = len(step)
    step = [c for c in step if c[0].get("main_image_id")]
    funnel["with_main_image"] = len(step)
    step = [c for c in step if _ids_ok(c[0])]
    funnel["with_safe_ids"] = len(step)
    seen: set[str] = set()
    uniq: list[tuple[rules.Record, str, str]] = []
    for c in step:
        if c[0].get("item_id") in seen:
            continue
        seen.add(c[0]["item_id"])
        uniq.append(c)
    funnel["unique_item_id"] = len(uniq)
    seen_img: set[str] = set()
    uniq2: list[tuple[rules.Record, str, str]] = []
    for c in uniq:
        if c[0]["main_image_id"] in seen_img:
            continue
        seen_img.add(c[0]["main_image_id"])
        uniq2.append(c)
    funnel["unique_main_image_id"] = len(uniq2)
    rows = [normalize_record(rec, sub, sup) for rec, sub, sup in uniq2]
    rows, stats = _curation.curate(rows)
    funnel["after_curation_exclusions"] = len(rows)
    if curation_stats is not None:
        curation_stats.update(stats)
    fam: collections.Counter[str] = collections.Counter()
    kept: list[dict[str, Any]] = []
    for r in rows:
        if fam[r["family"]] >= rules.MAX_VARIANTS_PER_FAMILY:
            continue
        fam[r["family"]] += 1
        kept.append(r)
    funnel["after_max_2_variants_per_family"] = len(kept)
    capped = cap_design_families(kept)
    funnel["after_design_family_cap"] = len(capped)
    return capped, dict(funnel)


def cap_design_families(
    rows: list[dict[str, Any]], cap: int = DESIGN_FAMILY_INGEST_CAP
) -> list[dict[str, Any]]:
    """Tag every row with ``design_family`` / ``model_line`` and keep at most ``cap`` rows per
    branded design family, in input order (Phase 5, UX4-01)."""
    vocab = model_line_vocabulary(rows)
    per_design: collections.Counter[str] = collections.Counter()
    out: list[dict[str, Any]] = []
    for r in rows:
        r["design_family"] = design_family(r["brand"], r["title"])
        r["model_line"] = model_line(r["brand"], r["title"], r["category"], vocab)
        if r["brand"]:
            if per_design[r["design_family"]] >= cap:
                continue
            per_design[r["design_family"]] += 1
        out.append(r)
    return out


def apply_caps(rows: list[dict[str, Any]], caps: dict[str, int], seed: int) -> list[dict[str, Any]]:
    """Per-super-category caps (ADR-0001), seeded choice within an over-cap category."""
    out: list[dict[str, Any]] = []
    by: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by[r["super_category"]].append(r)
    for sup, members in by.items():
        cap = caps.get(sup, len(members))
        out.extend(
            balanced_sample(
                members,
                group_of=lambda r: r["super_category"],
                id_of=lambda r: r["item_id"],
                weights={sup: 1.0},
                n=cap,
                seed=seed,
            )
        )
    return sorted(out, key=lambda r: r["item_id"])


def run(paths: Paths, *, limit: int | None, seed: int, force: bool = False) -> StageDir:
    listing_files = sorted(paths.listings_dir.glob("listings_*.json.gz"))
    if not listing_files:
        raise FileNotFoundError(f"no ABO listings under {paths.listings_dir}")
    if not paths.images_tar.is_file():
        raise FileNotFoundError(f"missing image archive {paths.images_tar}")
    inputs = {f.name: file_fingerprint(f) for f in listing_files}
    inputs["abo-images-small.tar"] = file_fingerprint(paths.images_tar, full=False)
    params = {"limit": limit, "seed": seed, "caps": rules.PROPOSED_CAPS}
    sd = stage_dir(paths.derived_dir, STAGE, stage_key(STAGE, CODE_VERSION, params, inputs))
    if sd.complete and not force:
        return sd
    sd.prepare()
    t0 = time.perf_counter()

    curation_stats: dict[str, Any] = {}
    rows, funnel = select_candidates(rules.iter_listings(paths.listings_dir), curation_stats)
    tar = TarIndex.build(paths.images_tar, paths.derived_dir)
    meta = tar.image_metadata()
    with_img = []
    for r in rows:
        m = meta.get(r["main_image_id"])
        if m is None or f"{IMAGES_PREFIX}{m.path}" not in tar.members:
            continue
        r["image"] = {"path": m.path, "width": m.width, "height": m.height}
        r["alternates"] = [
            {"image_id": a, "path": meta[a].path}
            for a in r.pop("other_image_ids", [])
            if a != r["main_image_id"]
            and a in meta
            and f"{IMAGES_PREFIX}{meta[a].path}" in tar.members
        ]
        with_img.append(r)
    funnel["main_image_in_images_small"] = len(with_img)
    capped = apply_caps(with_img, rules.PROPOSED_CAPS, seed)
    funnel["after_category_caps"] = len(capped)
    final = capped
    if limit is not None:
        final = balanced_sample(
            capped,
            group_of=lambda r: r["super_category"],
            id_of=lambda r: r["item_id"],
            weights=rules.PROPOSED_CAPS,
            n=limit,
            seed=seed,
        )
        funnel["after_balanced_limit"] = len(final)

    with (sd.path / "items.jsonl").open("w", encoding="utf-8") as fh:
        for r in final:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    def counts(key: str, data: list[dict[str, Any]]) -> dict[str, int]:
        return dict(collections.Counter(str(r[key]) for r in data).most_common())

    sd.finish(
        {
            "code_version": CODE_VERSION,
            "params": params,
            "inputs": inputs,
            "funnel": funnel,
            "curation": curation_stats,
            "curation_in_final": {
                "category_overrides": sum(1 for r in final if "category_source" in r),
            },
            "n_items": len(final),
            "per_super_category_before_limit": counts("super_category", capped),
            "per_super_category": counts("super_category", final),
            "per_category": counts("category", final),
            "items_with_alternates": sum(1 for r in final if r.get("alternates")),
            "attribute_coverage": {
                k: round(sum(1 for r in final if r[k]) / max(len(final), 1), 4)
                for k in ("brand", "color", "material", "style")
            },
            "material_counts": counts("material", final),
            "color_counts_top": dict(list(counts("color", final).items())[:20]),
            "style_counts": counts("style", final),
            "seconds": round(time.perf_counter() - t0, 2),
        }
    )
    return sd


def load_items(sd: StageDir) -> list[dict[str, Any]]:
    with (sd.path / "items.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]
