"""Stage 4 — dedupe + non-product filter + photo tag (ADR-0001 dedupe step 5, the zero-shot
filter, reviews ML-4 / UX-08 / UX-09).

1. **Non-product filter:** drop items whose SigLIP zero-shot ``p_non_product`` (see
   :mod:`tastegraph_pipeline.zeroshot`) is >= ``NON_PRODUCT_THRESHOLD``, except in the
   ``FLAT_GRAPHIC_CATEGORIES`` (wall art, frames, clocks): their product *is* a flat graphic,
   and on the full catalog most of their high scores were real prints, not placeholders. The
   full score distribution and the counts at other thresholds are recorded in the manifest.
2. **Duplicate relation.** Two items are duplicates when
   * their embedding cosine is >= ``COSINE_STRICT``; or
   * pHash Hamming distance <= ``PHASH_MAX_HAMMING`` *and* cosine >= ``COSINE_WITH_PHASH``
     (pHash alone is not used: it is computed on greyscale, so colour variants of the same
     shot collide on it); or
   * **variants** (UX-08, widened in Phase 5 for QA3-X02 / UX4-01): same **design family**
     (canonical brand + title stem, :func:`tastegraph_pipeline.normalize.design_family`:
     "12-inch Wall Clock" = "Wall Clock", "End Tables" = "End Table") *and* cosine >=
     ``COSINE_VARIANT``; or same **model line** (brand + model name + fine category,
     :func:`tastegraph_pipeline.normalize.model_line`: "Decatur ... Bar Stool") *and* cosine
     >= ``COSINE_MODEL_LINE``. These are one design listed again in another colour, size,
     fabric or configuration; the ADR-0001 "<= 2 variants per family" rule cannot see them
     because sizes are part of ABO names.
3. **Brand marks** (Phase 5, QA3-X01). Before the duplicate relation, items whose photo
   carries a brand mark are removed (reason ``brand_mark``): ``badge_margin >=
   BADGE_MARGIN_MIN`` (a strip of warranty / certification seals under the piece) or
   ``logo_margin >= LOGO_MARGIN_MIN`` outside ``wall_art`` (a logo, watermark or promo text
   added to the image; in wall art the lettering is the artwork). See
   :mod:`tastegraph_pipeline.zeroshot` step 5.
3b. **Leader dedupe** (ML-4). Items are visited in priority order (clean white-background shot
   first, then lowest ``p_non_product``, then item id). An item that is a duplicate of an
   already kept *leader* is removed and attributed to its most similar leader; otherwise it is
   kept and becomes a leader. Unlike the Phase 1 union-find, two items that are not duplicates of
   each other can never remove one another through a chain ``a ~ b ~ c``: every removal is
   justified by a direct duplicate relation with a kept item.
3c. **Family cap** (Phase 5, UX4-01). After the leader dedupe, a branded design family or a
   model line keeps at most ``FAMILY_CAP`` items, best priority first (reason
   ``family_cap``). The variant rule only joins look-alikes; this cap also bounds a product
   sold in many distinct prints (158 candidate "12-inch Wall Clock" dial designs, whose
   cosines are as low as those of unrelated products).
3d. **Onboarding eligibility** (UX4-01). A kept item is excluded from the k-medoids medoid
   pool (``medoid_exclusions.json``) when another kept item shares its design family or
   model line, or when its nearest kept neighbour has cosine >= ``MEDOID_MAX_NN_COSINE``.
   Onboarding decks are built from medoids, so they never open on a near-duplicated piece.
4. **Photo tag** (UX-09, DECISIONS_LOG 2026-12-30). Every item gets
   ``photo_kind`` in ``studio_white`` | ``studio_tinted`` | ``lifestyle``
   (:func:`tastegraph_pipeline.images.photo_kind`): ``lifestyle`` when
   ``p_scene >= SCENE_TAG_THRESHOLD`` or for a non-white room shot outside the flat-graphic
   categories, else ``studio_white`` when the border is white
   (``bg_white_fraction >= WHITE_BG_FRACTION``), else ``studio_tinted``. The photo is the one
   the images stage serves (a studio alternate replaces a room-scene or tinted main when one
   exists). **Room scenes are removed** from the served catalog (reason ``lifestyle_photo``,
   second fixer pass of review UX2-07) together with the non-product shots in step 1, so they
   reach no onboarding pool; ``studio_tinted`` items stay (on the full catalog they are
   near-white studio shots and art that fills the frame). The project stage only lets
   ``studio_white`` items become k-medoids medoids (the onboarding coverage set), and the UI can
   skip the multiply blend for the others.

Output (``<derived>/dedupe/<key>/``): ``kept.json`` (item ids), ``removed.jsonl`` (id, reason,
kept leader, cosine, hamming, score), ``photo.json`` (kept id -> tag),
``medoid_exclusions.json`` (kept id -> reason it may not be a medoid) and ``manifest.json``.
"""

from __future__ import annotations

import collections
import json
import sys
from typing import Any

import numpy as np

from tastegraph_pipeline import images as _images
from tastegraph_pipeline import normalize as _normalize
from tastegraph_pipeline.cache import StageDir, code_digest, stage_dir, stage_key
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.embed import load_embeddings, load_zeroshot
from tastegraph_pipeline.images import (
    FLAT_GRAPHIC_CATEGORIES,
    ROOM_SHOT_MAX_WHITE,
    ROOM_SHOT_MIN_SCENE,
    SCENE_TAG_THRESHOLD,
    WHITE_BG_FRACTION,
    load_images,
    photo_kind,
)
from tastegraph_pipeline.ingest import load_items
from tastegraph_pipeline.normalize import design_family

STAGE = "dedupe"
CODE_VERSION_BASE = "dedupe/v5"
CODE_VERSION = CODE_VERSION_BASE + "+" + code_digest(sys.modules[__name__], _normalize, _images)

NON_PRODUCT_THRESHOLD = 0.95
"""Full-catalog contact sheets: outside the flat-graphic categories the >= 0.95 band was option
grids, "image coming soon" placeholders and logos; 0.8-0.95 still held real products."""
COSINE_STRICT = 0.96
"""Phase 3 (UX2-17): contact sheets of 18 random kept pairs per SigLIP 2 cosine band of the
served catalog. 0.97-0.98: 18 of 18 were the same design (size / colour / listing variants);
0.96-0.97: 14 of 18; 0.95-0.96: 6 of 18 (the rest distinct designs of one type). DINOv2 cosine
did not separate the labels. Was 0.98, which left those pairs visible side by side."""
COSINE_WITH_PHASH = 0.95
PHASH_MAX_HAMMING = 4
COSINE_VARIANT = 0.85
"""Same design family (Phase 5; was 0.92 on the exact display title). Contact sheets of 20
random same-family pairs per SigLIP 2 cosine band, outside clocks: 0.85-0.88 were colour /
size / configuration variants of one design (sectional components, one rug in two
colourways, one basket); 0.80-0.85 still mostly variants but with distinct designs under
generic stems ("Contemporary Print", "Corner Desk"); 0.75-0.80 mixed."""
COSINE_MODEL_LINE = 0.88
"""Same model line (brand + model name + fine category). Sheets: 0.88-0.92 were one design in
another fabric or colour (Andover, Edgewest, Leila); 0.85-0.88 mixed those with other
configurations of the collection (sofa vs sectional)."""
FAMILY_CAP = 3
"""Items kept per branded design family and per model line (Phase 5, UX4-01)."""
BADGE_MARGIN_MIN = 3.75
"""Badge-strip logit margin. Sheets of the served catalog ranked by margin: every item at
>= 3.77 showed the seal strip; between 3.0 and 3.75 they were clean product shots."""
LOGO_MARGIN_MIN = 2.0
"""Logo-overlay logit margin (outside wall art). Sheets: >= 2.0 were added logos, "15% off"
promo art, sewn-on brand marks of gaming chairs and printed brand names on clock dials and
frame inserts; below 2.0 mostly plain products."""
LOGO_EXEMPT_CATEGORIES = frozenset({"wall_art"})
MEDOID_MAX_NN_COSINE = 0.95
"""A kept item whose nearest kept neighbour is at least this close is not a medoid. Kept items
are all below ``COSINE_STRICT`` (0.96); the Phase 3 sheets found the same design in 6 of 18
pairs at 0.95-0.96 and did not label lower bands, where distinct designs of one type
dominate (Phase 5 sheets of the variant rule agree)."""
DEDUPE_MODEL = "siglip2-base"
PHOTO_KINDS = _images.PHOTO_KINDS
EXCLUDED_PHOTO_KINDS = frozenset({"lifestyle"})
"""Photo kinds removed from the served catalog (second fixer pass, review UX2-07)."""


def hamming_matrix(phashes: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances of unsigned 64-bit hashes (N x N, uint8)."""
    ph = np.asarray(phashes, dtype=np.uint64)
    return np.bitwise_count(ph[:, None] ^ ph[None, :]).astype(np.uint8)


def duplicate_matrix(
    vecs: np.ndarray,
    phashes: np.ndarray,
    variant_keys: list[str] | None = None,
    *,
    cos_strict: float = COSINE_STRICT,
    cos_with_phash: float = COSINE_WITH_PHASH,
    max_hamming: int = PHASH_MAX_HAMMING,
    cos_variant: float = COSINE_VARIANT,
    line_keys: list[str | None] | None = None,
    cos_line: float = COSINE_MODEL_LINE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(dup, reason_code, sim)``: symmetric boolean duplicate relation (diagonal False), the
    rule that fired per pair (1 strict, 2 pHash, 3 variant; 0 none) and the cosine matrix.

    ``variant_keys`` are design families (cosine >= ``cos_variant``); ``line_keys`` are model
    lines (cosine >= ``cos_line``; ``None`` never matches)."""
    sim = vecs.astype(np.float32) @ vecs.astype(np.float32).T
    ham = hamming_matrix(phashes)
    strict = sim >= cos_strict
    phash = (ham <= max_hamming) & (sim >= cos_with_phash)
    reason = np.zeros(sim.shape, dtype=np.uint8)
    if variant_keys is not None:
        codes = np.unique(np.asarray(variant_keys), return_inverse=True)[1]
        same = codes[:, None] == codes[None, :]
        variant = same & (sim >= cos_variant)
        reason[variant] = 3
    if line_keys is not None:
        reason[same_key(line_keys) & (sim >= cos_line)] = 3
    reason[phash] = 2
    reason[strict] = 1
    np.fill_diagonal(reason, 0)
    return reason > 0, reason, sim


def same_key(keys: list[str | None]) -> np.ndarray:
    """N x N: both items have the same non-``None`` key."""
    known = np.array([k is not None for k in keys], dtype=bool)
    codes = np.unique(np.asarray([k or "" for k in keys], dtype=object), return_inverse=True)[1]
    return np.asarray((codes[:, None] == codes[None, :]) & known[:, None] & known[None, :])


def family_cap(
    order: list[int], groups: list[list[str | None]], cap: int = FAMILY_CAP
) -> dict[int, int]:
    """Cap every group at ``cap`` members, visiting ``order`` (kept items, best first).

    ``groups[g][k]`` is item ``k``'s key in grouping ``g`` (``None``: not grouped). An item is
    removed when any of its groups is already full; returns ``{removed: first kept member of
    the full group}``. Removed items do not count towards any group."""
    counts: list[dict[str, list[int]]] = [{} for _ in groups]
    removed: dict[int, int] = {}
    for k in order:
        full = next(
            (
                counts[g][key][0]
                for g, keys in enumerate(groups)
                if (key := keys[k]) is not None and len(counts[g].get(key, [])) >= cap
            ),
            None,
        )
        if full is not None:
            removed[k] = full
            continue
        for g, keys in enumerate(groups):
            if (key := keys[k]) is not None:
                counts[g].setdefault(key, []).append(k)
    return removed


def brand_mark(zs: dict[str, Any], category: str | None) -> str | None:
    """Which brand-mark margin removes this item (``badge`` / ``logo``), or ``None``."""
    if float(zs.get("badge_margin", -np.inf)) >= BADGE_MARGIN_MIN:
        return "badge"
    if (
        category not in LOGO_EXEMPT_CATEGORIES
        and float(zs.get("logo_margin", -np.inf)) >= LOGO_MARGIN_MIN
    ):
        return "logo"
    return None


def medoid_exclusions(
    ids: list[str],
    sim: np.ndarray,
    groups: list[list[str | None]],
    *,
    max_nn: float = MEDOID_MAX_NN_COSINE,
) -> dict[str, str]:
    """Kept id -> why it may not be an onboarding medoid (``family`` / ``near_duplicate``).

    ``sim`` is the kept items' cosine matrix, ``groups`` their design-family / model-line keys
    (``None``: ungrouped)."""
    out: dict[str, str] = {}
    for keys in groups:
        sizes = collections.Counter(k for k in keys if k is not None)
        for n, k in enumerate(keys):
            if k is not None and sizes[k] > 1:
                out[ids[n]] = "family"
    if len(ids) > 1:
        s = np.array(sim, dtype=np.float32, copy=True)
        np.fill_diagonal(s, -1.0)
        for n in np.flatnonzero(s.max(axis=1) >= max_nn).tolist():
            out.setdefault(ids[n], "near_duplicate")
    return dict(sorted(out.items()))


def leader_dedupe(dup: np.ndarray, sim: np.ndarray, priority: list[int]) -> dict[int, int]:
    """Greedy leader clustering. ``priority`` is a permutation of ``range(n)`` (best first).

    Returns ``{removed index: leader index}``. Every removed item is a direct duplicate of its
    leader, every leader is kept, and no two kept items are duplicates of each other.
    """
    n = dup.shape[0]
    kept = np.zeros(n, dtype=bool)
    removed: dict[int, int] = {}
    for k in priority:
        hits = np.flatnonzero(dup[k] & kept)
        if hits.size:
            removed[k] = int(hits[np.argmax(sim[k, hits])])
        else:
            kept[k] = True
    return removed


REASONS = {1: "near_duplicate", 2: "near_duplicate_phash", 3: "variant"}
FAMILY_CAP_REASON = "family_cap"


def resolve_duplicates(
    ids: list[str],
    vecs: np.ndarray,
    phashes: np.ndarray,
    scores: list[float],
    *,
    variant_keys: list[str] | None = None,
    line_keys: list[str | None] | None = None,
    cap_groups: list[list[str | None]] | None = None,
    white: list[bool] | None = None,
    **thresholds: Any,
) -> tuple[list[str], list[dict[str, Any]], dict[str, int]]:
    """Return (kept ids, removed rows, pair counts per rule).

    ``cap_groups`` (optional) are the groupings :func:`family_cap` applies to the leaders."""
    dup, reason, sim = duplicate_matrix(
        vecs, phashes, variant_keys, line_keys=line_keys, **thresholds
    )
    w = white if white is not None else [True] * len(ids)
    priority = sorted(range(len(ids)), key=lambda k: (not w[k], scores[k], ids[k]))
    removed_idx = leader_dedupe(dup, sim, priority)
    capped: dict[int, int] = {}
    if cap_groups is not None:
        capped = family_cap([k for k in priority if k not in removed_idx], cap_groups)
    ham = hamming_matrix(phashes)
    removed = [
        {
            "item_id": ids[k],
            "reason": FAMILY_CAP_REASON if k in capped else REASONS[int(reason[k, keep])],
            "kept": ids[keep],
            "cosine": round(float(sim[k, keep]), 4),
            "hamming": int(ham[k, keep]),
        }
        for k, keep in sorted((removed_idx | capped).items(), key=lambda kv: ids[kv[0]])
    ]
    kept = [ids[k] for k in range(len(ids)) if k not in removed_idx and k not in capped]
    upper = np.triu(np.ones(dup.shape, dtype=bool), k=1)
    pair_counts = {
        "all": int((dup & upper).sum()),
        **{name: int(((reason == code) & upper).sum()) for code, name in REASONS.items()},
    }
    return kept, removed, pair_counts


def run(
    paths: Paths,
    images_sd: StageDir,
    embed_sd: StageDir,
    ingest_sd: StageDir,
    *,
    force: bool = False,
) -> StageDir:
    params = {
        "non_product_threshold": NON_PRODUCT_THRESHOLD,
        "non_product_exempt": sorted(FLAT_GRAPHIC_CATEGORIES),
        "cosine_strict": COSINE_STRICT,
        "cosine_with_phash": COSINE_WITH_PHASH,
        "phash_max_hamming": PHASH_MAX_HAMMING,
        "cosine_variant": COSINE_VARIANT,
        "cosine_model_line": COSINE_MODEL_LINE,
        "family_cap": FAMILY_CAP,
        "badge_margin_min": BADGE_MARGIN_MIN,
        "logo_margin_min": LOGO_MARGIN_MIN,
        "logo_exempt": sorted(LOGO_EXEMPT_CATEGORIES),
        "medoid_max_nn_cosine": MEDOID_MAX_NN_COSINE,
        "scene_tag_threshold": SCENE_TAG_THRESHOLD,
        "room_shot": [ROOM_SHOT_MAX_WHITE, ROOM_SHOT_MIN_SCENE],
        "excluded_photo_kinds": sorted(EXCLUDED_PHOTO_KINDS),
        "white_bg_fraction": WHITE_BG_FRACTION,
        "model": DEDUPE_MODEL,
        "method": "leader",
    }
    inputs = {"images": images_sd.key, "embed": embed_sd.key, "ingest": ingest_sd.key}
    sd = stage_dir(paths.derived_dir, STAGE, stage_key(STAGE, CODE_VERSION, params, inputs))
    if sd.complete and not force:
        return sd
    sd.prepare()
    ids, vecs = load_embeddings(embed_sd, DEDUPE_MODEL)
    img = {r["item_id"]: r for r in load_images(images_sd)}
    items = {r["item_id"]: r for r in load_items(ingest_sd)}
    zs = load_zeroshot(embed_sd)
    score = {i: float(zs.get(i, {}).get("p_non_product", 0.0)) for i in ids}
    scene = {i: float(zs.get(i, {}).get("p_scene", 0.0)) for i in ids}

    kind = {
        i: photo_kind(img[i]["bg_white_fraction"], scene[i], items.get(i, {}).get("category"))
        for i in ids
    }

    removed: list[dict[str, Any]] = []
    keep_mask = []
    for i in ids:
        why = filter_row(
            i,
            score[i],
            kind=kind[i],
            item=items.get(i, {}),
            img=img[i],
            p_scene=scene[i],
            zs=zs.get(i, {}),
        )
        keep_mask.append(why is None)
        if why is not None:
            removed.append(why)
    mask = np.array(keep_mask, dtype=bool)
    ids1 = [i for i, m in zip(ids, keep_mask, strict=True) if m]
    vecs1 = vecs[mask]
    ph1 = np.array([img[i]["phash"] for i in ids1], dtype=np.uint64)
    vkeys = [family_of(items[i]) for i in ids1]
    lkeys = [items[i].get("model_line") for i in ids1]
    capkeys = [k if items[i]["brand"] else None for k, i in zip(vkeys, ids1, strict=True)]
    white = [img[i]["bg_white_fraction"] >= WHITE_BG_FRACTION for i in ids1]
    kept, dups, pair_counts = resolve_duplicates(
        ids1,
        vecs1,
        ph1,
        [score[i] for i in ids1],
        variant_keys=vkeys,
        line_keys=lkeys,
        cap_groups=[capkeys, lkeys],
        white=white,
    )
    pos1 = {i: n for n, i in enumerate(ids1)}
    kidx = [pos1[i] for i in kept]
    kept_sim = vecs1[kidx].astype(np.float32) @ vecs1[kidx].astype(np.float32).T
    no_medoid = medoid_exclusions(
        kept, kept_sim, [[capkeys[n] for n in kidx], [lkeys[n] for n in kidx]]
    )
    del kept_sim
    for d in dups:
        d["p_non_product"] = score[d["item_id"]]
    removed.extend(dups)
    photo = {
        i: {
            "photo_kind": kind[i],
            "p_scene": round(scene[i], 5),
            "bg_white_fraction": img[i]["bg_white_fraction"],
            "image_id": img[i]["image_id"],
            "image_source": img[i].get("image_source", "main"),
        }
        for i in sorted(kept)
    }

    # Distribution diagnostics on the pre-dedupe set (for threshold tuning).
    sim = vecs1.astype(np.float32) @ vecs1.astype(np.float32).T
    np.fill_diagonal(sim, -1.0)
    ham = hamming_matrix(ph1).astype(np.int32)
    np.fill_diagonal(ham, 99)
    iu = np.triu_indices(len(ids1), 1)
    nn_cos = sim.max(axis=1)
    nn_ham = ham.min(axis=1)
    by_reason = collections.Counter(r["reason"] for r in removed)
    scene_all = np.array([scene[i] for i in ids], dtype=np.float64)

    (sd.path / "kept.json").write_text(json.dumps(sorted(kept)), encoding="utf-8")
    (sd.path / "photo.json").write_text(json.dumps(photo), encoding="utf-8")
    (sd.path / "medoid_exclusions.json").write_text(json.dumps(no_medoid), encoding="utf-8")
    with (sd.path / "removed.jsonl").open("w", encoding="utf-8") as fh:
        for r in removed:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    sd.finish(
        {
            "code_version": CODE_VERSION,
            "params": params,
            "inputs": inputs,
            "n_input": len(ids),
            "n_removed_non_product": by_reason["non_product_shot"],
            "n_duplicate_pairs": pair_counts["all"],
            "duplicate_pairs_by_rule": pair_counts,
            "n_removed_near_duplicate": len(dups),
            "n_removed_by_reason": dict(sorted(by_reason.items())),
            "n_kept": len(kept),
            "n_removed_lifestyle_photo": by_reason["lifestyle_photo"],
            **revision_stats(
                removed,
                kept,
                no_medoid=no_medoid,
                items=items,
                family=dict(zip(ids1, vkeys, strict=True)),
                branded=dict(zip(ids1, capkeys, strict=True)),
            ),
            "photo_kind_counts": dict(
                collections.Counter(p["photo_kind"] for p in photo.values()).most_common()
            ),
            "photo_kind_counts_before_filter": dict(
                collections.Counter(kind.values()).most_common()
            ),
            "image_source_counts": dict(
                collections.Counter(p["image_source"] for p in photo.values()).most_common()
            ),
            "diagnostics": {
                "nn_cosine_percentiles": {
                    str(q): round(float(np.percentile(nn_cos, q)), 4) for q in (50, 90, 95, 99, 100)
                },
                "nn_hamming_percentiles": {
                    str(q): float(np.percentile(nn_ham, q)) for q in (0, 1, 5, 10, 50)
                },
                "pairs_cosine_at_least": {
                    str(c): int((sim[iu] >= c).sum()) for c in (0.9, 0.92, 0.95, 0.97, 0.98)
                },
                "pairs_hamming_at_most": {
                    str(h): int((ham[iu] <= h).sum()) for h in (0, 2, 4, 6, 8, 10)
                },
                "non_product_would_remove_at": {
                    str(t): int(sum(1 for i in ids if score[i] >= t))
                    for t in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98)
                },
                "non_product_exempt_at_threshold": int(
                    sum(
                        1
                        for i in ids
                        if score[i] >= NON_PRODUCT_THRESHOLD
                        and items.get(i, {}).get("category") in FLAT_GRAPHIC_CATEGORIES
                    )
                ),
                "scene_would_tag_at": {
                    str(t): int((scene_all >= t).sum()) for t in (0.15, 0.3, 0.5, 0.7, 0.9)
                },
            },
        }
    )
    return sd


def filter_row(
    item_id: str,
    p_non_product: float,
    *,
    kind: str,
    item: dict[str, Any],
    img: dict[str, Any],
    p_scene: float,
    zs: dict[str, Any],
) -> dict[str, Any] | None:
    """The removal row of an item that the per-item filters drop (non-product shot, room
    scene, brand mark), else ``None``."""
    exempt = item.get("category") in FLAT_GRAPHIC_CATEGORIES
    if p_non_product >= NON_PRODUCT_THRESHOLD and not exempt:
        return {
            "item_id": item_id,
            "reason": "non_product_shot",
            "p_non_product": p_non_product,
            "top_kind": zs.get("top_kind"),
        }
    if kind in EXCLUDED_PHOTO_KINDS:
        return {
            "item_id": item_id,
            "reason": "lifestyle_photo",
            "p_scene": p_scene,
            "bg_white_fraction": img["bg_white_fraction"],
            "image_source": img.get("image_source", "main"),
        }
    mark = brand_mark(zs, item.get("category"))
    if mark is not None:
        return {
            "item_id": item_id,
            "reason": "brand_mark",
            "mark": mark,
            "badge_margin": zs.get("badge_margin"),
            "logo_margin": zs.get("logo_margin"),
        }
    return None


def revision_stats(
    removed: list[dict[str, Any]],
    kept: list[str],
    *,
    no_medoid: dict[str, str],
    items: dict[str, dict[str, Any]],
    family: dict[str, str],
    branded: dict[str, str | None],
) -> dict[str, Any]:
    """Manifest counts of the Phase 5 catalog revision (brand marks, family cap, medoid
    exclusions and the largest remaining families / shared titles)."""
    by_reason = collections.Counter(r["reason"] for r in removed)
    titles = collections.Counter(items[i]["title"] for i in kept)
    fams = collections.Counter(family[i] for i in kept)
    branded_fams = collections.Counter(b for i in kept if (b := branded[i]) is not None)
    return {
        "n_removed_brand_mark": by_reason["brand_mark"],
        "brand_mark_by_kind": dict(
            collections.Counter(
                r["mark"] for r in removed if r["reason"] == "brand_mark"
            ).most_common()
        ),
        "n_removed_family_cap": by_reason[FAMILY_CAP_REASON],
        "n_medoid_excluded": len(no_medoid),
        "medoid_excluded_by_reason": dict(collections.Counter(no_medoid.values()).most_common()),
        "max_items_per_design_family": max(fams.values(), default=0),
        "max_items_per_branded_design_family": max(branded_fams.values(), default=0),
        "max_items_per_display_title": max(titles.values(), default=0),
        "n_items_sharing_display_title": sum(c for c in titles.values() if c > 1),
        "largest_display_titles": dict(titles.most_common(5)),
    }


def family_of(item: dict[str, Any]) -> str:
    """An ingest row's design family (computed for rows written before ``ingest/v4``)."""
    fam = item.get("design_family")
    return str(fam) if fam else design_family(item.get("brand"), str(item["title"]))


def load_medoid_exclusions(sd: StageDir) -> dict[str, str]:
    """Kept id -> reason it may not be an onboarding medoid (empty before ``dedupe/v5``)."""
    p = sd.path / "medoid_exclusions.json"
    if not p.is_file():
        return {}
    data: dict[str, str] = json.loads(p.read_text(encoding="utf-8"))
    return data


def load_kept(sd: StageDir) -> list[str]:
    kept: list[str] = json.loads((sd.path / "kept.json").read_text(encoding="utf-8"))
    return kept


def load_photo(sd: StageDir) -> dict[str, dict[str, Any]]:
    """Kept id -> ``{photo_kind, p_scene, bg_white_fraction}`` (empty for Phase 1 outputs)."""
    p = sd.path / "photo.json"
    if not p.is_file():
        return {}
    data: dict[str, dict[str, Any]] = json.loads(p.read_text(encoding="utf-8"))
    return data
