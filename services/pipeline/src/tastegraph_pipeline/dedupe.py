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
   * **variants** (UX-08): same canonical brand and same display-title key
     (:func:`tastegraph_pipeline.normalize.variant_key`) *and* cosine >= ``COSINE_VARIANT``.
     These are the same product listed again in another colour or size; the ADR-0001
     "<= 2 variants per family" rule cannot see them because sizes are part of ABO names.
3. **Leader dedupe** (ML-4). Items are visited in priority order (clean white-background shot
   first, then lowest ``p_non_product``, then item id). An item that is a duplicate of an
   already kept *leader* is removed and attributed to its most similar leader; otherwise it is
   kept and becomes a leader. Unlike the Phase 1 union-find, two items that are not duplicates of
   each other can never remove one another through a chain ``a ~ b ~ c``: every removal is
   justified by a direct duplicate relation with a kept item.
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
kept leader, cosine, hamming, score), ``photo.json`` (kept id -> tag) and ``manifest.json``.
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
from tastegraph_pipeline.normalize import variant_key

STAGE = "dedupe"
CODE_VERSION_BASE = "dedupe/v4"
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
COSINE_VARIANT = 0.92
"""Same brand + same display title: contact sheets of the 0.92-0.95 band were all colour /
size variants of one product; 0.88-0.92 mixed variants with distinct designs (Solimo clocks)."""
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(dup, reason_code, sim)``: symmetric boolean duplicate relation (diagonal False), the
    rule that fired per pair (1 strict, 2 pHash, 3 variant; 0 none) and the cosine matrix."""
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
    reason[phash] = 2
    reason[strict] = 1
    np.fill_diagonal(reason, 0)
    return reason > 0, reason, sim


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


def resolve_duplicates(
    ids: list[str],
    vecs: np.ndarray,
    phashes: np.ndarray,
    scores: list[float],
    *,
    variant_keys: list[str] | None = None,
    white: list[bool] | None = None,
    **thresholds: Any,
) -> tuple[list[str], list[dict[str, Any]], dict[str, int]]:
    """Return (kept ids, removed rows, pair counts per rule)."""
    dup, reason, sim = duplicate_matrix(vecs, phashes, variant_keys, **thresholds)
    w = white if white is not None else [True] * len(ids)
    priority = sorted(range(len(ids)), key=lambda k: (not w[k], scores[k], ids[k]))
    removed_idx = leader_dedupe(dup, sim, priority)
    ham = hamming_matrix(phashes)
    removed = [
        {
            "item_id": ids[k],
            "reason": REASONS[int(reason[k, keep])],
            "kept": ids[keep],
            "cosine": round(float(sim[k, keep]), 4),
            "hamming": int(ham[k, keep]),
        }
        for k, keep in sorted(removed_idx.items(), key=lambda kv: ids[kv[0]])
    ]
    kept = [ids[k] for k in range(len(ids)) if k not in removed_idx]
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
        exempt = items.get(i, {}).get("category") in FLAT_GRAPHIC_CATEGORIES
        if score[i] >= NON_PRODUCT_THRESHOLD and not exempt:
            removed.append(
                {
                    "item_id": i,
                    "reason": "non_product_shot",
                    "p_non_product": score[i],
                    "top_kind": zs[i].get("top_kind"),
                }
            )
            keep_mask.append(False)
        elif kind[i] in EXCLUDED_PHOTO_KINDS:
            removed.append(
                {
                    "item_id": i,
                    "reason": "lifestyle_photo",
                    "p_scene": scene[i],
                    "bg_white_fraction": img[i]["bg_white_fraction"],
                    "image_source": img[i].get("image_source", "main"),
                }
            )
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    mask = np.array(keep_mask, dtype=bool)
    ids1 = [i for i, m in zip(ids, keep_mask, strict=True) if m]
    vecs1 = vecs[mask]
    ph1 = np.array([img[i]["phash"] for i in ids1], dtype=np.uint64)
    vkeys = [variant_key(items[i]["brand"], items[i]["title"]) for i in ids1]
    white = [img[i]["bg_white_fraction"] >= WHITE_BG_FRACTION for i in ids1]
    kept, dups, pair_counts = resolve_duplicates(
        ids1, vecs1, ph1, [score[i] for i in ids1], variant_keys=vkeys, white=white
    )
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
