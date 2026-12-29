"""Stage 4 — dedupe + non-product filter (ADR-0001 dedupe step 5 and the zero-shot filter).

1. **Non-product filter:** drop items whose SigLIP zero-shot ``p_non_product`` (see
   :mod:`tastegraph_pipeline.zeroshot`) is >= ``NON_PRODUCT_THRESHOLD``. In the slice the
   threshold is deliberately conservative (only near-certain diagrams / room scenes go); the
   full score distribution is recorded so Phase 2 can tune it.
2. **Near-duplicates:** two items are duplicates when their embedding cosine is
   >= ``COSINE_STRICT``, or when pHash Hamming distance <= ``PHASH_MAX_HAMMING`` *and* cosine
   >= ``COSINE_WITH_PHASH``. pHash alone is not used: it is computed on greyscale, so the colour
   variants ADR-0001 explicitly keeps (navy vs cream headboard, same shot) collide on it.
   Duplicate pairs form connected components (union-find); each component keeps one item
   (lowest ``p_non_product``, then lowest item id) and the rest are removed.

Output (``<derived>/dedupe/<key>/``): ``kept.json`` (item ids), ``removed.jsonl`` (id, reason,
partner, cosine, hamming, score) and ``manifest.json``.
"""

from __future__ import annotations

import collections
import json
import sys
from typing import Any

import numpy as np

from tastegraph_pipeline.cache import StageDir, code_digest, stage_dir, stage_key
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.embed import load_embeddings, load_zeroshot
from tastegraph_pipeline.images import load_images

STAGE = "dedupe"
CODE_VERSION_BASE = "dedupe/v1"
CODE_VERSION = CODE_VERSION_BASE + "+" + code_digest(sys.modules[__name__])

NON_PRODUCT_THRESHOLD = 0.9
COSINE_STRICT = 0.98
COSINE_WITH_PHASH = 0.95
PHASH_MAX_HAMMING = 4
DEDUPE_MODEL = "siglip2-base"


def hamming_matrix(phashes: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances of unsigned 64-bit hashes (N x N, uint8)."""
    ph = np.asarray(phashes, dtype=np.uint64)
    return np.bitwise_count(ph[:, None] ^ ph[None, :]).astype(np.uint8)


def duplicate_pairs(
    vecs: np.ndarray,
    phashes: np.ndarray,
    *,
    cos_strict: float = COSINE_STRICT,
    cos_with_phash: float = COSINE_WITH_PHASH,
    max_hamming: int = PHASH_MAX_HAMMING,
) -> list[tuple[int, int, float, int]]:
    """``(i, j, cosine, hamming)`` for every duplicate pair ``i < j``."""
    sim = vecs.astype(np.float64) @ vecs.astype(np.float64).T
    ham = hamming_matrix(phashes)
    dup = (sim >= cos_strict) | ((ham <= max_hamming) & (sim >= cos_with_phash))
    iu, ju = np.nonzero(np.triu(dup, k=1))
    return [(int(i), int(j), float(sim[i, j]), int(ham[i, j])) for i, j in zip(iu, ju, strict=True)]


def components(n: int, pairs: list[tuple[int, int, float, int]]) -> list[list[int]]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, _, _ in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    groups: dict[int, list[int]] = collections.defaultdict(list)
    for x in range(n):
        groups[find(x)].append(x)
    return [g for g in groups.values() if len(g) > 1]


def resolve_duplicates(
    ids: list[str],
    vecs: np.ndarray,
    phashes: np.ndarray,
    scores: list[float],
    **thresholds: Any,
) -> tuple[list[str], list[dict[str, Any]], int]:
    """Return (kept ids, removed rows, number of duplicate pairs)."""
    pairs = duplicate_pairs(vecs, phashes, **thresholds)
    partner: dict[int, tuple[int, float, int]] = {}
    for i, j, c, h in pairs:
        partner.setdefault(i, (j, c, h))
        partner.setdefault(j, (i, c, h))
    removed_idx: dict[int, int] = {}
    for comp in components(len(ids), pairs):
        keep = min(comp, key=lambda k: (scores[k], ids[k]))
        for k in comp:
            if k != keep:
                removed_idx[k] = keep
    removed = []
    sim_cache = vecs.astype(np.float64)
    ham = hamming_matrix(phashes)
    for k, keep in sorted(removed_idx.items(), key=lambda kv: ids[kv[0]]):
        removed.append(
            {
                "item_id": ids[k],
                "reason": "near_duplicate",
                "kept": ids[keep],
                "cosine": round(float(sim_cache[k] @ sim_cache[keep]), 4),
                "hamming": int(ham[k, keep]),
            }
        )
    kept = [ids[k] for k in range(len(ids)) if k not in removed_idx]
    return kept, removed, len(pairs)


def run(paths: Paths, images_sd: StageDir, embed_sd: StageDir, *, force: bool = False) -> StageDir:
    params = {
        "non_product_threshold": NON_PRODUCT_THRESHOLD,
        "cosine_strict": COSINE_STRICT,
        "cosine_with_phash": COSINE_WITH_PHASH,
        "phash_max_hamming": PHASH_MAX_HAMMING,
        "model": DEDUPE_MODEL,
    }
    inputs = {"images": images_sd.key, "embed": embed_sd.key}
    sd = stage_dir(paths.derived_dir, STAGE, stage_key(STAGE, CODE_VERSION, params, inputs))
    if sd.complete and not force:
        return sd
    sd.prepare()
    ids, vecs = load_embeddings(embed_sd, DEDUPE_MODEL)
    img = {r["item_id"]: r for r in load_images(images_sd)}
    zs = load_zeroshot(embed_sd)
    score = {i: float(zs.get(i, {}).get("p_non_product", 0.0)) for i in ids}

    removed: list[dict[str, Any]] = []
    keep_mask = []
    for i in ids:
        if score[i] >= NON_PRODUCT_THRESHOLD:
            removed.append(
                {
                    "item_id": i,
                    "reason": "non_product_shot",
                    "p_non_product": score[i],
                    "top_prompt": zs[i]["top_prompt"],
                }
            )
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    mask = np.array(keep_mask)
    ids1 = [i for i, m in zip(ids, keep_mask, strict=True) if m]
    vecs1 = vecs[mask]
    ph1 = np.array([img[i]["phash"] for i in ids1], dtype=np.uint64)
    kept, dups, n_pairs = resolve_duplicates(ids1, vecs1, ph1, [score[i] for i in ids1])
    for d in dups:
        d["p_non_product"] = score[d["item_id"]]
    removed.extend(dups)

    # Distribution diagnostics on the pre-dedupe set (for threshold tuning).
    sim = vecs1.astype(np.float64) @ vecs1.astype(np.float64).T
    np.fill_diagonal(sim, -1.0)
    ham = hamming_matrix(ph1).astype(np.int32)
    np.fill_diagonal(ham, 99)
    iu = np.triu_indices(len(ids1), 1)
    nn_cos = sim.max(axis=1)
    nn_ham = ham.min(axis=1)

    (sd.path / "kept.json").write_text(json.dumps(sorted(kept)), encoding="utf-8")
    with (sd.path / "removed.jsonl").open("w", encoding="utf-8") as fh:
        for r in removed:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    sd.finish(
        {
            "code_version": CODE_VERSION,
            "params": params,
            "inputs": inputs,
            "n_input": len(ids),
            "n_removed_non_product": sum(1 for r in removed if r["reason"] == "non_product_shot"),
            "n_duplicate_pairs": n_pairs,
            "n_removed_near_duplicate": len(dups),
            "n_kept": len(kept),
            "diagnostics": {
                "nn_cosine_percentiles": {
                    str(q): round(float(np.percentile(nn_cos, q)), 4) for q in (50, 90, 95, 99, 100)
                },
                "nn_hamming_percentiles": {
                    str(q): float(np.percentile(nn_ham, q)) for q in (0, 1, 5, 10, 50)
                },
                "pairs_cosine_at_least": {
                    str(c): int((sim[iu] >= c).sum()) for c in (0.9, 0.93, 0.95, 0.97, 0.98)
                },
                "pairs_hamming_at_most": {
                    str(h): int((ham[iu] <= h).sum()) for h in (0, 2, 4, 6, 8, 10)
                },
                "non_product_would_remove_at": {
                    str(t): int(sum(1 for i in ids if score[i] >= t))
                    for t in (0.5, 0.7, 0.8, 0.9, 0.95)
                },
            },
        }
    )
    return sd


def load_kept(sd: StageDir) -> list[str]:
    kept: list[str] = json.loads((sd.path / "kept.json").read_text(encoding="utf-8"))
    return kept
