"""Zero-shot product-shot vs non-product scoring with the SigLIP 2 text tower (ADR-0001
cleaning, ADR-0002 decision 1). Used as a *filter* and a photo *tag* only, never as a rule that
drives recommendations.

Scoring ``class-mean-logit/v2`` (review ML-6: the Phase 1 score summed softmax mass over
prompts, so a class with more prompts got more mass):

1. Every prompt ``p`` gets the logit ``scale * cos(img, p)`` (the SigLIP bias is shared by all
   prompts and cancels below).
2. Each *kind* (``product``, ``room_scene``, ``material_swatch``, ...) gets the **mean** of its
   prompts' logits: a prompt ensemble. Duplicating or adding paraphrases of a prompt leaves it
   unchanged in expectation, so a kind's score does not grow with its prompt count.
3. ``p_non_product = sigmoid(max_{k in NON_PRODUCT_KINDS} L_k - max(L_product, L_room_scene))``:
   a two-class softmax between "a picture of the product" (a studio shot *or* a room scene that
   shows it: lifestyle photos are tagged, not filtered, UX-09) and "the best-matching
   non-product kind" (option grids, placeholders, logos, dimension drawings, swatches). Adding a
   kind that does not match an image cannot raise its score (the max ignores it), and the
   number of kinds does not add mass. v1 counted ``room_scene`` as non-product and used a
   generic "diagram" / "person" prompt: on the full catalog its >= 0.9 band was mostly real
   products photographed in a room, and wall art of people (contact sheets in
   docs/data/pipeline_report.md).
4. ``p_scene = sigmoid(L_room_scene - L_product)``: the lifestyle / room-photo score used by the
   UX-09 photo tag (see :mod:`tastegraph_pipeline.dedupe`).
5. **Brand marks in the photo** (Phase 5 catalog revision, QA3-X01; prompt set v4). Two
   margins over the product kind, kept apart from ``p_non_product`` (the kinds are not in
   :data:`PROMPTS`, so the non-product filter and its threshold are unchanged):
   ``badge_margin = L_badge_strip - L_product`` (a row of warranty / certification seals
   printed under the piece, typical of one marketplace seller's furniture shots) and
   ``logo_margin = L_logo_overlay - L_product`` (a brand logo, watermark or promotional text
   added to the image). The dedupe stage drops an item above either threshold; the
   thresholds come from contact sheets (docs/data/pipeline_report.md, Phase 5 run).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from tastegraph_pipeline.embedders import Embedder

PROMPT_SET_VERSION = "zeroshot-prompts/v4"
SCORING_VERSION = "class-mean-logit/v2"
PRODUCT_KIND = "product"
SCENE_KIND = "room_scene"
PICTURE_KINDS = (PRODUCT_KIND, SCENE_KIND)
"""Kinds that show the product itself; every other kind is a non-product kind."""

PROMPTS: dict[str, list[str]] = {
    "product": [
        "a product photo of a single item on a plain white background",
        "a studio catalog photo of a piece of furniture",
        "a cutout product image of a home decor object isolated on white",
        "a product photo of a lamp, a rug or a piece of furniture",
    ],
    "room_scene": [
        "a photo of a furnished room interior",
        "a lifestyle photo of a living room scene with several pieces of furniture",
    ],
    "option_grid": [
        "a chart of many small product thumbnails showing the available configurations",
        "a grid of product variants with text labels",
    ],
    "placeholder": [
        "a placeholder image with the text image coming soon",
        "a blank image with only text",
    ],
    "logo": ["a brand logo on a white background"],
    "dimension_drawing": [
        "a technical line drawing with dimension arrows and measurements in inches"
    ],
    "material_swatch": ["a close-up photo of a fabric swatch or material texture"],
}


BRAND_MARK_PROMPTS: dict[str, list[str]] = {
    "badge_strip": [
        "a furniture product photo with small certification badges and icons printed along "
        "the bottom"
    ],
    "logo_overlay": [
        "a product photo with a badge, a logo or promotional text added on top",
    ],
}
"""Brand-mark kinds (step 5). One prompt each: the contact sheets compared several
paraphrases and these two separated the marked photos best."""
BRAND_MARK_FIELDS = {"badge_strip": "badge_margin", "logo_overlay": "logo_margin"}


def brand_mark_margins(
    image_vecs: np.ndarray, text_vecs: np.ndarray, scale: float, kinds: list[str]
) -> dict[str, np.ndarray]:
    """``{badge_margin, logo_margin}``: each brand-mark kind's mean prompt logit minus the
    product kind's (``kinds[j]`` is prompt j's kind; it must include ``product``)."""
    names, kl = kind_logits(image_vecs, text_vecs, scale, kinds)
    prod = kl[:, names.index(PRODUCT_KIND)]
    return {
        field: kl[:, names.index(kind)] - prod
        for kind, field in BRAND_MARK_FIELDS.items()
        if kind in names
    }


def kind_logits(
    image_vecs: np.ndarray, text_vecs: np.ndarray, scale: float, kinds: list[str]
) -> tuple[list[str], np.ndarray]:
    """Mean prompt logit per kind: ``(kind names, N x K)``. ``kinds[j]`` is prompt j's kind."""
    logits = scale * (image_vecs.astype(np.float64) @ text_vecs.astype(np.float64).T)
    names = list(dict.fromkeys(kinds))
    cols = [logits[:, [j for j, k in enumerate(kinds) if k == name]].mean(axis=1) for name in names]
    return names, np.stack(cols, axis=1)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.asarray(0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=np.float64))))


def scores_from_kind_logits(names: list[str], kl: np.ndarray) -> dict[str, np.ndarray]:
    """``p_non_product``, ``p_scene`` and the argmax kind index from per-kind logits."""
    prod = kl[:, names.index(PRODUCT_KIND)]
    scene = kl[:, names.index(SCENE_KIND)] if SCENE_KIND in names else np.full_like(prod, -np.inf)
    non_idx = [i for i, n in enumerate(names) if n not in PICTURE_KINDS]
    non = kl[:, non_idx].max(axis=1)
    return {
        "p_non_product": sigmoid(non - np.maximum(prod, scene)),
        "p_scene": sigmoid(scene - prod),
        "top_kind": kl.argmax(axis=1),
    }


def zero_shot_scores(
    embedder: Embedder, image_vecs: np.ndarray
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    labels = [(kind, p) for kind, ps in PROMPTS.items() for p in ps]
    text = embedder.embed_texts([p for _, p in labels])
    scale, bias = embedder.logit_params()
    names, kl = kind_logits(image_vecs, text, scale, [k for k, _ in labels])
    sc = scores_from_kind_logits(names, kl)
    p_non, p_scene, top = sc["p_non_product"], sc["p_scene"], sc["top_kind"]
    mark_labels = [(PRODUCT_KIND, p) for p in PROMPTS[PRODUCT_KIND]] + [
        (kind, p) for kind, ps in BRAND_MARK_PROMPTS.items() for p in ps
    ]
    mark_text = embedder.embed_texts([p for _, p in mark_labels])
    marks = brand_mark_margins(image_vecs, mark_text, scale, [k for k, _ in mark_labels])
    rows = [
        {
            "p_non_product": round(float(p_non[n]), 5),
            "p_scene": round(float(p_scene[n]), 5),
            "top_kind": names[int(top[n])],
            **{field: round(float(v[n]), 4) for field, v in marks.items()},
        }
        for n in range(len(p_non))
    ]
    summary = {
        "prompt_set": PROMPT_SET_VERSION,
        "scoring": SCORING_VERSION,
        "kinds": {k: len(v) for k, v in PROMPTS.items()},
        "logit_scale": round(scale, 4),
        "logit_bias": round(bias, 4),
        "p_non_product_quantiles": quantiles(p_non),
        "p_non_product_histogram": histogram(p_non),
        "p_scene_quantiles": quantiles(p_scene),
        "p_scene_histogram": histogram(p_scene),
        "top_kind_counts": {names[i]: int((top == i).sum()) for i in range(len(names))},
        "brand_mark_prompts": BRAND_MARK_PROMPTS,
        **{f"{field}_quantiles": margin_quantiles(v) for field, v in marks.items()},
    }
    return rows, summary


def quantiles(values: np.ndarray) -> dict[str, float]:
    return {
        str(q): round(float(np.percentile(values, q)), 4)
        for q in (1, 5, 10, 25, 50, 75, 90, 95, 99)
    }


def margin_quantiles(values: np.ndarray) -> dict[str, float]:
    """Quantiles of a logit margin (unbounded, so :func:`histogram` does not apply)."""
    return {str(q): round(float(np.percentile(values, q)), 3) for q in (50, 90, 95, 99, 99.5, 99.9)}


def histogram(values: np.ndarray, bins: int = 10) -> list[dict[str, float | int]]:
    counts, edges = np.histogram(values, bins=bins, range=(0.0, 1.0))
    return [
        {"lo": round(float(edges[i]), 2), "hi": round(float(edges[i + 1]), 2), "n": int(c)}
        for i, c in enumerate(counts)
    ]
