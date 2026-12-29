"""Zero-shot product-shot vs non-product (lifestyle / swatch / diagram) scoring with the SigLIP 2
text tower (ADR-0001 cleaning, ADR-0002 decision 1). Used as a *filter* only, never as a rule
that drives recommendations.

Each image gets logits ``scale * cos(img, prompt) + bias`` against every prompt; a softmax over
all prompts (the bias cancels) gives a distribution, and ``p_non_product`` is the mass on the
non-product prompts. The dedupe stage applies a conservative threshold to it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from tastegraph_pipeline.embedders import Embedder

PROMPT_SET_VERSION = "zeroshot-prompts/v1"

PROMPTS: dict[str, list[str]] = {
    "product": [
        "a product photo of a single item on a plain white background",
        "a studio catalog photo of a piece of furniture",
        "a cutout product image of a home decor object isolated on white",
        "a product photo of a lamp, a rug or a piece of furniture",
    ],
    "non_product": [
        "a photo of a furnished room interior",
        "a lifestyle photo of a living room scene with several pieces of furniture",
        "a close-up photo of a fabric swatch or material texture",
        "a diagram showing product dimensions and measurements",
        "an infographic with text and icons",
        "a photo of a person",
    ],
}


def zero_shot_scores(
    embedder: Embedder, image_vecs: np.ndarray
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    labels = [(group, p) for group, ps in PROMPTS.items() for p in ps]
    text = embedder.embed_texts([p for _, p in labels])
    scale, bias = embedder.logit_params()
    probs = softmax_probs(image_vecs, text, scale)
    non = np.array([g == "non_product" for g, _ in labels])
    p_non = probs[:, non].sum(axis=1)
    top = probs.argmax(axis=1)
    rows = [
        {"p_non_product": round(float(p), 5), "top_prompt": labels[int(t)][1]}
        for p, t in zip(p_non, top, strict=True)
    ]
    summary = {
        "prompt_set": PROMPT_SET_VERSION,
        "logit_scale": round(scale, 4),
        "logit_bias": round(bias, 4),
        "p_non_product_quantiles": {
            q: round(float(np.percentile(p_non, q)), 4) for q in (1, 5, 10, 25, 50, 75, 90, 95, 99)
        },
        "p_non_product_histogram": histogram(p_non),
        "top_prompt_counts": {
            labels[i][1]: int((top == i).sum()) for i in range(len(labels)) if (top == i).any()
        },
    }
    return rows, summary


def softmax_probs(image_vecs: np.ndarray, text_vecs: np.ndarray, scale: float) -> np.ndarray:
    logits = scale * (image_vecs.astype(np.float64) @ text_vecs.astype(np.float64).T)
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def histogram(values: np.ndarray, bins: int = 10) -> list[dict[str, float | int]]:
    counts, edges = np.histogram(values, bins=bins, range=(0.0, 1.0))
    return [
        {"lo": round(float(edges[i]), 2), "hi": round(float(edges[i + 1]), 2), "n": int(c)}
        for i, c in enumerate(counts)
    ]
