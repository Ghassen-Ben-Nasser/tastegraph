"""Facet-label vocabulary: the aesthetic phrases embedded with the SigLIP 2 text tower (UX2-03).

The ML side (:mod:`tastegraph_ml.labels`) names a facet by the phrases closest to the mean
SigLIP 2 *image* vector of its items. The pipeline embeds the phrases once
(:func:`tastegraph_ml.labels.probe_prompts`, text tower of the served SigLIP 2 model, same
revision as the image vectors) and ships them with the catalog:

* cached under ``data/derived/labels/<key>/`` (``vectors.npy`` + ``manifest.json``), keyed by
  the prompts and the model version, so a re-seed does not load the model again;
* stored in the database inside the SigLIP 2 ``kmedoids`` projection's ``artifact`` JSONB as
  ``label_vocabulary = {phrases, prompts, template, vectors: {dtype, shape, b64}, key}``
  (:func:`label_artifact`). That keeps the frozen migration 0001 untouched (its
  ``projections.kind`` check allows only ``pca`` / ``umap2d`` / ``kmedoids``), and the vocabulary
  is activated and rolled back together with the projection version it belongs to.

The API reads it back and builds a :class:`~tastegraph_ml.labels.LabelVocabulary` over the
SigLIP 2 catalog's image vectors. Labels are words only: they never rank (tested in
``packages/ml``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from tastegraph_pipeline.cache import StageDir, stage_dir, stage_key, write_json_atomic
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.embedders import get_spec

STAGE = "labels"
CODE_VERSION = "labels/v1"
LABEL_MODEL = "siglip2-base"
"""The served space whose text tower shares its embedding space with its image vectors."""

TextEmbedder = Callable[[list[str]], np.ndarray]


def vocabulary_inputs() -> tuple[list[str], list[str], str]:
    """``(phrases, prompts, template)`` from :mod:`tastegraph_ml.labels`."""
    from tastegraph_ml.labels import DEFAULT_PHRASES, PROMPT_TEMPLATE, probe_prompts

    phrases = list(DEFAULT_PHRASES)
    return phrases, probe_prompts(phrases), PROMPT_TEMPLATE


def _default_embedder() -> TextEmbedder:  # pragma: no cover - loads the real model
    from tastegraph_pipeline.embedders import Embedder

    emb = Embedder.load(get_spec(LABEL_MODEL))
    return emb.embed_texts


def build(paths: Paths, *, embed_texts: TextEmbedder | None = None) -> StageDir:
    """Embed the label prompts (cached). ``embed_texts`` is injectable for tests."""
    phrases, prompts, template = vocabulary_inputs()
    spec = get_spec(LABEL_MODEL)
    key = stage_key(
        STAGE,
        CODE_VERSION,
        {"prompts": prompts, "template": template},
        {"model": spec.hf_id, "model_version": spec.model_version},
    )
    sd = stage_dir(paths.derived_dir, STAGE, key)
    if sd.complete:
        return sd
    sd.prepare()
    vecs = np.asarray((embed_texts or _default_embedder())(prompts), dtype=np.float32)
    if vecs.ndim != 2 or vecs.shape[0] != len(prompts) or not np.all(np.isfinite(vecs)):
        raise ValueError(f"label vectors: expected ({len(prompts)}, D) finite, got {vecs.shape}")
    norms = np.linalg.norm(vecs.astype(np.float64), axis=1)
    if float(np.max(np.abs(norms - 1.0))) > 1e-3:
        raise ValueError("label vectors must be L2-normalized")
    np.save(sd.path / "vectors.npy", vecs, allow_pickle=False)
    write_json_atomic(
        sd.manifest_path,
        {
            "stage": STAGE,
            "code_version": CODE_VERSION,
            "key": key,
            "model": spec.hf_id,
            "model_version": spec.model_version,
            "template": template,
            "phrases": phrases,
            "prompts": prompts,
            "dim": int(vecs.shape[1]),
        },
    )
    return sd


def label_artifact(sd: StageDir) -> dict[str, Any]:
    """The ``label_vocabulary`` value stored in the SigLIP 2 ``kmedoids`` artifact."""
    from tastegraph_pipeline.load import b64_array

    m = sd.manifest()
    vecs = np.load(sd.path / "vectors.npy", allow_pickle=False)
    return {
        "key": m["key"],
        "model": m["model"],
        "model_version": m["model_version"],
        "template": m["template"],
        "phrases": list(m["phrases"]),
        "prompts": list(m["prompts"]),
        "vectors": b64_array(vecs),
    }


def summary(sd: StageDir) -> dict[str, Any]:
    """Short, JSON-able description for the load manifest."""
    m = sd.manifest()
    return {"key": str(m["key"])[:16], "phrases": len(m["phrases"]), "model": m["model"]}


__all__ = ["CODE_VERSION", "LABEL_MODEL", "STAGE", "build", "label_artifact", "summary"]
