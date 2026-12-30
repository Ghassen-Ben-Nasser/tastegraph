"""Stage 3 — embed: image embeddings per configured model (ADR-0002), the derived hybrid space,
plus the SigLIP zero-shot product-shot scores consumed by the dedupe stage.

Default models: SigLIP 2 and DINOv2 (served) and the held-out CLIP B/32 (``served: false``,
eval bundle only). When both SigLIP 2 and DINOv2 are present, ``hybrid.npy`` is derived from
them (:func:`tastegraph_pipeline.embedders.hybrid_embeddings`, ``w = HYBRID_W``).

Output (``<derived>/embed/<key>/``): ``<model>.npy`` (N x D float32, L2-normalized, row order =
``ids.json``), ``zeroshot.json`` (per-item non-product / scene probabilities, SigLIP only) and
``manifest.json`` (model id, revision, model_version, served flag, device, ms/image).
"""

from __future__ import annotations

import dataclasses
import io
import json
import os
import pathlib
import platform
import shutil
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

from tastegraph_pipeline import embedders as _embedders
from tastegraph_pipeline import zeroshot as _zeroshot
from tastegraph_pipeline.cache import (
    StageDir,
    code_digest,
    stage_dir,
    stage_key,
    write_json_atomic,
)
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.embedders import (
    HYBRID,
    PREPROCESSING_VERSION,
    Embedder,
    ModelSpec,
    get_spec,
    hybrid_embeddings,
)
from tastegraph_pipeline.images import DECODE_FORMATS, load_images
from tastegraph_pipeline.zeroshot import (
    PROMPT_SET_VERSION,
    PROMPTS,
    SCORING_VERSION,
    zero_shot_scores,
)

STAGE = "embed"
CODE_VERSION_BASE = "embed/v2"
CODE_VERSION = CODE_VERSION_BASE + "+" + code_digest(sys.modules[__name__], _embedders, _zeroshot)
DEFAULT_MODELS = ("siglip2-base", "dinov2-base", "clip-heldout")
ZEROSHOT_MODEL = "siglip2-base"


def run(
    paths: Paths,
    images_sd: StageDir,
    *,
    models: tuple[str, ...] = DEFAULT_MODELS,
    batch_size: int = 32,
    device: str | None = None,
    force: bool = False,
) -> StageDir:
    specs = [get_spec(m) for m in models]
    params = {
        "models": [{"name": s.name, "hf_id": s.hf_id, "revision": s.revision} for s in specs],
        "preprocessing": PREPROCESSING_VERSION,
        "zeroshot_prompts": PROMPT_SET_VERSION if ZEROSHOT_MODEL in models else None,
        "zeroshot_scoring": SCORING_VERSION if ZEROSHOT_MODEL in models else None,
        "hybrid": _hybrid_params(models),
    }
    # batch size and device do not change the vectors beyond float round-off, so they are not
    # part of the key (an MPS run and a CPU run share the cache).
    sd = stage_dir(
        paths.derived_dir, STAGE, stage_key(STAGE, CODE_VERSION, params, {"images": images_sd.key})
    )
    if sd.complete and not force:
        return sd
    sd.prepare()
    rows = load_images(images_sd)
    ids = [r["item_id"] for r in rows]
    pil: list[Image.Image] = []

    def images() -> list[Image.Image]:
        if not pil:
            for r in rows:
                data = (images_sd.path / "src" / f"{r['image_id']}.jpg").read_bytes()
                with Image.open(io.BytesIO(data), formats=DECODE_FORMATS) as im:
                    pil.append(im.convert("RGB"))
        return pil

    (sd.path / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
    out_models: list[dict[str, Any]] = []
    zeroshot_summary: dict[str, Any] | None = None
    for spec in specs:
        vc = _vector_cache(paths, spec, images_sd)
        emb: Embedder | None = None
        if (vc / "meta.json").is_file():  # `force` re-runs the stage, not the networks
            vecs = np.load(vc / "vecs.npy")
            entry = {**json.loads((vc / "meta.json").read_text(encoding="utf-8")), "cached": True}
        else:
            t_load = time.perf_counter()
            emb = Embedder.load(spec, device)
            load_s = time.perf_counter() - t_load
            t0 = time.perf_counter()
            vecs, timing = emb.embed_images(images(), batch_size=batch_size)
            total_s = time.perf_counter() - t0
            norms = np.linalg.norm(vecs.astype(np.float64), axis=1)
            entry = {
                "name": spec.name,
                "hf_id": spec.hf_id,
                "revision": spec.revision,
                "model_version": spec.model_version,
                "dim": int(vecs.shape[1]),
                "n": int(vecs.shape[0]),
                "served": spec.served,
                "device": emb.device,
                "batch_size": batch_size,
                "load_s": round(load_s, 2),
                "embed_total_s": round(total_s, 2),
                "timing": {k: round(v, 3) for k, v in timing.items()},
                "max_abs_norm_error": float(np.abs(norms - 1).max()),
            }
            vc.mkdir(parents=True, exist_ok=True)
            np.save(vc / "vecs.npy", vecs)
            write_json_atomic(vc / "meta.json", entry)
            entry = {**entry, "cached": False}
        _link_or_copy(vc / "vecs.npy", sd.path / f"{spec.name}.npy")
        out_models.append(entry)
        if spec.name == ZEROSHOT_MODEL:
            if emb is None:
                emb = Embedder.load(spec, device)  # text tower only; image vectors are cached
            scores, zeroshot_summary = zero_shot_scores(emb, vecs)
            (sd.path / "zeroshot.json").write_text(
                json.dumps(dict(zip(ids, scores, strict=True))), encoding="utf-8"
            )
        del emb
    hybrid_meta = _write_hybrid(sd) if params["hybrid"] is not None else None
    import torch

    sd.finish(
        {
            "code_version": CODE_VERSION,
            "params": params,
            "inputs": {"images": images_sd.key},
            "n_items": len(ids),
            "models": out_models,
            "hybrid": hybrid_meta,
            "zeroshot": zeroshot_summary,
            "zeroshot_prompts": PROMPTS,
            "env": {
                "torch": torch.__version__,
                "machine": platform.machine(),
                "platform": platform.platform(),
            },
        }
    )
    return sd


def _write_hybrid(sd: StageDir) -> dict[str, Any]:
    """Derive ``hybrid.npy`` from the two component spaces (ADR-0002 decision 7)."""
    t0 = time.perf_counter()
    parts = [np.load(sd.path / f"{p}.npy") for p in HYBRID.parts]
    h = hybrid_embeddings(parts[0], parts[1], HYBRID.w)
    np.save(sd.path / f"{HYBRID.name}.npy", h)
    hybrid_meta = {
        "name": HYBRID.name,
        "hf_id": HYBRID.hf_id,
        "model_version": HYBRID.model_version,
        "parts": list(HYBRID.parts),
        "w": HYBRID.w,
        "dim": int(h.shape[1]),
        "n": int(h.shape[0]),
        "served": True,
        "derived": True,
        "seconds": round(time.perf_counter() - t0, 3),
        "max_abs_norm_error": float(np.abs(np.linalg.norm(h.astype(np.float64), axis=1) - 1).max()),
        "pairwise_cosine": {p: _cosine_stats(x) for p, x in zip(HYBRID.parts, parts, strict=True)}
        | {HYBRID.name: _cosine_stats(h)},
    }
    return hybrid_meta


VECTOR_CACHE = "embed_vectors"
EMBEDDER_DIGEST = code_digest(_embedders)


def _vector_cache(paths: Paths, spec: ModelSpec, images_sd: StageDir) -> pathlib.Path:
    """Per-model image vectors, keyed on the model spec, the embedder code and the images stage
    only, so a zero-shot prompt or hybrid change re-runs the cheap parts, not every model."""
    key = stage_key(
        VECTOR_CACHE,
        EMBEDDER_DIGEST,
        {k: v for k, v in dataclasses.asdict(spec).items() if k != "served"},
        {"images": images_sd.key},
    )
    return paths.derived_dir / VECTOR_CACHE / spec.name / key[:16]


def _link_or_copy(src: pathlib.Path, dest: pathlib.Path) -> None:
    """Hard-link (no extra disk) or copy when the filesystem refuses links."""
    try:
        os.link(src, dest)
    except OSError:
        shutil.copyfile(src, dest)


def _hybrid_params(models: tuple[str, ...]) -> dict[str, Any] | None:
    if not all(p in models for p in HYBRID.parts):
        return None
    return {"parts": list(HYBRID.parts), "w": HYBRID.w, "model_version": HYBRID.model_version}


def _cosine_stats(x: np.ndarray, n_sample: int = 2000, seed: int = 0) -> dict[str, float]:
    """Mean / std of off-diagonal pairwise cosine on a fixed random subsample (ADR-0002
    decision 7 caveat: the two models' cosine distributions differ)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(x.shape[0], size=min(n_sample, x.shape[0]), replace=False)
    sub = x[np.sort(idx)].astype(np.float64)
    sim = sub @ sub.T
    off = sim[~np.eye(len(sub), dtype=bool)]
    return {"mean": round(float(off.mean()), 4), "std": round(float(off.std()), 4)}


def spaces(sd: StageDir) -> list[dict[str, Any]]:
    """Every embedding space in an embed stage: network models plus the derived hybrid."""
    m = sd.manifest()
    out: list[dict[str, Any]] = list(m["models"])
    if m.get("hybrid"):
        out.append(m["hybrid"])
    return out


def served_spaces(sd: StageDir) -> list[str]:
    """Names of the spaces that may be loaded into the DB (never the held-out model)."""
    return [s["name"] for s in spaces(sd) if s.get("served", True)]


def load_embeddings(sd: StageDir, model: str) -> tuple[list[str], np.ndarray]:
    ids = json.loads((sd.path / "ids.json").read_text(encoding="utf-8"))
    return ids, np.load(sd.path / f"{model}.npy")


def load_zeroshot(sd: StageDir) -> dict[str, dict[str, Any]]:
    """``item_id -> {"p_non_product", "p_scene", "top_kind"}`` (empty without SigLIP)."""
    p = sd.path / "zeroshot.json"
    if not p.is_file():
        return {}
    data: dict[str, dict[str, Any]] = json.loads(p.read_text(encoding="utf-8"))
    return data
