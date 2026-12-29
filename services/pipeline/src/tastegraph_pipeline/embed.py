"""Stage 3 — embed: image embeddings per configured model (ADR-0002), plus the SigLIP
zero-shot product-shot scores consumed by the dedupe stage.

Output (``<derived>/embed/<key>/``): ``<model>.npy`` (N x D float32, L2-normalized, row order =
``ids.json``), ``zeroshot.json`` (per-item non-product probability, SigLIP only) and
``manifest.json`` (model id, revision, model_version, device, ms/image).
"""

from __future__ import annotations

import io
import json
import platform
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

from tastegraph_pipeline import embedders as _embedders
from tastegraph_pipeline import zeroshot as _zeroshot
from tastegraph_pipeline.cache import StageDir, code_digest, stage_dir, stage_key
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.embedders import PREPROCESSING_VERSION, Embedder, get_spec
from tastegraph_pipeline.images import DECODE_FORMATS, load_images
from tastegraph_pipeline.zeroshot import PROMPT_SET_VERSION, PROMPTS, zero_shot_scores

STAGE = "embed"
CODE_VERSION_BASE = "embed/v1"
CODE_VERSION = CODE_VERSION_BASE + "+" + code_digest(sys.modules[__name__], _embedders, _zeroshot)
DEFAULT_MODELS = ("siglip2-base",)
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
    pil = []
    for r in rows:
        data = (images_sd.path / "src" / f"{r['image_id']}.jpg").read_bytes()
        with Image.open(io.BytesIO(data), formats=DECODE_FORMATS) as im:
            pil.append(im.convert("RGB"))
    (sd.path / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
    out_models: list[dict[str, Any]] = []
    zeroshot_summary: dict[str, Any] | None = None
    for spec in specs:
        t_load = time.perf_counter()
        emb = Embedder.load(spec, device)
        load_s = time.perf_counter() - t_load
        t0 = time.perf_counter()
        vecs, timing = emb.embed_images(pil, batch_size=batch_size)
        total_s = time.perf_counter() - t0
        np.save(sd.path / f"{spec.name}.npy", vecs)
        norms = np.linalg.norm(vecs.astype(np.float64), axis=1)
        out_models.append(
            {
                "name": spec.name,
                "hf_id": spec.hf_id,
                "revision": spec.revision,
                "model_version": spec.model_version,
                "dim": int(vecs.shape[1]),
                "n": int(vecs.shape[0]),
                "device": emb.device,
                "batch_size": batch_size,
                "load_s": round(load_s, 2),
                "embed_total_s": round(total_s, 2),
                "timing": {k: round(v, 3) for k, v in timing.items()},
                "max_abs_norm_error": float(np.abs(norms - 1).max()),
            }
        )
        if spec.name == ZEROSHOT_MODEL:
            scores, zeroshot_summary = zero_shot_scores(emb, vecs)
            (sd.path / "zeroshot.json").write_text(
                json.dumps(dict(zip(ids, scores, strict=True))), encoding="utf-8"
            )
        del emb
    import torch

    sd.finish(
        {
            "code_version": CODE_VERSION,
            "params": params,
            "inputs": {"images": images_sd.key},
            "n_items": len(ids),
            "models": out_models,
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


def load_embeddings(sd: StageDir, model: str) -> tuple[list[str], np.ndarray]:
    ids = json.loads((sd.path / "ids.json").read_text(encoding="utf-8"))
    return ids, np.load(sd.path / f"{model}.npy")


def load_zeroshot(sd: StageDir) -> dict[str, dict[str, Any]]:
    """``item_id -> {"p_non_product": float, "top_prompt": str}`` (empty without SigLIP)."""
    p = sd.path / "zeroshot.json"
    if not p.is_file():
        return {}
    data: dict[str, dict[str, Any]] = json.loads(p.read_text(encoding="utf-8"))
    return data
