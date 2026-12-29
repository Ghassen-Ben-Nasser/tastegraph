"""Quick on-device timing of image embedders on synthetic images (Apple MPS if available).

Not part of the pipeline: a Phase 0 measurement for ADR-0002. Synthetic noise images are used
because the ABO image archive is not yet extracted; throughput does not depend on content.

    uv run --no-project --python 3.12 --with torch --with transformers --with pillow \
        python scripts/survey/time_embedders.py --models facebook/dinov2-base \
        laion/CLIP-ViT-B-32-laion2B-s34B-b79K --n 32 --batch 32 --repeats 5

Prints one JSON line per model: device, output dim, L2 norm check, ms/image (median of repeats).
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


def synthetic_images(n: int, size: int = 256, seed: int = 0) -> list[Image.Image]:
    rng = np.random.default_rng(seed)
    return [
        Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8), "RGB")
        for _ in range(n)
    ]


def embed(model: torch.nn.Module, model_id: str, pixel_values: torch.Tensor) -> torch.Tensor:
    if "dinov2" in model_id:
        out = model(pixel_values=pixel_values)
        return out.pooler_output  # layer-normed CLS token, 768-d
    return model.get_image_features(pixel_values=pixel_values)


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    images = synthetic_images(args.n)
    for model_id in args.models:
        processor = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id).eval().to(device)
        t0 = time.perf_counter()
        pv = processor(images=images, return_tensors="pt")["pixel_values"]
        preprocess_s = time.perf_counter() - t0
        pv = pv.to(device)
        with torch.inference_mode():
            embed(model, model_id, pv[: args.batch])  # warm-up (kernel compilation)
            sync(device)
            times = []
            for _ in range(args.repeats):
                t1 = time.perf_counter()
                feats = []
                for i in range(0, args.n, args.batch):
                    feats.append(embed(model, model_id, pv[i : i + args.batch]))
                sync(device)
                times.append(time.perf_counter() - t1)
            emb = torch.cat(feats).float()
            emb = torch.nn.functional.normalize(emb, dim=-1).cpu().numpy()
        med = statistics.median(times)
        print(
            json.dumps(
                {
                    "model": model_id,
                    "device": device,
                    "torch": torch.__version__,
                    "machine": platform.machine(),
                    "input_shape": list(pv.shape),
                    "dim": int(emb.shape[1]),
                    "l2_norm_after_normalize_max_abs_err": float(
                        np.abs(np.linalg.norm(emb, axis=1) - 1).max()
                    ),
                    "params_million": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
                    "n_images": args.n,
                    "batch": args.batch,
                    "forward_median_s": round(med, 4),
                    "forward_ms_per_image": round(1000 * med / args.n, 2),
                    "preprocess_ms_per_image_cpu": round(1000 * preprocess_s / args.n, 2),
                }
            ),
            flush=True,
        )
        del model
        if device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
