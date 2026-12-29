"""Image (and text) embedders, configured by a registry (ADR-0002).

Adding a model is configuration only: add a :class:`ModelSpec` to :data:`MODEL_REGISTRY`
(``pooling="image_features"`` for CLIP/SigLIP-style towers, ``"pooler_output"`` for
DINOv2-style backbones) and pass its name to ``--models``. ``facebook/dinov2-base`` is already
registered (Phase 2) with the ADR-0002 pinned revision.

Preprocessing ``pad-white-square/v1`` (ADR-0002 decision 4), identical for every model: pad
to a square on white (RGB 255), resize to the model's input size with its resample filter,
rescale to [0, 1], normalize with the model's mean/std. No center crop. Vectors are
L2-normalized in float32 and checked (``| ||v|| - 1 | < 1e-4``).
"""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

PREPROCESSING_VERSION = "pad-white-square/v1"
NORM_TOLERANCE = 1e-4


@dataclass(frozen=True)
class ModelSpec:
    name: str
    """Short served name (OpenAPI ``EmbeddingModelName``), e.g. ``siglip2-base``."""
    hf_id: str
    revision: str
    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    resample: int
    """PIL resample filter (2 = bilinear, 3 = bicubic)."""
    pooling: Literal["image_features", "pooler_output"]
    dim: int
    has_text: bool = False
    text_max_length: int = 64
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def model_version(self) -> str:
        """``<hf revision sha[:12]>+<preprocessing version>`` (ADR-0002 decision 6)."""
        return f"{self.revision[:12]}+{PREPROCESSING_VERSION}"


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "siglip2-base": ModelSpec(
        name="siglip2-base",
        hf_id="google/siglip2-base-patch16-256",
        revision="3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab",
        image_size=256,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        resample=2,
        pooling="image_features",
        dim=768,
        has_text=True,
        text_max_length=64,
    ),
    "dinov2-base": ModelSpec(
        name="dinov2-base",
        hf_id="facebook/dinov2-base",
        revision="f9e44c814b77203eaa57a6bdbbd535f21ede1415",
        image_size=224,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        resample=3,
        pooling="pooler_output",
        dim=768,
    ),
}


def get_spec(name: str) -> ModelSpec:
    try:
        return MODEL_REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown model {name!r}; registered: {sorted(MODEL_REGISTRY)}") from None


def preprocess(img: Image.Image, spec: ModelSpec) -> NDArray[np.float32]:
    """``pad-white-square/v1``: returns CHW float32."""
    img = img.convert("RGB")
    w, h = img.size
    side = max(w, h)
    if w != h:
        canvas = Image.new("RGB", (side, side), (255, 255, 255))
        canvas.paste(img, ((side - w) // 2, (side - h) // 2))
        img = canvas
    if side != spec.image_size:
        img = img.resize((spec.image_size, spec.image_size), Image.Resampling(spec.resample))
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - np.asarray(spec.mean, dtype=np.float32)) / np.asarray(spec.std, dtype=np.float32)
    return np.ascontiguousarray(a.transpose(2, 0, 1))


def l2_normalize(x: NDArray[np.floating[Any]]) -> NDArray[np.float32]:
    x64 = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x64, axis=1, keepdims=True)
    if np.any(n == 0) or not np.all(np.isfinite(n)):
        raise ValueError("cannot normalize zero / non-finite vectors")
    out = (x64 / n).astype(np.float32)
    dev = np.abs(np.linalg.norm(out.astype(np.float64), axis=1) - 1.0).max()
    if not dev < NORM_TOLERANCE:
        raise AssertionError(f"normalization check failed: max | ||v|| - 1 | = {dev}")
    return np.asarray(out, dtype=np.float32)


def pick_device() -> str:
    import torch

    forced = os.environ.get("TASTEGRAPH_DEVICE")
    if forced:
        return forced
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _as_tensor(out: Any) -> Any:
    """``get_image_features`` returns a tensor in transformers 4.x and may return a model
    output with ``pooler_output`` in newer releases; accept both."""
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "image_embeds"):
        return out.image_embeds
    if hasattr(out, "text_embeds"):
        return out.text_embeds
    return out


class Embedder:
    """A loaded model. Construct with :meth:`load`; inference only (``torch.inference_mode``)."""

    def __init__(self, spec: ModelSpec, model: Any, tokenizer: Any, device: str):
        self.spec = spec
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    @classmethod
    def load(cls, spec: ModelSpec, device: str | None = None) -> Embedder:
        import torch
        from transformers import AutoModel, AutoTokenizer

        dev = device or pick_device()
        model = AutoModel.from_pretrained(spec.hf_id, revision=spec.revision, dtype=torch.float32)
        model = model.eval().to(dev)
        tok = (
            AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision)
            if spec.has_text
            else None
        )
        return cls(spec, model, tok, dev)

    def _sync(self) -> None:
        import torch

        if self.device == "mps":
            torch.mps.synchronize()
        elif self.device.startswith("cuda"):
            torch.cuda.synchronize()

    def _forward_images(self, pixel_values: Any) -> Any:
        if self.spec.pooling == "image_features":
            return _as_tensor(self.model.get_image_features(pixel_values=pixel_values))
        return self.model(pixel_values=pixel_values).pooler_output

    def embed_images(
        self, images: Sequence[Image.Image], *, batch_size: int = 32
    ) -> tuple[NDArray[np.float32], dict[str, float]]:
        """Return ``(N x D float32 L2-normalized, timing)``. Timing separates CPU preprocessing
        from device forward time (synchronized), excluding the first (warm-up) batch."""
        import torch

        t0 = time.perf_counter()
        arr = np.stack([preprocess(im, self.spec) for im in images])
        t_pre = time.perf_counter() - t0
        feats: list[NDArray[np.float32]] = []
        fwd: list[tuple[int, float]] = []
        with torch.inference_mode():
            for i in range(0, len(arr), batch_size):
                pv = torch.from_numpy(arr[i : i + batch_size]).to(self.device)
                self._sync()
                t1 = time.perf_counter()
                out = self._forward_images(pv)
                self._sync()
                fwd.append((len(pv), time.perf_counter() - t1))
                feats.append(out.float().cpu().numpy())
        emb = l2_normalize(np.concatenate(feats))
        if emb.shape[1] != self.spec.dim:
            raise AssertionError(
                f"{self.spec.name}: expected dim {self.spec.dim}, got {emb.shape[1]}"
            )
        steady = fwd[1:] if len(fwd) > 1 else fwd
        n_steady = sum(n for n, _ in steady)
        timing = {
            "preprocess_ms_per_image": 1000 * t_pre / max(len(images), 1),
            "forward_ms_per_image_incl_warmup": 1000 * sum(t for _, t in fwd) / max(len(images), 1),
            "forward_ms_per_image_steady": 1000 * sum(t for _, t in steady) / max(n_steady, 1),
            "first_batch_s": fwd[0][1] if fwd else 0.0,
        }
        return emb, timing

    def embed_texts(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Text tower (SigLIP): lower-cased, padded to ``max_length`` (ADR-0002 decision 1)."""
        import torch

        if self.tokenizer is None:
            raise ValueError(f"{self.spec.name} has no text tower")
        tok = self.tokenizer(
            [t.lower() for t in texts],
            padding="max_length",
            max_length=self.spec.text_max_length,
            truncation=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            out = _as_tensor(
                self.model.get_text_features(input_ids=tok["input_ids"].to(self.device))
            )
        return l2_normalize(out.float().cpu().numpy())

    def logit_params(self) -> tuple[float, float]:
        """SigLIP ``(exp(logit_scale), logit_bias)`` for zero-shot sigmoid probabilities."""
        scale = float(self.model.logit_scale.exp().item())
        bias = float(self.model.logit_bias.item()) if hasattr(self.model, "logit_bias") else 0.0
        return scale, bias
