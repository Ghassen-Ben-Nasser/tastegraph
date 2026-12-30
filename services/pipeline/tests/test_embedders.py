from __future__ import annotations

import os

import numpy as np
import pytest
from PIL import Image

from tastegraph_pipeline.embedders import (
    MODEL_REGISTRY,
    PREPROCESSING_VERSION,
    get_spec,
    l2_normalize,
    preprocess,
)
from tastegraph_pipeline.testing import product_image
from tastegraph_pipeline.zeroshot import PROMPTS, histogram, kind_logits


def test_registry_and_versions() -> None:
    s = get_spec("siglip2-base")
    assert s.hf_id == "google/siglip2-base-patch16-256"
    assert s.revision == "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"  # ADR-0002 pin
    assert s.model_version == f"3f9f96cb90da+{PREPROCESSING_VERSION}"
    assert get_spec("dinov2-base").pooling == "pooler_output"
    assert set(MODEL_REGISTRY) >= {"siglip2-base", "dinov2-base"}
    with pytest.raises(KeyError, match="unknown model"):
        get_spec("nope")


def test_preprocess_pads_white_square() -> None:
    spec = get_spec("siglip2-base")
    img = Image.new("RGB", (256, 128), (0, 0, 0))
    a = preprocess(img, spec)
    assert a.shape == (3, 256, 256)
    assert a.dtype == np.float32
    assert np.allclose(a[:, 0, 0], 1.0)  # white pad -> (1 - 0.5) / 0.5
    assert np.allclose(a[:, 128, 128], -1.0)  # black content
    d = preprocess(product_image(1), get_spec("dinov2-base"))
    assert d.shape == (3, 224, 224)


def test_l2_normalize() -> None:
    out = l2_normalize(np.array([[3.0, 4.0], [1.0, 0.0]]))
    assert out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
    with pytest.raises(ValueError, match="zero"):
        l2_normalize(np.zeros((1, 3)))


def test_kind_logits_and_histogram() -> None:
    img = np.eye(3, dtype=np.float32)
    txt = np.eye(3, dtype=np.float32)
    names, kl = kind_logits(img, txt, 100.0, ["a", "b", "b"])
    assert names == ["a", "b"]
    assert np.allclose(kl[:, 0], [100.0, 0.0, 0.0])
    assert np.allclose(kl[:, 1], [0.0, 50.0, 50.0])  # mean over the kind's prompts
    h = histogram(np.array([0.05, 0.95, 0.96]))
    assert sum(b["n"] for b in h) == 3
    assert h[-1]["n"] == 2
    assert PROMPTS["product"]
    assert len(PROMPTS) > 2


@pytest.mark.model
@pytest.mark.skipif(
    os.environ.get("TG_TEST_MODELS") != "1", reason="set TG_TEST_MODELS=1 (loads SigLIP 2)"
)
def test_siglip_real_model_smoke() -> None:
    from tastegraph_pipeline.embedders import Embedder

    e = Embedder.load(get_spec("siglip2-base"))
    vecs, timing = e.embed_images([product_image(i) for i in range(4)], batch_size=2)
    assert vecs.shape == (4, 768)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-4)
    assert timing["forward_ms_per_image_steady"] > 0
    t = e.embed_texts(["a photo of a chair", "a photo of a rug"])
    assert t.shape == (2, 768)
    scale, _ = e.logit_params()
    assert scale > 1
