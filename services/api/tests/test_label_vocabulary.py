"""Zero-shot facet labels wired through the API (review UX2-03).

The pipeline ships the phrase vectors in the SigLIP 2 ``kmedoids`` artifact; the API builds a
``LabelVocabulary`` over the space's image vectors and gives it to B / C / hybrid.
"""

from __future__ import annotations

import base64
import json
from typing import Any

import numpy as np
import pytest
from sqlalchemy import text

from tastegraph_api.catalog_store import decode_label_vocabulary
from tastegraph_api.schemas import EmbeddingModelName
from tastegraph_ml.testing import synthetic_catalog

pytestmark = pytest.mark.anyio


def _artifact(vecs: np.ndarray, phrases: list[str]) -> dict[str, Any]:
    arr = np.ascontiguousarray(vecs, dtype="<f4")
    return {
        "phrases": phrases,
        "vectors": {
            "dtype": "<f4",
            "shape": list(arr.shape),
            "b64": base64.b64encode(arr.tobytes()).decode("ascii"),
        },
    }


def test_decode_label_vocabulary_builds_and_rejects() -> None:
    view = synthetic_catalog(n=60)
    vecs = view.embeddings[:3]
    vocab = decode_label_vocabulary(_artifact(vecs, ["a", "b", "c"]), view)
    assert vocab is not None
    assert vocab.phrases == ("a", "b", "c")
    assert vocab.label([view.item_ids[0]]) is not None
    assert decode_label_vocabulary(None, view) is None
    assert decode_label_vocabulary({}, view) is None
    narrow = _artifact(vecs[:, :4], ["a", "b", "c"])
    assert decode_label_vocabulary(narrow, view) is None  # width mismatch: ignored, logged
    assert decode_label_vocabulary(_artifact(vecs, ["a", "b"]), view) is None  # count mismatch
    bad = _artifact(vecs, ["a", "b", "c"])
    bad["vectors"]["b64"] = "not base64!"
    assert decode_label_vocabulary(bad, view) is None
    assert decode_label_vocabulary({"phrases": ["a"]}, view) is None


async def test_bayes_facets_are_named_by_the_shipped_phrases(make_client: Any) -> None:
    await _check_labels(await make_client(default_strategy="bayes_bt"))


async def test_multifacet_facets_are_named_by_the_shipped_phrases(make_client: Any) -> None:
    await _check_labels(await make_client(default_strategy="multifacet"))


async def _check_labels(api: Any) -> None:
    cat = api.runtime.catalogs.get(EmbeddingModelName.SIGLIP2_BASE)
    assert cat is not None
    view = cat.view
    target = int(view.cluster_labels[0])
    rows = np.flatnonzero(view.cluster_labels == target)[:6]
    centre = view.embeddings[rows].mean(axis=0)
    rng = np.random.default_rng(0)
    others = rng.standard_normal((5, view.dim))
    vecs = np.vstack([centre, others])
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    phrases = ["warm walnut", "p1", "p2", "p3", "p4", "p5"]
    engine = api.runtime.engine
    update = text(
        "UPDATE projections SET artifact = CAST(:a AS jsonb) "
        "WHERE kind = 'kmedoids' AND is_active AND model = :m"
    )
    try:
        async with engine.begin() as conn:
            await conn.execute(
                update,
                {
                    "a": json.dumps({"label_vocabulary": _artifact(vecs, phrases)}),
                    "m": view.embedding_model,
                },
            )
        await api.runtime.catalogs.load(engine)
        assert api.runtime.catalogs.label_vocabulary is not None
        sid, auth = await api.new_session()
        for r in rows:
            assert (await api.swipe(sid, auth, view.item_ids[int(r)])).status_code == 201
        prof = await api.http.get(f"/v1/sessions/{sid}/profile", headers=auth)
        assert prof.status_code == 200, prof.text
        labels = [f["label"] for f in prof.json()["facets"]]
        assert labels, prof.text
        assert any(str(lab).startswith("warm walnut") for lab in labels), labels
    finally:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "UPDATE projections SET artifact = NULL "
                    "WHERE kind = 'kmedoids' AND is_active AND model = :m"
                ),
                {"m": view.embedding_model},
            )
        await api.runtime.catalogs.load(engine)
    assert api.runtime.catalogs.label_vocabulary is None
