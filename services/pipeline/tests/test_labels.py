"""Facet-label vocabulary (review UX2-03): text-tower prompt vectors, cached, shipped in the
SigLIP 2 ``kmedoids`` artifact. The real model is never loaded here (injected embedder)."""

from __future__ import annotations

import os
import pathlib
import uuid

import numpy as np
import psycopg
import pytest

from tastegraph_ml.labels import DEFAULT_PHRASES, probe_prompts
from tastegraph_pipeline import dedupe, images, ingest, labels, load, project
from tastegraph_pipeline.blobstore import LocalFSStore
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.embedders import get_spec
from tastegraph_pipeline.testing import fake_embed_stage


def _fake_text(dim: int = 32) -> tuple[list[list[str]], labels.TextEmbedder]:
    calls: list[list[str]] = []

    def embed(texts: list[str]) -> np.ndarray:
        calls.append(list(texts))
        rng = np.random.default_rng(len(texts))
        v = rng.standard_normal((len(texts), dim)).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    return calls, embed


def test_build_embeds_the_probe_prompts_once_and_caches(abo_paths: Paths) -> None:
    calls, embed = _fake_text()
    sd = labels.build(abo_paths, embed_texts=embed)
    assert calls == [probe_prompts()]
    again = labels.build(abo_paths, embed_texts=embed)
    assert again.path == sd.path
    assert len(calls) == 1  # cache hit: the model is not loaded again
    art = labels.label_artifact(sd)
    assert art["phrases"] == list(DEFAULT_PHRASES)
    assert art["model"] == get_spec("siglip2-base").hf_id
    vecs = load.decode_b64_array(art["vectors"])
    assert vecs.shape == (len(DEFAULT_PHRASES), 32)
    np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert labels.summary(sd)["phrases"] == len(DEFAULT_PHRASES)


@pytest.mark.parametrize(
    "bad",
    [
        lambda t: np.zeros((len(t), 4), np.float32) + 2.0,  # not normalized
        lambda t: np.ones((len(t) - 1, 4), np.float32) / 2.0,  # one row short
        lambda t: np.full((len(t), 4), np.nan, np.float32),
    ],
)
def test_build_rejects_bad_vectors(abo_paths: Paths, bad: labels.TextEmbedder) -> None:
    with pytest.raises(ValueError, match="label vectors"):
        labels.build(abo_paths, embed_texts=bad)


DB_URL = os.environ.get("TG_TEST_DATABASE_URL")


@pytest.fixture
def fresh_db() -> str:
    if not DB_URL:
        pytest.skip("set TG_TEST_DATABASE_URL (throwaway pgvector Postgres)")
    name = f"tg_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(DB_URL, autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{name}"')
    base, _ = DB_URL.rsplit("/", 1)
    yield f"{base}/{name}"
    with psycopg.connect(DB_URL, autocommit=True) as c:
        c.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


@pytest.mark.integration
def test_load_ships_the_vocabulary_in_the_siglip_kmedoids_artifact(
    abo_paths: Paths, fresh_db: str, tmp_path: pathlib.Path
) -> None:
    sd_i = ingest.run(abo_paths, limit=None, seed=0)
    sd_img = images.run(abo_paths, sd_i, workers=1)
    sd_e = fake_embed_stage(abo_paths, sd_img)
    sd_d = dedupe.run(abo_paths, sd_img, sd_e, sd_i)
    sd_p = project.run(abo_paths, sd_e, sd_d, sd_i, pca_dim=8, k=5, seed=0)
    _, embed = _fake_text(32)
    sd_l = labels.build(abo_paths, embed_texts=embed)
    store = LocalFSStore(tmp_path / "media", "http://localhost:8000/media")
    m = load.run(
        abo_paths,
        ingest_sd=sd_i,
        images_sd=sd_img,
        embed_sd=sd_e,
        dedupe_sd=sd_d,
        project_sd=sd_p,
        database_url=fresh_db,
        store=store,
        labels_sd=sd_l,
    )
    assert m["label_vocabulary"]["phrases"] == len(DEFAULT_PHRASES)
    with psycopg.connect(fresh_db) as c:
        rows = c.execute(
            "SELECT model, artifact ? 'label_vocabulary' FROM projections "
            "WHERE kind = 'kmedoids' AND is_active ORDER BY model"
        ).fetchall()
        assert dict(rows) == {
            "facebook/dinov2-base": False,
            get_spec("siglip2-base").hf_id: True,
            "hybrid:siglip2+dinov2": False,
        }
        art = c.execute(
            "SELECT artifact->'label_vocabulary' FROM projections "
            "WHERE kind = 'kmedoids' AND is_active AND model = %s",
            (get_spec("siglip2-base").hf_id,),
        ).fetchone()
    assert art is not None
    assert art[0]["phrases"] == list(DEFAULT_PHRASES)
    assert load.decode_b64_array(art[0]["vectors"]).shape == (len(DEFAULT_PHRASES), 32)
    # A vocabulary of the wrong width is refused before anything is committed.
    _, wide = _fake_text(48)
    other = Paths(
        abo_dir=abo_paths.abo_dir, derived_dir=tmp_path / "d2", media_dir=abo_paths.media_dir
    )
    with pytest.raises(ValueError, match="48-d"):
        load.run(
            abo_paths,
            ingest_sd=sd_i,
            images_sd=sd_img,
            embed_sd=sd_e,
            dedupe_sd=sd_d,
            project_sd=sd_p,
            database_url=fresh_db,
            store=store,
            labels_sd=labels.build(other, embed_texts=wide),
        )
