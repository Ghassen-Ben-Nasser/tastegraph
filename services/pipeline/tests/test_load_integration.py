"""End-to-end: synthetic ABO -> ingest -> images -> (fake) embed -> dedupe -> project -> load
into a throwaway pgvector Postgres, then rebuild a ``CatalogView`` from the DB rows exactly
the way the API is expected to. Run with::

    docker run -d --name tg-p1-pipe-pg -e POSTGRES_USER=tastegraph \\
        -e POSTGRES_PASSWORD=tastegraph -e POSTGRES_DB=tastegraph \\
        -p 127.0.0.1:55441:5432 pgvector/pgvector:pg16
    TG_TEST_DATABASE_URL=postgresql://tastegraph:tastegraph@localhost:55441/tastegraph \\
        uv run pytest services/pipeline/tests/test_load_integration.py
"""

from __future__ import annotations

import os
import pathlib
import uuid

import numpy as np
import psycopg
import pytest

from tastegraph_ml.catalog import CatalogView
from tastegraph_pipeline import dedupe, images, ingest, load, project
from tastegraph_pipeline.blobstore import LocalFSStore
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.embedders import get_spec
from tastegraph_pipeline.testing import fake_embed_stage

DB_URL = os.environ.get("TG_TEST_DATABASE_URL")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not DB_URL, reason="set TG_TEST_DATABASE_URL (throwaway pgvector Postgres)"),
]


@pytest.fixture
def fresh_db() -> str:
    assert DB_URL
    name = f"tg_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(DB_URL, autocommit=True) as c:
        c.execute(f'CREATE DATABASE "{name}"')
    base, _ = DB_URL.rsplit("/", 1)
    yield f"{base}/{name}"
    with psycopg.connect(DB_URL, autocommit=True) as c:
        c.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


def _stages(paths: Paths, limit: int | None) -> dict[str, object]:
    sd_i = ingest.run(paths, limit=limit, seed=0)
    sd_img = images.run(paths, sd_i, workers=1)
    sd_e = fake_embed_stage(paths, sd_img)
    sd_d = dedupe.run(paths, sd_img, sd_e)
    sd_p = project.run(paths, sd_e, sd_d, pca_dim=8, k=5, seed=0)
    return {
        "ingest_sd": sd_i,
        "images_sd": sd_img,
        "embed_sd": sd_e,
        "dedupe_sd": sd_d,
        "project_sd": sd_p,
    }


def test_load_is_idempotent_and_catalog_view_builds(
    abo_paths: Paths, fresh_db: str, tmp_path: pathlib.Path
) -> None:
    store = LocalFSStore(tmp_path / "media", "http://localhost:8000/media")
    st = _stages(abo_paths, None)
    m1 = load.run(abo_paths, **st, database_url=fresh_db, store=store)  # type: ignore[arg-type]
    n = m1["n_items"]
    assert m1["db_rows_items"] == n
    assert m1["db_rows_embeddings"] == n
    assert m1["db_rows_projections"] == 3
    assert m1["db_rows_projection_points"] == 3 * n
    assert m1["media"]["uploaded"] == 2 * n
    assert m1["hnsw_indexes"][0].startswith("ix_embeddings_hnsw_")

    m2 = load.run(abo_paths, **st, database_url=fresh_db, store=store)  # type: ignore[arg-type]
    assert m2["media"] == {**m1["media"], "uploaded": 0, "skipped_existing": 2 * n}
    for k in (
        "db_rows_items",
        "db_rows_embeddings",
        "db_rows_projections",
        "db_rows_projection_points",
    ):
        assert m2[k] == m1[k]

    spec = get_spec("siglip2-base")
    with psycopg.connect(fresh_db) as c:

        def q(sql: str, *args: object) -> list[tuple[object, ...]]:
            return c.execute(sql, args).fetchall()  # type: ignore[arg-type]

        proj = {
            k: (i, v) for i, k, v in q("SELECT id, kind, version FROM projections WHERE is_active")
        }
        assert set(proj) == {"pca", "umap2d", "kmedoids"}
        assert len({v for _, v in proj.values()}) == 1
        rows = q(
            "SELECT e.item_id, e.vec::text, i.category "
            "FROM embeddings e JOIN items i ON i.id = e.item_id "
            "WHERE e.model = %s AND e.model_version = %s AND i.is_active ORDER BY e.item_id",
            spec.hf_id,
            spec.model_version,
        )
        ids = [str(r[0]) for r in rows]

        def pts(kind: str, col: str) -> dict[str, object]:
            return {
                str(a): b
                for a, b in q(
                    f"SELECT item_id, {col} FROM projection_points WHERE projection_id = %s",
                    proj[kind][0],
                )
            }

        pca, xy, cl, med = (
            pts("pca", "coords"),
            pts("umap2d", "coords"),
            pts("kmedoids", "cluster"),
            pts("kmedoids", "is_medoid"),
        )
        cv = CatalogView.from_arrays(
            item_ids=ids,
            embeddings=np.array(
                [np.array(str(r[1]).strip("[]").split(","), dtype=np.float32) for r in rows]
            ),
            reduced=np.array([pca[i] for i in ids], dtype=np.float32),
            umap_xy=np.array([xy[i] for i in ids], dtype=np.float32),
            cluster_labels=[cl[i] for i in ids],
            medoid_indices=[k for k, i in enumerate(ids) if med[i]],
            categories=[str(r[2]) for r in rows],
            embedding_model=spec.hf_id,
            embedding_model_version=spec.model_version,
            projection_version=str(proj["pca"][1]),
        )
        assert cv.size == n
        assert cv.reduced_dim == 8
        assert len(cv.medoid_indices) == 5
        img = q("SELECT storage_key, variants, blur_data_url, width FROM item_images LIMIT 1")[0]
        assert str(img[0]).endswith("/256.webp")
        assert {v["format"] for v in img[1]} == {"avif", "webp"}  # type: ignore[attr-defined]
        assert str(img[2]).startswith("data:image/webp;base64,")
        assert store.exists(str(img[0]))
        art = q("SELECT artifact FROM projections WHERE kind = 'pca' AND is_active")[0][0]
        comps = load.decode_b64_array(art["components"])  # type: ignore[index]
        assert comps.shape == (8, 32)


def test_reload_with_smaller_catalog_deactivates(
    abo_paths: Paths, fresh_db: str, tmp_path: pathlib.Path
) -> None:
    store = LocalFSStore(tmp_path / "media")
    full = load.run(abo_paths, **_stages(abo_paths, None), database_url=fresh_db, store=store)  # type: ignore[arg-type]
    small = load.run(abo_paths, **_stages(abo_paths, 14), database_url=fresh_db, store=store)  # type: ignore[arg-type]
    assert small["db_active_items"] == small["n_items"] < full["n_items"]
    assert small["items_deactivated"] == full["n_items"] - small["n_items"]
    assert small["db_rows_projections"] == 6  # old versions kept, inactive
    with psycopg.connect(fresh_db) as c:
        active = c.execute("SELECT count(*) FROM projections WHERE is_active").fetchone()
        assert active is not None
        assert active[0] == 3
