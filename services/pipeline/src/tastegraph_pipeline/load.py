"""Stage 6 — load: migrate, upload thumbnails, upsert the catalog into Postgres/pgvector.

Idempotent: every write is an upsert keyed by the natural key of the frozen schema (0001), so
re-running with the same artifacts changes nothing, and a re-run with a different catalog
deactivates items that dropped out (``items.is_active = false``; rows are never deleted because
sessions may reference them).

Projection storage convention (what the API's ``CatalogView`` loader reads; ADR-0005 table):

| ``projections.kind`` | ``params`` | ``artifact`` | ``projection_points`` |
|---|---|---|---|
| ``pca`` | ``{d, n_items, explained_variance_ratio_sum}`` | ``{mean, components, explained_variance, explained_variance_ratio}``, each ``{dtype: "<f4", shape, b64}`` | ``coords`` = PCA coordinates (d floats) |
| ``umap2d`` | umap-learn params + seed | ``{"scaling": "unit_square"}`` | ``coords`` = ``[x, y]`` in [0, 1] |
| ``kmedoids`` | ``{k, seed, metric, iterations, mean_cosine_distance, eligible_items}`` | ``{"medoid_item_ids": [...], "clusters": [cluster summary, ...]}``; SigLIP 2 only: ``"label_vocabulary"`` (facet-label phrases + text-tower vectors, :mod:`tastegraph_pipeline.labels`, UX2-03) | ``cluster`` (0..k-1), ``is_medoid`` |

All three rows share ``version`` = the ``projection_version`` and are flipped to
``is_active = true`` together. Activation deactivates every other active projection of the same
``(model, kind)`` *across model versions* (review C7), so each served model has exactly one
active version per kind and readers never need ``created_at`` to choose between versions.
:func:`activate_projection_version` re-activates an older loaded version the same way.

Only *served* spaces are written (SigLIP 2, DINOv2, hybrid). The held-out CLIP space
(``served: false``, ADR-0007) is refused: it exists only in the eval bundle.
"""  # noqa: E501

from __future__ import annotations

import base64
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import psycopg
from psycopg.types.json import Jsonb

from tastegraph_pipeline.blobstore import BlobStore
from tastegraph_pipeline.cache import StageDir, stage_dir, stage_key, write_json_atomic
from tastegraph_pipeline.config import Paths, repo_root
from tastegraph_pipeline.dedupe import load_kept, load_photo
from tastegraph_pipeline.embed import load_embeddings, load_zeroshot, served_spaces, spaces
from tastegraph_pipeline.embedders import space_info
from tastegraph_pipeline.images import CONTENT_TYPES, load_images, to_signed64
from tastegraph_pipeline.ingest import load_items
from tastegraph_pipeline.labels import LABEL_MODEL, label_artifact
from tastegraph_pipeline.labels import summary as label_summary
from tastegraph_pipeline.project import UMAP_PARAMS, load_clusters, load_projection

STAGE = "load"
CODE_VERSION = "load/v3"


class NotServedError(ValueError):
    """Raised when asked to load an eval-only embedding space (ADR-0007)."""


LICENSE = "CC BY 4.0"


def b64_array(a: np.ndarray) -> dict[str, Any]:
    arr = np.ascontiguousarray(a, dtype="<f4")
    return {
        "dtype": "<f4",
        "shape": list(arr.shape),
        "b64": base64.b64encode(arr.tobytes()).decode("ascii"),
    }


def decode_b64_array(obj: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(obj["b64"]), dtype=obj["dtype"]).reshape(obj["shape"])


def vector_literal(v: np.ndarray) -> str:
    return "[" + ",".join(repr(float(x)) for x in v) + "]"


def migrate(database_url: str) -> None:
    """``alembic upgrade head`` using the API's migration environment (schema owner)."""
    ini = repo_root() / "services" / "api" / "alembic.ini"
    # Both names: alembic/env.py prefers the migration URL, which the shell may also set.
    env = {
        **os.environ,
        "TASTEGRAPH_DATABASE_URL": database_url,
        "TASTEGRAPH_MIGRATION_DATABASE_URL": database_url,
    }
    subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, "-m", "alembic", "-c", str(ini), "upgrade", "head"],
        check=True,
        env=env,
        cwd=str(repo_root()),
    )


def upload_media(
    store: BlobStore,
    images_sd: StageDir,
    rows: list[dict[str, Any]],
    workers: int = 16,
    *,
    hires_sd: StageDir | None = None,
    hires: dict[str, dict[str, Any]] | None = None,
) -> dict[str, int]:
    jobs = [(images_sd.path / "media", v["key"]) for r in rows for v in r["variants"]]
    if hires_sd is not None and hires:
        jobs += [
            (hires_sd.path / "media", v["key"])
            for r in rows
            if r["item_id"] in hires
            for v in hires[r["item_id"]]["variants"]
        ]

    def one(job: tuple[pathlib.Path, str]) -> str:
        root, key = job
        if store.exists(key):
            return "skipped"
        data = (root / key).read_bytes()
        store.put(key, data, CONTENT_TYPES[key.rsplit(".", 1)[1]])
        return "uploaded"

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, jobs))
    return {
        "uploaded": results.count("uploaded"),
        "skipped_existing": results.count("skipped"),
        "objects": len(jobs),
    }


def item_row(
    it: dict[str, Any],
    img: dict[str, Any],
    zs: dict[str, Any],
    catalog_version: str,
    photo: dict[str, Any] | None = None,
) -> tuple[Any, ...]:
    attributes = {
        "super_category": it["super_category"],
        "subcategory": it["subcategory"],
        "item_name": it["item_name"],
        "brand_raw": it["brand_raw"],
        "color_raw": it["color_raw"],
        "material_raw": it["material_raw"],
        "style_raw": it["style_raw"],
        "domain": it["domain"],
        "has_3d": it["has_3d"],
        "has_spin": it["has_spin"],
        "image": {
            "source_width": img["source_width"],
            "source_height": img["source_height"],
            "sha256": img["sha256"],
            "bg_white_fraction": img["bg_white_fraction"],
            "bg_median_rgb": img["bg_median_rgb"],
            "bg_mean_luminance": img["bg_mean_luminance"],
            "pad_rgb": img["pad_rgb"],
            "image_id": img["image_id"],
            "source": img.get("image_source", "main"),
        },
        "p_non_product": zs.get("p_non_product"),
        # UX-09 photo tag: studio_white | studio_tinted | lifestyle (dedupe stage).
        "photo": photo or None,
        "catalog_version": catalog_version,
    }
    return (
        it["item_id"],
        it["title"],
        it["category"],
        it["product_type"],
        it["brand"],
        it["color"],
        it["material"],
        it["style"],
        Jsonb(attributes),
    )


UPSERT_ITEM = """
INSERT INTO items (id, source, title, category, product_type, brand, color, material, style,
                   attributes, license, is_active)
VALUES (%s, 'abo', %s, %s, %s, %s, %s, %s, %s, %s, 'CC BY 4.0', true)
ON CONFLICT (id) DO UPDATE SET
  title = EXCLUDED.title, category = EXCLUDED.category, product_type = EXCLUDED.product_type,
  brand = EXCLUDED.brand, color = EXCLUDED.color, material = EXCLUDED.material,
  style = EXCLUDED.style, attributes = EXCLUDED.attributes, license = EXCLUDED.license,
  is_active = true, updated_at = now()
"""

UPSERT_IMAGE = """
INSERT INTO item_images (id, item_id, role, width, height, storage_key, variants,
                         blur_data_url, phash)
VALUES (%s, %s, 'main', %s, %s, %s, %s, %s, %s)
ON CONFLICT (id) DO UPDATE SET
  item_id = EXCLUDED.item_id, role = EXCLUDED.role, width = EXCLUDED.width,
  height = EXCLUDED.height, storage_key = EXCLUDED.storage_key, variants = EXCLUDED.variants,
  blur_data_url = EXCLUDED.blur_data_url, phash = EXCLUDED.phash
"""

UPSERT_EMBEDDING = """
INSERT INTO embeddings (item_id, model, model_version, dim, vec)
VALUES (%s, %s, %s, %s, %s::vector)
ON CONFLICT (item_id, model, model_version) DO UPDATE SET dim = EXCLUDED.dim, vec = EXCLUDED.vec
"""

UPSERT_PROJECTION = """
INSERT INTO projections (model, model_version, kind, version, params, artifact, n_items, is_active)
VALUES (%s, %s, %s, %s, %s, %s, %s, false)
ON CONFLICT (model, model_version, kind, version) DO UPDATE SET
  params = EXCLUDED.params, artifact = EXCLUDED.artifact, n_items = EXCLUDED.n_items
RETURNING id
"""


def _write_projection(
    cur: psycopg.Cursor[Any],
    *,
    model: str,
    model_version: str,
    kind: str,
    version: str,
    params: dict[str, Any],
    artifact: dict[str, Any] | None,
    points: list[tuple[str, list[float] | None, int | None, bool]],
) -> int:
    cur.execute(
        UPSERT_PROJECTION,
        (
            model,
            model_version,
            kind,
            version,
            Jsonb(params),
            Jsonb(artifact) if artifact else None,
            len(points),
        ),
    )
    row = cur.fetchone()
    if row is None:
        raise RuntimeError("projection upsert returned no id")
    pid = int(row[0])
    cur.execute("DELETE FROM projection_points WHERE projection_id = %s", (pid,))
    cur.executemany(
        "INSERT INTO projection_points (projection_id, item_id, coords, cluster, is_medoid) "
        "VALUES (%s, %s, %s, %s, %s)",
        [(pid, i, c, cl, m) for i, c, cl, m in points],
    )
    _activate(cur, pid)
    return pid


def _activate(cur: psycopg.Cursor[Any], pid: int) -> None:
    """Make projection ``pid`` the only active one of its ``(model, kind)`` across every model
    version (C7): the API then never has to order versions by ``created_at``."""
    cur.execute(
        "UPDATE projections p SET is_active = false FROM projections t "
        "WHERE t.id = %s AND p.model = t.model AND p.kind = t.kind AND p.id <> t.id "
        "AND p.is_active",
        (pid,),
    )
    cur.execute("UPDATE projections SET is_active = true WHERE id = %s", (pid,))


def activate_projection_version(database_url: str, version: str) -> dict[str, Any]:
    """Re-activate an already loaded ``projection_version`` (all its models and kinds).

    Used to roll back to an older catalog build without re-running the pipeline. Returns the
    activated ``(model, model_version, kind)`` rows; raises ``LookupError`` if none exist.
    """
    with psycopg.connect(database_url) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT id, model, model_version, kind FROM projections WHERE version = %s "
            "ORDER BY model, kind",
            (version,),
        )
        rows = cur.fetchall()
        if not rows:
            raise LookupError(f"no projections with version {version!r}")
        for pid, *_ in rows:
            _activate(cur, int(pid))
        conn.commit()
    return {
        "projection_version": version,
        "activated": [{"model": m, "model_version": mv, "kind": k} for _, m, mv, k in rows],
    }


def _upsert_items(
    cur: psycopg.Cursor[Any],
    kept: list[str],
    *,
    items: dict[str, dict[str, Any]],
    imgs: dict[str, dict[str, Any]],
    zs: dict[str, dict[str, Any]],
    pv: str,
    photo: dict[str, dict[str, Any]] | None = None,
    hires: dict[str, dict[str, Any]] | None = None,
) -> int:
    """Upsert items + main images; deactivate dropped items. Returns the deactivated count."""
    ph = photo or {}
    cur.executemany(
        UPSERT_ITEM,
        [item_row(items[i], imgs[i], zs.get(i, {}), pv, ph.get(i)) for i in kept],
    )
    cur.execute(
        "UPDATE items SET is_active = false, updated_at = now() "
        "WHERE source = 'abo' AND is_active AND NOT (id = ANY(%s))",
        (kept,),
    )
    deactivated = cur.rowcount
    image_ids = [imgs[i]["image_id"] for i in kept]
    cur.execute(
        "DELETE FROM item_images WHERE item_id = ANY(%s) AND role = 'main' AND NOT (id = ANY(%s))",
        (kept, image_ids),
    )
    rows = []
    for i in kept:
        r = imgs[i]
        variants = [
            {k: v[k] for k in ("format", "width", "height", "key", "bytes")} for v in r["variants"]
        ]
        # storage_key stays the 256 px WebP from the small set (the fallback, ADR-0008).
        webp = next(v for v in variants if v["format"] == "webp")
        if hires and i in hires:
            variants += [
                {k: v[k] for k in ("format", "width", "height", "key", "bytes")}
                for v in hires[i]["variants"]
            ]
        rows.append(
            (
                r["image_id"],
                i,
                webp["width"],
                webp["height"],
                webp["key"],
                Jsonb(variants),
                r["blur_data_url"],
                to_signed64(int(r["phash"])),
            )
        )
    cur.executemany(UPSERT_IMAGE, rows)
    return deactivated


def check_served(embed_sd: StageDir, model_name: str) -> None:
    """Refuse eval-only spaces (the held-out CLIP model, ADR-0007) before any DB write."""
    info = {s["name"]: s for s in spaces(embed_sd)}
    if model_name not in info:
        raise KeyError(f"{model_name!r} is not in embed stage {embed_sd.key[:16]}")
    if not info[model_name].get("served", True):
        raise NotServedError(f"{model_name!r} is eval-only (served: false) and is never loaded")


def _write_model(
    cur: psycopg.Cursor[Any],
    model_name: str,
    kept: list[str],
    embed_sd: StageDir,
    project_sd: StageDir,
    *,
    label_vocabulary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Embeddings + the three projections of one served embedding space.

    ``label_vocabulary`` (SigLIP 2 only) is stored in the ``kmedoids`` artifact (UX2-03).
    """
    check_served(embed_sd, model_name)
    hf_id, model_version, _ = space_info(model_name)
    proj_manifest = project_sd.manifest()
    pv = proj_manifest["projection_version"]
    seed = proj_manifest["params"]["seed"]
    ids, vecs = load_embeddings(embed_sd, model_name)
    pos = {x: n for n, x in enumerate(ids)}
    dim = int(vecs.shape[1])
    if label_vocabulary and int(label_vocabulary["vectors"]["shape"][1]) != dim:
        raise ValueError(
            f"label vocabulary is {label_vocabulary['vectors']['shape'][1]}-d, "
            f"{model_name} image vectors are {dim}-d"
        )
    cur.executemany(
        UPSERT_EMBEDDING,
        [(i, hf_id, model_version, dim, vector_literal(vecs[pos[i]])) for i in kept],
    )
    proj = load_projection(project_sd, model_name)
    pids = [str(x) for x in proj["item_ids"]]
    if pids != kept:
        raise AssertionError("projection item order does not match the dedupe output")
    pmeta = next(x for x in proj_manifest["models"] if x["model"] == model_name)
    common = {"model": hf_id, "model_version": model_version, "version": pv}
    coords = proj["pca_coords"]
    _write_projection(
        cur,
        **common,
        kind="pca",
        params={
            "d": int(coords.shape[1]),
            "n_items": len(pids),
            "explained_variance_ratio_sum": pmeta["pca_explained_variance_ratio_sum"],
        },
        artifact={
            name: b64_array(proj[f"pca_{name}"])
            for name in ("mean", "components", "explained_variance", "explained_variance_ratio")
        },
        points=[(i, [float(x) for x in coords[n]], None, False) for n, i in enumerate(pids)],
    )
    xy = proj["umap_xy"]
    _write_projection(
        cur,
        **common,
        kind="umap2d",
        params={**UMAP_PARAMS, "seed": seed, "n_components": 2},
        artifact={"scaling": "unit_square"},
        points=[(i, [float(xy[n, 0]), float(xy[n, 1])], None, False) for n, i in enumerate(pids)],
    )
    labels = proj["cluster_labels"]
    medoids = {int(x) for x in proj["medoid_indices"]}
    _write_projection(
        cur,
        **common,
        kind="kmedoids",
        params={
            "k": pmeta["kmedoids_k"],
            "seed": seed,
            "metric": "cosine",
            "iterations": pmeta["kmedoids_iterations"],
            "mean_cosine_distance": pmeta["kmedoids_mean_cosine_distance"],
            "eligible_items": pmeta.get("kmedoids_eligible_items"),
        },
        artifact={
            "medoid_item_ids": [pids[k] for k in sorted(medoids)],
            "clusters": load_clusters(project_sd, model_name),
            **({"label_vocabulary": label_vocabulary} if label_vocabulary else {}),
        },
        points=[(i, None, int(labels[n]), n in medoids) for n, i in enumerate(pids)],
    )
    return {"name": model_name, "model": hf_id, "model_version": model_version, "dim": dim}


def _table_counts(cur: psycopg.Cursor[Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for table in ("items", "item_images", "embeddings", "projections", "projection_points"):
        cur.execute(f"SELECT count(*) FROM {table}")  # noqa: S608 - fixed table names
        row = cur.fetchone()
        out[f"db_rows_{table}"] = int(row[0]) if row else 0
    cur.execute("SELECT count(*) FROM items WHERE is_active")
    row = cur.fetchone()
    out["db_active_items"] = int(row[0]) if row else 0
    return out


def run(
    paths: Paths,
    *,
    ingest_sd: StageDir,
    images_sd: StageDir,
    embed_sd: StageDir,
    dedupe_sd: StageDir,
    project_sd: StageDir,
    database_url: str,
    store: BlobStore,
    run_migrations: bool = True,
    hires_sd: StageDir | None = None,
    labels_sd: StageDir | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if run_migrations:
        migrate(database_url)
    t_mig = time.perf_counter() - t0
    kept = load_kept(dedupe_sd)
    kept_set = set(kept)
    items = {r["item_id"]: r for r in load_items(ingest_sd) if r["item_id"] in kept_set}
    imgs = {r["item_id"]: r for r in load_images(images_sd) if r["item_id"] in kept_set}
    pv = project_sd.manifest()["projection_version"]
    photo = load_photo(dedupe_sd)
    hires = _load_hires(hires_sd, kept_set)
    served = served_spaces(embed_sd)
    for name in served:
        check_served(embed_sd, name)

    t1 = time.perf_counter()
    media = upload_media(store, images_sd, [imgs[i] for i in kept], hires_sd=hires_sd, hires=hires)
    t_media = time.perf_counter() - t1

    t2 = time.perf_counter()
    hnsw: list[str] = []
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            deactivated = _upsert_items(
                cur,
                kept,
                items=items,
                imgs=imgs,
                zs=load_zeroshot(embed_sd),
                pv=pv,
                photo=photo,
                hires=hires,
            )
            vocab = label_artifact(labels_sd) if labels_sd is not None else None
            models_out = [
                _write_model(
                    cur,
                    m,
                    kept,
                    embed_sd,
                    project_sd,
                    label_vocabulary=vocab if m == LABEL_MODEL else None,
                )
                for m in served
            ]
        conn.commit()
        with conn.cursor() as cur:
            for m in models_out:
                cur.execute(
                    "SELECT tastegraph_ensure_embedding_hnsw(%s, %s, %s)",
                    (m["model"], m["model_version"], m["dim"]),
                )
                row = cur.fetchone()
                hnsw.append(str(row[0]) if row else "")
            conn.commit()
            counts = _table_counts(cur)
    t_db = time.perf_counter() - t2
    manifest = {
        "stage": STAGE,
        "code_version": CODE_VERSION,
        "projection_version": pv,
        "n_items": len(kept),
        "models": models_out,
        "hnsw_indexes": hnsw,
        "media": {
            **media,
            "backend": type(store).__name__,
            "example_url": store.public_url(imgs[kept[0]]["variants"][0]["key"]),
        },
        "items_with_hires_variants": len(hires),
        "label_vocabulary": label_summary(labels_sd)
        if labels_sd is not None and LABEL_MODEL in served
        else None,
        "items_deactivated": deactivated,
        **counts,
        "seconds": {"migrate": round(t_mig, 2), "media": round(t_media, 2), "db": round(t_db, 2)},
    }
    key = stage_key(STAGE, CODE_VERSION, {}, {"project": project_sd.key, "dedupe": dedupe_sd.key})
    sd = stage_dir(paths.derived_dir, STAGE, key)
    sd.path.mkdir(parents=True, exist_ok=True)
    write_json_atomic(sd.path / "last_run.json", {**manifest, "database": _redact(database_url)})
    return manifest


def _load_hires(hires_sd: StageDir | None, kept: set[str]) -> dict[str, dict[str, Any]]:
    if hires_sd is None:
        return {}
    from tastegraph_pipeline.hires import load_hires

    return {r["item_id"]: r for r in load_hires(hires_sd) if r["item_id"] in kept}


def _redact(url: str) -> str:
    if "@" in url and "://" in url:
        scheme, rest = url.split("://", 1)
        creds, host = rest.rsplit("@", 1)
        user = creds.split(":", 1)[0]
        return f"{scheme}://{user}:***@{host}"
    return url
