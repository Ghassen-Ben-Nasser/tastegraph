"""Load the in-memory :class:`~tastegraph_ml.CatalogView` per embedding space (ADR-0003).

At start-up (and, while nothing is loaded yet, at most every ``catalog_retry_s`` seconds after
that, so the API picks up a catalog seeded after it started) the API reads, for every logical
embedding space configured in ``TASTEGRAPH_EMBEDDING_SPACES``:

* the **active** projections (``projections.is_active``) of that model: ``pca`` (-> ``reduced``),
  ``umap2d`` (-> ``umap_xy``) and ``kmedoids`` (-> ``cluster_labels`` / ``medoid_indices``).
  The served embedding version is chosen by the ``is_active`` flag alone (review C7; never by
  ``created_at``): the pipeline activates a version by deactivating every other active
  projection of the same ``(model, kind)`` across model versions, so exactly one version is
  active. If the database ever holds active projections of several versions, the space is not
  loaded (``CatalogLoadError``, logged) instead of silently picking one;
* the embeddings of the same ``(model, model_version)`` joined with active items
  (-> ``embeddings``, row order = item id order);
* each item's title, category and main image (-> the ``ItemSummary`` payloads, built once).

The result is one immutable :class:`LoadedCatalog` per space, swapped in atomically. Nothing on
the request path touches the embeddings table again.

Data contract with the pipeline (documented in ``services/api/README.md``):

* ``embeddings.vec`` rows are L2-normalised float32 (``CatalogView`` rejects anything else; the
  API never re-normalises).
* ``projection_points.coords`` holds the PCA coordinates (``pca``) or the 2-D point
  (``umap2d``); ``cluster`` / ``is_medoid`` come from the ``kmedoids`` projection.
* ``CatalogView.projection_version`` is the ``projections.version`` of the active ``pca``
  projection when the ``kmedoids`` projection has the same version, else
  ``pca=<v>+kmedoids=<v>``.
* Items without an embedding or a point in an active projection are left out (logged).

The columnar ``GET /v1/catalog/map`` body (UMAP points, clusters, thumbnails) is built once per
load (:class:`MapPayload`, with its gzip form and a content ``ETag``).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import gzip
import hashlib
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from tastegraph_api.schemas import (
    CatalogMap,
    ClusterSummary,
    EmbeddingModelName,
    EmbeddingSpace,
    ItemImage,
    ItemSummary,
)
from tastegraph_ml import CatalogView, TastegraphMLError
from tastegraph_ml.labels import LabelVocabulary

__all__ = [
    "CatalogLoadError",
    "CatalogStore",
    "LoadedCatalog",
    "MapPayload",
    "build_image",
    "build_map",
    "media_url",
]

log = logging.getLogger("tastegraph.catalog")

_ACTIVE_PROJECTIONS = text(
    "SELECT id, model_version, kind, version FROM projections WHERE is_active AND model = :model "
    "ORDER BY model_version, kind"
)
_EMBEDDING_VERSIONS = text(
    "SELECT model_version, count(*) AS n FROM embeddings WHERE model = :model "
    "GROUP BY model_version ORDER BY n DESC, model_version"
)
_EMBEDDINGS = text(
    "SELECT e.item_id, e.vec::real[] AS vec, i.category FROM embeddings e "
    "JOIN items i ON i.id = e.item_id "
    "WHERE e.model = :model AND e.model_version = :mv AND i.is_active ORDER BY e.item_id"
)
_POINTS = text(
    "SELECT item_id, coords, cluster, is_medoid FROM projection_points WHERE projection_id = :pid"
)
_LABEL_VOCABULARY = text(
    "SELECT artifact->'label_vocabulary' AS vocab FROM projections WHERE id = :pid"
)
_ITEMS = text(
    "SELECT i.id, i.title, i.category, img.width, img.height, img.storage_key, img.variants, "
    "img.blur_data_url FROM items i "
    "LEFT JOIN item_images img ON img.item_id = i.id AND img.role = 'main' "
    "WHERE i.id = ANY(:ids)"
)

_VARIANT_FORMATS = ("avif", "webp", "jpeg")


class CatalogLoadError(RuntimeError):
    """The database holds no usable catalog for an embedding space."""


@dataclass(frozen=True, slots=True)
class MapPayload:
    """The serialized ``CatalogMap`` of one loaded space (built once per load)."""

    body: bytes
    gzip_body: bytes
    etag: str
    points: int


@dataclass(frozen=True, slots=True)
class LoadedCatalog:
    """One embedding space held in memory: the view plus pre-built item payloads."""

    name: EmbeddingModelName
    view: CatalogView
    summaries: Mapping[str, ItemSummary]
    umap_version: str | None = None
    map: MapPayload | None = None
    label_vocabulary: LabelVocabulary | None = None
    """Zero-shot facet-label phrases over this space's image vectors (review UX2-03; SigLIP 2
    only, shipped in its ``kmedoids`` artifact). Words only: never used to rank."""

    @property
    def model(self) -> str:
        """``embeddings.model`` (Hugging Face id)."""
        return self.view.embedding_model

    @property
    def model_version(self) -> str:
        """``embeddings.model_version``."""
        return self.view.embedding_model_version

    @property
    def space(self) -> EmbeddingSpace:
        """The API ``EmbeddingSpace`` description."""
        return EmbeddingSpace(
            name=self.name, model=self.model, model_version=self.model_version, dim=self.view.dim
        )

    def summary(self, item_id: str) -> ItemSummary:
        """The ``ItemSummary`` of a catalog item (KeyError if absent)."""
        return self.summaries[item_id]


def media_url(base: str, key: str) -> str:
    """Join the media base URL and an object key; absolute URLs are returned unchanged."""
    if key.startswith(("http://", "https://")):
        return key
    return f"{base.rstrip('/')}/{key.lstrip('/')}"


def _variant(raw: Any, base: str) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    fmt = str(raw.get("format", "")).lower().replace("jpg", "jpeg")
    key = raw.get("url") or raw.get("key") or raw.get("storage_key") or raw.get("path")
    width, height = raw.get("width"), raw.get("height")
    if fmt not in _VARIANT_FORMATS or not isinstance(key, str) or not key:
        return None
    if not isinstance(width, int) or not isinstance(height, int) or width < 1 or height < 1:
        return None
    return {"format": fmt, "width": width, "height": height, "url": media_url(base, key)}


def build_image(
    *,
    title: str,
    category: str,
    width: int | None,
    height: int | None,
    storage_key: str | None,
    variants: Any,
    blur_data_url: str | None,
    media_base_url: str,
) -> ItemImage:
    """Build the API ``ItemImage`` from an ``item_images`` row (pipeline format, ADR-0008).

    ``variants`` entries need ``format`` (avif/webp/jpeg), ``width``, ``height`` and one of
    ``url`` / ``key`` / ``storage_key`` / ``path``. The fallback ``url`` is the largest WebP or
    JPEG variant, else ``storage_key``.
    """
    parsed = [v for v in (_variant(r, media_base_url) for r in (variants or [])) if v]
    parsed.sort(key=lambda v: (v["width"], _VARIANT_FORMATS.index(v["format"])))
    fallback = [v for v in parsed if v["format"] in ("webp", "jpeg")]
    if fallback:
        best = fallback[-1]
        url, w, h = best["url"], best["width"], best["height"]
    else:
        url = media_url(media_base_url, storage_key) if storage_key else ""
        w, h = width or 1, height or 1
    alt = f"{category.replace('_', ' ').capitalize()}: {title}"
    return ItemImage.model_validate(
        {
            "url": url,
            "width": max(1, int(w)),
            "height": max(1, int(h)),
            "alt": alt,
            "blur_data_url": blur_data_url,
            "variants": parsed,
        }
    )


def _f32(rows: Sequence[Sequence[float]], what: str) -> NDArray[np.float32]:
    arr = np.asarray(rows, dtype=np.float32)
    if arr.ndim != 2:
        raise CatalogLoadError(f"{what}: ragged coordinates")
    return np.ascontiguousarray(arr)


@dataclass(frozen=True, slots=True)
class _Projection:
    id: int
    model_version: str
    kind: str
    version: str


async def _pick_version(conn: AsyncConnection, model: str) -> tuple[str, dict[str, _Projection]]:
    rows = (await conn.execute(_ACTIVE_PROJECTIONS, {"model": model})).all()
    by_version: dict[str, dict[str, _Projection]] = {}
    for r in rows:
        by_version.setdefault(r.model_version, {}).setdefault(
            r.kind, _Projection(r.id, r.model_version, r.kind, r.version)
        )
    if len(by_version) > 1:
        raise CatalogLoadError(
            f"{model}: active projections of several model versions "
            f"({', '.join(sorted(by_version))}); activate exactly one version"
        )
    if by_version:
        version = next(iter(by_version))
        return version, by_version[version]
    versions = (await conn.execute(_EMBEDDING_VERSIONS, {"model": model})).all()
    if not versions:
        raise CatalogLoadError(f"no embeddings for model {model!r}")
    return str(versions[0].model_version), {}


async def _points(conn: AsyncConnection, proj: _Projection | None) -> dict[str, Any]:
    if proj is None:
        return {}
    rows = (await conn.execute(_POINTS, {"pid": proj.id})).all()
    return {r.item_id: r for r in rows}


async def load_catalog(
    conn: AsyncConnection, name: EmbeddingModelName, model: str, media_base_url: str
) -> LoadedCatalog:
    """Load one embedding space from Postgres into a validated :class:`LoadedCatalog`.

    Raises:
        CatalogLoadError: No embeddings, missing items or arrays that fail validation.
    """
    model_version, projections = await _pick_version(conn, model)
    pca, umap, kmed = (projections.get(k) for k in ("pca", "umap2d", "kmedoids"))
    for kind, proj in (("pca", pca), ("umap2d", umap), ("kmedoids", kmed)):
        if proj is None:
            log.warning(
                "no active projection; using a fallback",
                extra={"model": model, "model_version": model_version, "kind": kind},
            )
    emb_rows = (await conn.execute(_EMBEDDINGS, {"model": model, "mv": model_version})).all()
    pca_pts, umap_pts, kmed_pts = (
        await _points(conn, pca),
        await _points(conn, umap),
        await _points(conn, kmed),
    )
    keep = [
        r
        for r in emb_rows
        if (pca is None or r.item_id in pca_pts)
        and (umap is None or r.item_id in umap_pts)
        and (kmed is None or r.item_id in kmed_pts)
    ]
    if len(keep) < len(emb_rows):
        log.warning(
            "items without a projection point were left out",
            extra={"model": model, "dropped": len(emb_rows) - len(keep)},
        )
    if not keep:
        raise CatalogLoadError(f"no usable items for {model}@{model_version}")
    ids = [r.item_id for r in keep]
    emb = _f32([r.vec for r in keep], "embeddings")
    reduced = _f32([pca_pts[i].coords for i in ids], "pca") if pca else emb
    xy = (
        _f32([umap_pts[i].coords for i in ids], "umap2d")
        if umap
        else np.zeros((len(ids), 2), dtype=np.float32)
    )
    if kmed:
        labels = np.array([kmed_pts[i].cluster or 0 for i in ids], dtype=np.int64)
        medoids = np.flatnonzero([bool(kmed_pts[i].is_medoid) for i in ids])
    else:
        labels = np.zeros(len(ids), dtype=np.int64)
        medoids = np.zeros(0, dtype=np.int64)
    if pca and kmed and pca.version == kmed.version:
        projection_version = pca.version
    else:
        projection_version = (
            f"pca={pca.version if pca else 'none'}+kmedoids={kmed.version if kmed else 'none'}"
        )
    try:
        view = CatalogView.from_arrays(
            item_ids=ids,
            embeddings=emb,
            reduced=reduced,
            umap_xy=xy,
            cluster_labels=labels,
            medoid_indices=medoids,
            categories=[r.category for r in keep],
            embedding_model=model,
            embedding_model_version=model_version,
            projection_version=projection_version,
        )
    except TastegraphMLError as exc:
        raise CatalogLoadError(f"{model}@{model_version}: {exc}") from exc
    item_rows = (await conn.execute(_ITEMS, {"ids": ids})).all()
    summaries: dict[str, ItemSummary] = {}
    missing_images = 0
    for r in item_rows:
        if r.storage_key is None:
            missing_images += 1
        summaries[r.id] = ItemSummary(
            id=r.id,
            title=r.title,
            category=r.category,
            image=build_image(
                title=r.title,
                category=r.category,
                width=r.width,
                height=r.height,
                storage_key=r.storage_key,
                variants=r.variants,
                blur_data_url=r.blur_data_url,
                media_base_url=media_base_url,
            ),
        )
    if missing_images:
        log.warning("items without a main image", extra={"model": model, "n": missing_images})
    umap_version = umap.version if umap else None
    vocabulary = await _label_vocabulary(conn, kmed, view)
    base = LoadedCatalog(name=name, view=view, summaries=summaries, umap_version=umap_version)
    return LoadedCatalog(
        name=name,
        view=view,
        summaries=summaries,
        umap_version=umap_version,
        map=build_map(base),
        label_vocabulary=vocabulary,
    )


def decode_label_vocabulary(raw: Any, view: CatalogView) -> LabelVocabulary | None:
    """Build the facet-label vocabulary from a ``label_vocabulary`` artifact (UX2-03).

    ``raw`` is ``{phrases, vectors: {dtype, shape, b64}, ...}`` as written by the pipeline
    (``tastegraph_pipeline.labels``). Returns ``None`` (logged) when it is absent, malformed or
    of another width than the space's image vectors: facets then keep category labels.
    """
    if not raw:
        return None
    try:
        phrases = [str(p) for p in raw["phrases"]]
        vec = raw["vectors"]
        if vec.get("dtype") != "<f4":
            raise ValueError(f"dtype {vec.get('dtype')!r}")
        shape = tuple(int(x) for x in vec["shape"])
        arr = np.frombuffer(base64.b64decode(vec["b64"], validate=True), dtype="<f4")
        arr = arr.reshape(shape)
        if shape[1] != view.dim:
            raise ValueError(f"{shape[1]}-d phrases for {view.dim}-d image vectors")
        return LabelVocabulary(
            phrases=tuple(phrases),
            phrase_vectors=arr,
            item_ids=tuple(view.item_ids),
            item_vectors=view.embeddings,
        )
    except (KeyError, TypeError, ValueError, binascii.Error) as exc:
        log.warning("label vocabulary ignored", extra={"error": f"{type(exc).__name__}: {exc}"})
        return None


async def _label_vocabulary(
    conn: AsyncConnection, kmed: _Projection | None, view: CatalogView
) -> LabelVocabulary | None:
    if kmed is None:
        return None
    raw = (await conn.execute(_LABEL_VOCABULARY, {"pid": kmed.id})).scalar_one_or_none()
    return decode_label_vocabulary(raw, view)


def _thumbnail(summary: ItemSummary | None) -> str:
    if summary is None:
        return ""
    image = summary.image
    for fmt in ("webp", "jpeg", "avif"):
        sized = [v for v in image.variants if v.format == fmt]
        if sized:
            return min(sized, key=lambda v: v.width).url
    return image.url


def build_map(cat: LoadedCatalog) -> MapPayload:
    """Serialize the catalog map of ``cat``: UMAP xy, clusters, categories, thumbnails.

    ``projection_version`` names the served UMAP projection (``umap2d=<v>``, or ``umap2d=none``
    when the space has no active UMAP and the points are the zero fallback) together with the
    view's PCA / k-medoids version. The ``ETag`` is a hash of the body, so it changes exactly
    when the served map does.
    """
    view = cat.view
    categories = sorted(set(view.categories))
    cat_index = {c: i for i, c in enumerate(categories)}
    labels = view.cluster_labels
    medoids = {int(labels[m]): view.item_ids[int(m)] for m in view.medoid_indices}
    clusters: list[ClusterSummary] = []
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        xy = view.umap_xy[rows].mean(axis=0)
        counts: dict[str, int] = {}
        for r in rows:
            counts[view.categories[int(r)]] = counts.get(view.categories[int(r)], 0) + 1
        top = min(counts, key=lambda c: (-counts[c], c))
        clusters.append(
            ClusterSummary(
                id=int(label),
                size=int(rows.size),
                x=round(float(xy[0]), 5),
                y=round(float(xy[1]), 5),
                medoid_item_id=medoids.get(int(label)),
                top_category=top,
            )
        )
    payload = CatalogMap(
        embedding=cat.space,
        projection_version=f"umap2d={cat.umap_version or 'none'};{view.projection_version}",
        item_ids=list(view.item_ids),
        x=[round(float(v), 5) for v in view.umap_xy[:, 0]],
        y=[round(float(v), 5) for v in view.umap_xy[:, 1]],
        cluster=[int(v) for v in labels],
        category_index=[cat_index[c] for c in view.categories],
        categories=categories,
        thumbnail_urls=[_thumbnail(cat.summaries.get(i)) for i in view.item_ids],
        clusters=clusters,
    )
    body = json.dumps(
        payload.model_dump(mode="json", exclude_none=True), separators=(",", ":")
    ).encode()
    etag = '"map-' + hashlib.sha256(body).hexdigest()[:20] + '"'
    return MapPayload(
        body=body, gzip_body=gzip.compress(body, 6, mtime=0), etag=etag, points=view.size
    )


class CatalogStore:
    """Process-wide holder of the loaded catalogs (immutable values, atomic swap)."""

    def __init__(
        self,
        spaces: Mapping[str, str],
        media_base_url: str,
        *,
        retry_s: float = 5.0,
        on_loaded: Callable[[LoadedCatalog], None] | None = None,
    ) -> None:
        self._on_loaded = on_loaded
        self._spaces = {EmbeddingModelName(k): v for k, v in spaces.items()}
        self._media_base_url = media_base_url
        self._retry_s = retry_s
        self._by_name: dict[EmbeddingModelName, LoadedCatalog] = {}
        self._last_attempt = float("-inf")
        self._lock = asyncio.Lock()
        self.last_error: str | None = None

    @property
    def loaded(self) -> bool:
        """True once at least one embedding space is in memory."""
        return bool(self._by_name)

    @property
    def names(self) -> tuple[EmbeddingModelName, ...]:
        """Logical names of the loaded spaces."""
        return tuple(self._by_name)

    async def load(self, engine: AsyncEngine) -> dict[EmbeddingModelName, LoadedCatalog]:
        """(Re)load every configured space; spaces that fail are logged and skipped."""
        loaded: dict[EmbeddingModelName, LoadedCatalog] = {}
        errors: list[str] = []
        async with engine.connect() as conn:
            for name, model in self._spaces.items():
                start = time.perf_counter()
                try:
                    cat = await load_catalog(conn, name, model, self._media_base_url)
                except CatalogLoadError as exc:
                    errors.append(str(exc))
                    continue
                loaded[name] = cat
                if self._on_loaded is not None:
                    self._on_loaded(cat)
                log.info(
                    "catalog loaded",
                    extra={
                        "embedding": name.value,
                        "model": cat.model,
                        "model_version": cat.model_version,
                        "items": cat.view.size,
                        "dim": cat.view.dim,
                        "reduced_dim": cat.view.reduced_dim,
                        "load_ms": round((time.perf_counter() - start) * 1000, 1),
                    },
                )
        self.last_error = "; ".join(errors) or None
        if loaded:
            self._by_name = loaded
        return loaded

    async def ensure_loaded(self, engine: AsyncEngine) -> bool:
        """Try to load if nothing is loaded yet (throttled); returns :attr:`loaded`."""
        if self._by_name:
            return True
        async with self._lock:
            now = time.monotonic()
            if self._by_name or now - self._last_attempt < self._retry_s:
                return bool(self._by_name)
            self._last_attempt = now
            try:
                await self.load(engine)
            except Exception as exc:  # DB down etc.: readiness reports it, liveness stays up
                self.last_error = f"{type(exc).__name__}: {exc}"
                log.warning("catalog load failed", extra={"error": self.last_error})
        return bool(self._by_name)

    @property
    def label_vocabulary(self) -> LabelVocabulary | None:
        """The facet-label vocabulary of the first loaded space that ships one (UX2-03).

        It is keyed by item id, so it names facets in every space (hybrid and DINOv2 sessions
        included): labels use the SigLIP 2 image vectors of the facet's items.
        """
        for cat in self._by_name.values():
            if cat.label_vocabulary is not None:
                return cat.label_vocabulary
        return None

    def get(self, name: EmbeddingModelName) -> LoadedCatalog | None:
        """The loaded space with this logical name."""
        return self._by_name.get(name)

    def by_version(self, model: str, model_version: str) -> LoadedCatalog | None:
        """The loaded space for a session's pinned ``(model, model_version)``."""
        for cat in self._by_name.values():
            if cat.model == model and cat.model_version == model_version:
                return cat
        return None
