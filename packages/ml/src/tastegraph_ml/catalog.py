"""``CatalogView``: the validated, read-only slice of the catalog that strategies operate on.

A catalog view covers exactly **one** embedding space (one ``embedding_model`` +
``embedding_model_version``). It is built once per process by the API / eval harness from the
database or from pipeline artifacts; strategies never touch the database themselves.

Invariants enforced at construction (violations raise
:class:`~tastegraph_ml.errors.CatalogValidationError`):

* ``N >= 1`` unique, non-empty string ids.
* ``embeddings``: ``(N, D)`` ``float32``, finite, every row L2-normalized
  (``| ||x|| - 1 | <= tol``).
* ``reduced``: ``(N, d)`` ``float32`` PCA coordinates, finite, ``1 <= d <= D``.
* ``umap_xy``: ``(N, 2)`` ``float32``, finite.
* ``cluster_labels``: ``(N,)`` integer, ``>= 0``.
* ``medoid_indices``: ``(M,)`` integer, unique, each in ``[0, N)``.
* ``categories``: ``N`` non-empty strings.

All arrays are copied and marked read-only, so a view can be shared safely across sessions
and threads.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tastegraph_ml.errors import CatalogValidationError, UnknownItemError

__all__ = ["DEFAULT_NORM_TOLERANCE", "CatalogView"]

DEFAULT_NORM_TOLERANCE = 1e-3
"""Maximum allowed deviation of an embedding row's L2 norm from 1 (float32 round-off headroom)."""


def _readonly(arr: NDArray[np.generic]) -> NDArray[np.generic]:
    out = np.array(arr, copy=True, order="C")
    out.setflags(write=False)
    return out


def _as_float32(name: str, value: ArrayLike, ndim: int) -> NDArray[np.float32]:
    arr = np.asarray(value)
    if arr.dtype != np.float32:
        raise CatalogValidationError(f"{name} must be float32, got {arr.dtype}")
    if arr.ndim != ndim:
        raise CatalogValidationError(f"{name} must be {ndim}-D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise CatalogValidationError(f"{name} contains non-finite values")
    return arr


def _as_int(name: str, value: ArrayLike) -> NDArray[np.int64]:
    arr = np.asarray(value)
    if arr.ndim != 1:
        raise CatalogValidationError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size and not np.issubdtype(arr.dtype, np.integer):
        raise CatalogValidationError(f"{name} must be an integer array, got {arr.dtype}")
    return arr.astype(np.int64, copy=False)


def _check_shapes(
    n: int,
    *,
    emb: NDArray[np.float32],
    red: NDArray[np.float32],
    xy: NDArray[np.float32],
    labels: NDArray[np.int64],
    medoids: NDArray[np.int64],
) -> None:
    if emb.shape[0] != n or emb.shape[1] < 1:
        raise CatalogValidationError(f"embeddings must have shape ({n}, D), got {emb.shape}")
    if red.shape[0] != n or not 1 <= red.shape[1] <= emb.shape[1]:
        raise CatalogValidationError(
            f"reduced must have shape ({n}, d) with 1 <= d <= {emb.shape[1]}, got {red.shape}"
        )
    if xy.shape != (n, 2):
        raise CatalogValidationError(f"umap_xy must have shape ({n}, 2), got {xy.shape}")
    if labels.shape != (n,):
        raise CatalogValidationError(f"cluster_labels must have shape ({n},)")
    if labels.min() < 0:
        raise CatalogValidationError("cluster_labels must be >= 0")
    if medoids.size and (medoids.min() < 0 or medoids.max() >= n):
        raise CatalogValidationError("medoid_indices out of range")
    if np.unique(medoids).size != medoids.size:
        raise CatalogValidationError("medoid_indices must be unique")


def _check_norms(emb: NDArray[np.float32], ids: tuple[str, ...], tol: float) -> None:
    norms = np.linalg.norm(emb.astype(np.float64), axis=1)
    deviation = np.abs(norms - 1.0)
    bad = int(np.argmax(deviation))
    if not float(deviation[bad]) <= tol:  # also catches NaN
        raise CatalogValidationError(
            f"embeddings must be L2-normalized: row {bad} ({ids[bad]!r}) has norm "
            f"{float(norms[bad]):.6f} (tolerance {tol})"
        )


@dataclass(frozen=True, eq=False)
class CatalogView:
    """Read-only view of the catalog in one embedding space.

    Prefer :meth:`from_arrays`, which accepts any array-like and coerces ids/categories to
    tuples. Direct construction runs the same validation.

    Args:
        item_ids: Catalog item ids, row-aligned with every array.
        embeddings: ``(N, D)`` float32 L2-normalized embeddings.
        reduced: ``(N, d)`` float32 PCA coordinates (the space model B runs in).
        umap_xy: ``(N, 2)`` float32 UMAP coordinates (for the taste map).
        cluster_labels: ``(N,)`` integer cluster id per item.
        medoid_indices: Row indices of cluster medoids (onboarding coverage set).
        categories: Normalized category per item.
        embedding_model: Embedding model name, e.g. a Hugging Face id.
        embedding_model_version: Version string stored alongside the embedding rows.
        projection_version: ``projections.version`` of the PCA / k-medoids artifacts that
            produced ``reduced``, ``cluster_labels`` and ``medoid_indices`` (part of the
            fingerprint, so a re-fitted basis never loads an old posterior).
        norm_tolerance: Allowed ``| ||x|| - 1 |`` per embedding row.
    """

    item_ids: tuple[str, ...]
    embeddings: NDArray[np.float32]
    reduced: NDArray[np.float32]
    umap_xy: NDArray[np.float32]
    cluster_labels: NDArray[np.int64]
    medoid_indices: NDArray[np.int64]
    categories: tuple[str, ...]
    embedding_model: str
    embedding_model_version: str
    projection_version: str
    norm_tolerance: float = field(default=DEFAULT_NORM_TOLERANCE)

    def __post_init__(self) -> None:
        ids, cats = self._validate_labels()
        n = len(ids)
        emb = _as_float32("embeddings", self.embeddings, 2)
        red = _as_float32("reduced", self.reduced, 2)
        xy = _as_float32("umap_xy", self.umap_xy, 2)
        labels = _as_int("cluster_labels", self.cluster_labels)
        medoids = _as_int("medoid_indices", self.medoid_indices)
        _check_shapes(n, emb=emb, red=red, xy=xy, labels=labels, medoids=medoids)
        _check_norms(emb, ids, self.norm_tolerance)

        object.__setattr__(self, "item_ids", ids)
        object.__setattr__(self, "categories", cats)
        object.__setattr__(self, "embeddings", _readonly(emb))
        object.__setattr__(self, "reduced", _readonly(red))
        object.__setattr__(self, "umap_xy", _readonly(xy))
        object.__setattr__(self, "cluster_labels", _readonly(labels))
        object.__setattr__(self, "medoid_indices", _readonly(medoids))

    def _validate_labels(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        ids = tuple(self.item_ids)
        cats = tuple(self.categories)
        n = len(ids)
        if n == 0:
            raise CatalogValidationError("catalog must contain at least one item")
        if any(not isinstance(i, str) or not i for i in ids):
            raise CatalogValidationError("item_ids must be non-empty strings")
        if len(set(ids)) != n:
            raise CatalogValidationError("item_ids must be unique")
        if len(cats) != n:
            raise CatalogValidationError(f"categories has length {len(cats)}, expected {n}")
        if any(not isinstance(c, str) or not c for c in cats):
            raise CatalogValidationError("categories must be non-empty strings")
        if not self.embedding_model or not self.embedding_model_version:
            raise CatalogValidationError("embedding_model and embedding_model_version required")
        if not isinstance(self.projection_version, str) or not self.projection_version:
            raise CatalogValidationError("projection_version must be a non-empty string")
        if not (0.0 < self.norm_tolerance < 1.0):
            raise CatalogValidationError("norm_tolerance must be in (0, 1)")
        return ids, cats

    @classmethod
    def from_arrays(
        cls,
        *,
        item_ids: Sequence[str] | NDArray[np.str_] | NDArray[np.object_],
        embeddings: ArrayLike,
        reduced: ArrayLike,
        umap_xy: ArrayLike,
        cluster_labels: ArrayLike,
        medoid_indices: ArrayLike,
        categories: Sequence[str] | NDArray[np.str_] | NDArray[np.object_],
        embedding_model: str,
        embedding_model_version: str,
        projection_version: str,
        norm_tolerance: float = DEFAULT_NORM_TOLERANCE,
    ) -> CatalogView:
        """Build a validated view from array-likes (numpy arrays, lists, DB rows).

        Float inputs must already be ``float32``; this constructor never silently casts or
        re-normalizes, because a silent fix would hide a pipeline bug.
        """
        return cls(
            item_ids=tuple(str(i) for i in item_ids),
            embeddings=np.asarray(embeddings),
            reduced=np.asarray(reduced),
            umap_xy=np.asarray(umap_xy),
            cluster_labels=np.asarray(cluster_labels),
            medoid_indices=np.asarray(medoid_indices),
            categories=tuple(str(c) for c in categories),
            embedding_model=embedding_model,
            embedding_model_version=embedding_model_version,
            projection_version=projection_version,
            norm_tolerance=norm_tolerance,
        )

    @property
    def size(self) -> int:
        """Number of items ``N``."""
        return len(self.item_ids)

    @property
    def dim(self) -> int:
        """Embedding dimension ``D``."""
        return int(self.embeddings.shape[1])

    @property
    def reduced_dim(self) -> int:
        """PCA dimension ``d``."""
        return int(self.reduced.shape[1])

    @cached_property
    def _index(self) -> dict[str, int]:
        return {item_id: i for i, item_id in enumerate(self.item_ids)}

    def __contains__(self, item_id: object) -> bool:
        """Return True if ``item_id`` is a catalog id."""
        return isinstance(item_id, str) and item_id in self._index

    def index_of(self, item_id: str) -> int:
        """Return the row index of ``item_id``.

        Raises:
            UnknownItemError: If the id is not in the catalog.
        """
        try:
            return self._index[item_id]
        except KeyError:
            raise UnknownItemError(f"unknown item id {item_id!r}") from None

    def indices_of(self, item_ids: Sequence[str]) -> NDArray[np.int64]:
        """Vectorised :meth:`index_of`; raises :class:`UnknownItemError` on the first miss."""
        return np.fromiter((self.index_of(i) for i in item_ids), dtype=np.int64)

    @cached_property
    def fingerprint(self) -> str:
        """Stable SHA-256 over ids, model name/version, ``projection_version``, array shapes and
        the PCA coordinates.

        Persisted states store this value; loading a state against a different catalog raises
        :class:`~tastegraph_ml.errors.CatalogMismatchError`. The ``reduced`` (PCA) contents are
        hashed (little-endian float32, C order; about 5 MB at 10k x 128, hashed once per view)
        because ``bayes_bt`` stores its posterior in PCA coordinates: re-fitting the PCA at the
        same dimension and embedding version must not silently load an old posterior against a
        new basis (``projection_version`` names the basis; the content hash also catches a
        re-fit that forgot to bump it). The full embeddings are not hashed: a re-embedding gets
        a new ``embedding_model_version`` instead.
        """
        h = hashlib.sha256()
        h.update(b"tastegraph-catalog-v3\x00")
        h.update(self.embedding_model.encode())
        h.update(b"\x00")
        h.update(self.embedding_model_version.encode())
        h.update(b"\x00")
        h.update(self.projection_version.encode())
        h.update(b"\x00")
        h.update(f"{self.embeddings.shape}|{self.reduced.shape}".encode())
        for item_id in self.item_ids:
            h.update(b"\x00")
            h.update(item_id.encode())
        h.update(b"\x00reduced\x00")
        h.update(np.ascontiguousarray(self.reduced, dtype="<f4").tobytes())
        return h.hexdigest()
