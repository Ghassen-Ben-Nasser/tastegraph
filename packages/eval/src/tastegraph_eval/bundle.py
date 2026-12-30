"""The evaluation bundle: everything the harness needs about the catalog, in one directory.

Format (``FORMAT_VERSION = 2``; version 1 bundles still load, see
:data:`SUPPORTED_FORMAT_VERSIONS`; shared with the data pipeline, which either imports
:func:`write_bundle` or writes the same files)::

    data/derived/eval_bundle/<projection_version>/
        bundle.npz      ids               (N,) unicode str, catalog order (= CatalogView order)
                        emb_siglip2       (N, D1) float32, L2-normalized   (served)
                        emb_dinov2        (N, D2) float32, L2-normalized   (served)
                        emb_hybrid        (N, D3) float32, L2-normalized   (served)
                        emb_clip_heldout  (N, 512) float32, L2-normalized  (ground truth ONLY)
                        cluster           (N,) int, k-medoids cluster id
                        optional extras:  reduced_<space> (N, d) float32 PCA coordinates,
                                          medoid_indices (M,) int, umap_xy (N, 2) float32,
                                          persona_text_emb (P, 512) float32 L2-normalized:
                                          CLIP B/32 *text* embeddings of the persona prompts
                                          (G2 text-persona users; ground truth only),
                                          cluster_<space> (N,) int, medoid_indices_<space> (M,)
                                          int and umap_xy_<space> (N, 2) float32 for each served
                                          space: that space's own k-medoids clusters, medoids
                                          and map (format 2, review MLR-01). The shared
                                          ``cluster`` / ``medoid_indices`` / ``umap_xy`` are the
                                          served default space's (hybrid).
        attributes.json list aligned with ids; each entry has the keys of ATTRIBUTE_FIELDS
                        (category is a non-empty string, every other value is a string or null)
        manifest.json   {"format_version", "projection_version", "models": {space: {"name",
                        "revision"}}, "counts": {"items", ...}, "created_by", ...}; when
                        persona_text_emb is present, "personas": [{"prompt", "split"}] aligned
                        with its rows (split is "tuning" or "evaluation"; see
                        packages/eval/configs/personas.toml)

``emb_clip_heldout`` (``laion/CLIP-ViT-B-32-laion2B-s34B-b79K``) is simulation ground truth
(ADR-0007, family G2). It must never be served or loaded into the API, so
:meth:`EvalBundle.catalog_view` refuses to build a view over it.

Raw-data hygiene: arrays are loaded with ``allow_pickle=False`` and JSON with the stdlib
parser, so a bundle cannot execute code when read.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tastegraph_ml.catalog import CatalogView

__all__ = [
    "ATTRIBUTE_FIELDS",
    "BUNDLE_DIRNAME",
    "DEFAULT_REDUCED_DIM",
    "DEFAULT_ROOT",
    "FORMAT_VERSION",
    "HELDOUT_MODEL",
    "HELDOUT_SPACE",
    "SERVED_SPACES",
    "SUPPORTED_FORMAT_VERSIONS",
    "BundleError",
    "EvalBundle",
    "ItemAttributes",
    "find_bundle",
    "load_bundle",
    "mixed_hybrid",
    "mixed_hybrid_weight",
    "synthetic_bundle",
    "write_bundle",
]

FORMAT_VERSION = 2
SUPPORTED_FORMAT_VERSIONS: tuple[int, ...] = (1, 2)
"""Version 1 has no per-space geometry; :meth:`EvalBundle.catalog_view` then falls back to the
shared (hybrid) clusters, medoids and map for every space, with a :class:`UserWarning`."""
SERVED_SPACES: tuple[str, ...] = ("siglip2", "dinov2", "hybrid")
HELDOUT_SPACE = "clip_heldout"
HELDOUT_MODEL = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
ALL_SPACES: tuple[str, ...] = (*SERVED_SPACES, HELDOUT_SPACE)
ATTRIBUTE_FIELDS: tuple[str, ...] = (
    "category",
    "super_category",
    "material_bucket",
    "color",
    "style",
    "brand",
    "display_name",
)
BUNDLE_DIRNAME = "eval_bundle"
DEFAULT_ROOT = Path("data/derived") / BUNDLE_DIRNAME
DEFAULT_REDUCED_DIM = 64
_NORM_TOL = 1e-3
_PER_SPACE_PREFIXES = ("cluster_", "medoid_indices_", "umap_xy_")
_EXTRA_PREFIXES = ("reduced_", *_PER_SPACE_PREFIXES)
_EXTRA_NAMES = ("medoid_indices", "umap_xy", "persona_text_emb")


class BundleError(ValueError):
    """The bundle is missing, malformed or inconsistent."""


@dataclass(frozen=True, slots=True)
class ItemAttributes:
    """Normalized metadata of one item (ADR-0001 normalization; ``None`` = missing)."""

    category: str
    super_category: str | None = None
    material_bucket: str | None = None
    color: str | None = None
    style: str | None = None
    brand: str | None = None
    display_name: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        """Return the JSON form (every key of :data:`ATTRIBUTE_FIELDS`)."""
        return {name: getattr(self, name) for name in ATTRIBUTE_FIELDS}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ItemAttributes:
        """Parse the JSON form; unknown keys are ignored, missing optional keys are ``None``."""
        if not isinstance(data, Mapping):
            raise BundleError(f"attribute entry must be an object, got {type(data).__name__}")
        values: dict[str, str | None] = {}
        for name in ATTRIBUTE_FIELDS:
            value = data.get(name)
            if value is not None and not isinstance(value, str):
                raise BundleError(f"attribute {name!r} must be a string or null, got {value!r}")
            values[name] = value or None
        category = values.pop("category")
        if not category:
            raise BundleError("attribute 'category' must be a non-empty string")
        return cls(category=category, **values)


def _check_embedding(name: str, arr: NDArray[Any], n: int) -> NDArray[np.float32]:
    if arr.dtype != np.float32 or arr.ndim != 2 or arr.shape[0] != n or arr.shape[1] < 1:
        raise BundleError(f"{name} must be float32 of shape ({n}, D), got {arr.dtype} {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise BundleError(f"{name} contains non-finite values")
    norms = np.linalg.norm(arr.astype(np.float64), axis=1)
    if not float(np.max(np.abs(norms - 1.0))) <= _NORM_TOL:
        raise BundleError(f"{name} rows must be L2-normalized")
    out = np.ascontiguousarray(arr)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class EvalBundle:
    """In-memory evaluation bundle (validated on construction; arrays are read-only).

    Args:
        ids: Item ids in catalog order.
        embeddings: One ``(N, D)`` float32 L2-normalized array per space in
            ``SERVED_SPACES + (HELDOUT_SPACE,)``.
        cluster: ``(N,)`` integer cluster id per item.
        attributes: One :class:`ItemAttributes` per item.
        manifest: Provenance; must contain ``projection_version`` and ``models``.
        extras: Optional arrays (``reduced_<space>``, ``medoid_indices``, ``umap_xy``).
    """

    ids: tuple[str, ...]
    embeddings: Mapping[str, NDArray[np.float32]]
    cluster: NDArray[np.int64]
    attributes: tuple[ItemAttributes, ...]
    manifest: Mapping[str, Any]
    extras: Mapping[str, NDArray[Any]] = field(default_factory=dict)
    _mixed: dict[str, NDArray[np.float32]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        ids = tuple(str(i) for i in self.ids)
        n = len(ids)
        if n == 0 or len(set(ids)) != n or any(not i for i in ids):
            raise BundleError("ids must be a non-empty list of unique non-empty strings")
        missing = [s for s in ALL_SPACES if s not in self.embeddings]
        if missing:
            raise BundleError(f"missing embedding spaces: {missing}")
        emb = {
            s: _check_embedding(f"emb_{s}", np.asarray(self.embeddings[s]), n) for s in ALL_SPACES
        }
        cluster = np.asarray(self.cluster)
        if cluster.shape != (n,) or not np.issubdtype(cluster.dtype, np.integer):
            raise BundleError(f"cluster must be an integer array of shape ({n},)")
        if cluster.min() < 0:
            raise BundleError("cluster ids must be >= 0")
        cluster = cluster.astype(np.int64)
        cluster.setflags(write=False)
        attrs = tuple(self.attributes)
        if len(attrs) != n:
            raise BundleError(f"attributes has {len(attrs)} entries, expected {n}")
        manifest = dict(self.manifest)
        pv = manifest.get("projection_version")
        if not isinstance(pv, str) or not pv or "/" in pv or pv.startswith("."):
            raise BundleError("manifest.projection_version must be a plain non-empty string")
        if not isinstance(manifest.get("models"), Mapping):
            raise BundleError("manifest.models must be an object")
        extras = {k: self._check_extra(k, np.asarray(v), n) for k, v in self.extras.items()}
        personas = extras.get("persona_text_emb")
        if personas is not None and personas.shape[1] != emb[HELDOUT_SPACE].shape[1]:
            raise BundleError("persona_text_emb must have the held-out embedding dimension")
        object.__setattr__(self, "ids", ids)
        object.__setattr__(self, "embeddings", emb)
        object.__setattr__(self, "cluster", cluster)
        object.__setattr__(self, "attributes", attrs)
        object.__setattr__(self, "manifest", manifest)
        object.__setattr__(self, "extras", extras)

    @staticmethod
    def _check_extra(name: str, arr: NDArray[Any], n: int) -> NDArray[Any]:
        if name.startswith(_PER_SPACE_PREFIXES):
            return EvalBundle._check_per_space(name, arr, n)
        if name.startswith("reduced_"):
            if name.removeprefix("reduced_") not in SERVED_SPACES:
                raise BundleError(f"{name}: reduced coordinates exist only for served spaces")
            if arr.dtype != np.float32 or arr.ndim != 2 or arr.shape[0] != n:
                raise BundleError(f"{name} must be float32 of shape ({n}, d)")
        elif name == "umap_xy":
            if arr.dtype != np.float32 or arr.shape != (n, 2):
                raise BundleError(f"umap_xy must be float32 of shape ({n}, 2)")
        elif name == "persona_text_emb":
            if arr.dtype != np.float32 or arr.ndim != 2 or arr.shape[0] < 1:
                raise BundleError("persona_text_emb must be float32 of shape (P, D)")
        elif name == "medoid_indices":
            if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
                raise BundleError("medoid_indices must be a 1-D integer array")
            if arr.size and (arr.min() < 0 or arr.max() >= n):
                raise BundleError("medoid_indices out of range")
            arr = arr.astype(np.int64)
        else:
            raise BundleError(f"unknown extra array {name!r}")
        out = np.ascontiguousarray(arr)
        out.setflags(write=False)
        return out

    @staticmethod
    def _check_per_space(name: str, arr: NDArray[Any], n: int) -> NDArray[Any]:
        """``cluster_<s>`` / ``medoid_indices_<s>`` / ``umap_xy_<s>`` (review MLR-01)."""
        prefix = next(p for p in _PER_SPACE_PREFIXES if name.startswith(p))
        if name.removeprefix(prefix) not in SERVED_SPACES:
            raise BundleError(f"{name}: per-space geometry exists only for served spaces")
        if prefix == "cluster_":
            if arr.shape != (n,) or not np.issubdtype(arr.dtype, np.integer):
                raise BundleError(f"{name} must be an integer array of shape ({n},)")
            if arr.size and arr.min() < 0:
                raise BundleError(f"{name}: cluster ids must be >= 0")
            arr = arr.astype(np.int64)
        elif prefix == "umap_xy_":
            if arr.dtype != np.float32 or arr.shape != (n, 2):
                raise BundleError(f"{name} must be float32 of shape ({n}, 2)")
        else:
            if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
                raise BundleError(f"{name} must be a 1-D integer array")
            if arr.size and (arr.min() < 0 or arr.max() >= n):
                raise BundleError(f"{name} out of range")
            arr = arr.astype(np.int64)
        out = np.ascontiguousarray(arr)
        out.setflags(write=False)
        return out

    @property
    def size(self) -> int:
        """Number of items."""
        return len(self.ids)

    @property
    def projection_version(self) -> str:
        """The manifest's projection version (also the bundle's directory name)."""
        return str(self.manifest["projection_version"])

    @property
    def heldout(self) -> NDArray[np.float32]:
        """The held-out CLIP embeddings (ground truth only; never served)."""
        return self.embeddings[HELDOUT_SPACE]

    def model_info(self, space: str) -> tuple[str, str]:
        """Return ``(name, revision)`` of the model behind ``space`` (defaults if absent)."""
        info = self.manifest["models"].get(space)
        if isinstance(info, Mapping):
            return str(info.get("name") or space), str(info.get("revision") or "unknown")
        return space, "unknown"

    def space_geometry(
        self, space: str
    ) -> tuple[NDArray[np.int64], NDArray[np.int64] | None, NDArray[np.float32] | None]:
        """Return ``(cluster, medoid_indices, umap_xy)`` of ``space`` (review MLR-01).

        A format-2 bundle carries each served space's own k-medoids clusters, medoids and map
        (``cluster_<space>`` / ``medoid_indices_<space>`` / ``umap_xy_<space>``), so a space
        ablation does not run on the hybrid space's coverage geometry. When they are absent
        (a format-1 bundle) the shared arrays are returned and, if the bundle has a real
        pipeline geometry (shared ``medoid_indices``), a :class:`UserWarning` says the
        ablation is confounded. ``None`` entries mean "derive deterministically".
        """
        own = self.extras.get(f"cluster_{space}")
        if own is not None:
            return (
                own,
                self.extras.get(f"medoid_indices_{space}"),
                self.extras.get(f"umap_xy_{space}"),
            )
        shared_medoids = self.extras.get("medoid_indices")
        if shared_medoids is not None and space != self.manifest.get("cluster_space", space):
            warnings.warn(
                f"bundle {self.projection_version} has no per-space geometry for {space!r}; "
                f"using the shared {self.manifest.get('cluster_space')!r} clusters, medoids and "
                "map (format-1 bundle: space ablations are confounded, review MLR-01)",
                UserWarning,
                stacklevel=3,
            )
        return self.cluster, shared_medoids, self.extras.get("umap_xy")

    def space_embeddings(self, space: str) -> NDArray[np.float32]:
        """The embeddings of ``space``: a stored space or a re-mixed ``hybrid_w<w>``."""
        w = mixed_hybrid_weight(space)
        if w is None:
            return self.embeddings[space]
        key = f"__mixed_{w:g}"
        cached = self._mixed.get(key)
        if cached is None:
            cached = mixed_hybrid(self.embeddings["siglip2"], self.embeddings["dinov2"], w)
            cached.setflags(write=False)
            self._mixed[key] = cached
        return cached

    def catalog_view(self, space: str, *, reduced_dim: int | None = None) -> CatalogView:
        """Build the :class:`CatalogView` a strategy sees in ``space`` (a served space only).

        Uses the bundle's ``reduced_<space>`` extra and the space's own geometry
        (:meth:`space_geometry`) when present (what the API loads from the database for that
        space); otherwise derives them
        deterministically: PCA by SVD of the centred embeddings (``min(reduced_dim, D)``
        components, sign-fixed), one medoid per cluster (the member closest to its cluster
        mean), and the first two PCA coordinates as the map.

        ``reduced_dim=None`` means "as served": the bundle's ``reduced_<space>`` if present,
        else :data:`DEFAULT_REDUCED_DIM`. An explicit ``reduced_dim`` that differs from the
        stored PCA (a PCA-dimension ablation) refits the PCA and tags ``projection_version``
        with ``+pca<d>``.

        Raises:
            BundleError: ``space`` is the held-out space or unknown.
        """
        if space == HELDOUT_SPACE:
            raise BundleError("the held-out CLIP space is ground truth only and is never served")
        if mixed_hybrid_weight(space) is not None:
            return self._mixed_view(space, reduced_dim)
        if space not in SERVED_SPACES:
            raise BundleError(f"unknown space {space!r}; served spaces: {SERVED_SPACES}")
        emb = self.embeddings[space]
        reduced = self.extras.get(f"reduced_{space}")
        projection_version = self.projection_version
        if reduced is None or (reduced_dim is not None and reduced.shape[1] != reduced_dim):
            if reduced is not None:
                projection_version = f"{projection_version}+pca{reduced_dim}"
            reduced = _pca(emb, reduced_dim or DEFAULT_REDUCED_DIM)
        cluster, medoids, umap_xy = self.space_geometry(space)
        if medoids is None:
            medoids = _cluster_medoids(emb, cluster)
        if umap_xy is None:
            umap_xy = np.ascontiguousarray(_pca(emb, 2)[:, :2])
            if umap_xy.shape[1] < 2:
                umap_xy = np.zeros((self.size, 2), dtype=np.float32)
        name, revision = self.model_info(space)
        return CatalogView.from_arrays(
            item_ids=self.ids,
            embeddings=emb,
            reduced=reduced,
            umap_xy=umap_xy,
            cluster_labels=cluster,
            medoid_indices=medoids,
            categories=[a.category for a in self.attributes],
            embedding_model=name,
            embedding_model_version=revision,
            projection_version=projection_version,
        )

    def _mixed_view(self, space: str, reduced_dim: int | None) -> CatalogView:
        """A ``hybrid_w<w>`` view: re-mixed embeddings, a PCA refit at the served hybrid's
        dimension, and the served hybrid's clusters / medoids / map (coverage geometry is the
        ``w = 0.5`` one; compare ``hybrid_w<w>`` runs with a ``hybrid_w0.5`` run built the same
        way, not with the served ``hybrid`` space, whose PCA comes from the pipeline)."""
        emb = self.space_embeddings(space)
        served = self.extras.get("reduced_hybrid")
        dim = reduced_dim or (int(served.shape[1]) if served is not None else DEFAULT_REDUCED_DIM)
        cluster, medoids, umap_xy = self.space_geometry("hybrid")
        if medoids is None:
            medoids = _cluster_medoids(emb, cluster)
        if umap_xy is None:
            umap_xy = np.ascontiguousarray(_pca(emb, 2)[:, :2])
        return CatalogView.from_arrays(
            item_ids=self.ids,
            embeddings=emb,
            reduced=_pca(emb, dim),
            umap_xy=umap_xy,
            cluster_labels=cluster,
            medoid_indices=medoids,
            categories=[a.category for a in self.attributes],
            embedding_model=space,
            embedding_model_version="remix:"
            + "+".join(self.model_info(s)[1] for s in ("siglip2", "dinov2")),
            projection_version=f"{self.projection_version}+{space}+pca{dim}",
        )


def _pca(emb: NDArray[np.float32], dim: int) -> NDArray[np.float32]:
    x = emb.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    k = max(1, min(dim, x.shape[1], x.shape[0]))
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    comps = vt[:k]
    # Sign convention: the largest-magnitude loading of each component is positive.
    signs = np.sign(comps[np.arange(k), np.argmax(np.abs(comps), axis=1)])
    signs[signs == 0] = 1.0
    return np.ascontiguousarray((x @ (comps * signs[:, None]).T).astype(np.float32))


def _cluster_medoids(emb: NDArray[np.float32], cluster: NDArray[np.int64]) -> NDArray[np.int64]:
    out: list[int] = []
    for c in np.unique(cluster):
        members = np.flatnonzero(cluster == c)
        centre = emb[members].astype(np.float64).mean(axis=0)
        out.append(int(members[np.argmax(emb[members] @ centre)]))
    return np.array(sorted(out), dtype=np.int64)


# ------------------------------------------------------------------------------------- I/O


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_bundle(bundle: EvalBundle, root: Path | str = DEFAULT_ROOT) -> Path:
    """Write ``bundle`` to ``root/<projection_version>/`` (atomic per file); return the dir.

    The manifest is written last, so a directory with a ``manifest.json`` is complete.
    """
    out = Path(root) / bundle.projection_version
    out.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, NDArray[Any]] = {"ids": np.array(bundle.ids, dtype=np.str_)}
    for space in ALL_SPACES:
        arrays[f"emb_{space}"] = bundle.embeddings[space]
    arrays["cluster"] = bundle.cluster
    arrays.update(bundle.extras)
    fd, tmp = tempfile.mkstemp(dir=out, prefix=".bundle.", suffix=".npz")
    os.close(fd)
    try:
        np.savez(tmp, **arrays)  # type: ignore[arg-type]
        os.replace(tmp, out / "bundle.npz")
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    attrs = [a.to_dict() for a in bundle.attributes]
    _atomic_write_bytes(out / "attributes.json", json.dumps(attrs).encode())
    manifest = {"format_version": FORMAT_VERSION, **bundle.manifest}
    manifest.setdefault("counts", {})
    manifest["counts"] = {**manifest["counts"], "items": bundle.size}
    _atomic_write_bytes(
        out / "manifest.json", (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    )
    return out


def load_bundle(path: Path | str) -> EvalBundle:
    """Load a bundle directory (the one containing ``manifest.json``).

    Raises:
        BundleError: Missing files, an unsupported ``format_version`` or invalid contents.
    """
    d = Path(path)
    for name in ("bundle.npz", "attributes.json", "manifest.json"):
        if not (d / name).is_file():
            raise BundleError(f"{d}: missing {name}")
    manifest = json.loads((d / "manifest.json").read_text())
    if not isinstance(manifest, dict):
        raise BundleError("manifest.json must be an object")
    if manifest.get("format_version") not in SUPPORTED_FORMAT_VERSIONS:
        raise BundleError(
            f"unsupported bundle format_version {manifest.get('format_version')!r} "
            f"(supported: {SUPPORTED_FORMAT_VERSIONS})"
        )
    raw_attrs = json.loads((d / "attributes.json").read_text())
    if not isinstance(raw_attrs, list):
        raise BundleError("attributes.json must be a list")
    with np.load(d / "bundle.npz", allow_pickle=False) as npz:
        files = set(npz.files)
        for required in ("ids", "cluster", *(f"emb_{s}" for s in ALL_SPACES)):
            if required not in files:
                raise BundleError(f"bundle.npz: missing array {required!r}")
        ids = npz["ids"]
        if ids.dtype.kind != "U":
            raise BundleError("ids must be a unicode string array")
        emb = {s: npz[f"emb_{s}"] for s in ALL_SPACES}
        extras = {k: npz[k] for k in files if k in _EXTRA_NAMES or k.startswith(_EXTRA_PREFIXES)}
        cluster = npz["cluster"]
    return EvalBundle(
        ids=tuple(str(i) for i in ids.tolist()),
        embeddings=emb,
        cluster=cluster,
        attributes=tuple(ItemAttributes.from_dict(a) for a in raw_attrs),
        manifest=manifest,
        extras=extras,
    )


def find_bundle(root: Path | str = DEFAULT_ROOT, projection_version: str | None = None) -> Path:
    """Return the bundle directory for ``projection_version`` (default: newest complete one).

    Raises:
        BundleError: No complete bundle exists under ``root``.
    """
    base = Path(root)
    if projection_version is not None:
        d = base / projection_version
        if not (d / "manifest.json").is_file():
            raise BundleError(f"no bundle at {d}")
        return d
    found = sorted(
        (p for p in base.glob("*/manifest.json") if p.is_file()),
        key=lambda p: (p.stat().st_mtime, p.parent.name),
    )
    if not found:
        raise BundleError(f"no eval bundle under {base} (run the data pipeline first)")
    return found[-1].parent


# ------------------------------------------------------------------------------- synthetic

_SYN_MATERIALS = ("wood", "metal", "fabric", "leather", "glass", "plastic")
_SYN_COLORS = ("black", "white", "brown", "grey", "beige", "blue", "green")
_SYN_STYLES = ("modern", "mid-century", "rustic", "industrial", "classic")
_SYN_BRANDS = ("brand-a", "brand-b", "brand-c", "brand-d")
_SYN_CATEGORIES = ("chair", "table", "sofa", "lamp")  # = tastegraph_ml.testing.synthetic_catalog
_SYN_SUPER = {"chair": "seating", "sofa": "seating", "table": "tables", "lamp": "lighting"}


_MIXED = re.compile(r"^hybrid_w(?P<w>0(?:\.\d+)?|1(?:\.0+)?)$")


def mixed_hybrid_weight(space: str) -> float | None:
    """``w`` of a re-mixed hybrid space name ``hybrid_w<w>`` (e.g. ``hybrid_w0.25``), else None.

    Review P4-ML-04: ADR-0002 leaves the hybrid weight ``w`` to a tuning-split ablation, but the
    pipeline embeds one ``w`` (0.5). The bundle carries both parts, and the served hybrid is
    exactly ``[sqrt(w) s ; sqrt(1 - w) d]`` re-normalised at ``w = 0.5`` (checked on bundle
    ``pv2-6bf62ff330e9``: max abs difference 1.5e-8), so other weights can be rebuilt from the
    bundle without re-embedding.
    """
    m = _MIXED.match(space)
    return float(m.group("w")) if m else None


def mixed_hybrid(
    siglip: NDArray[np.floating], dino: NDArray[np.floating], w: float
) -> NDArray[np.float32]:
    """``[sqrt(w) s ; sqrt(1 - w) d]`` with unit rows (the pipeline's ``hybrid_embeddings``)."""
    if not 0.0 <= w <= 1.0:
        raise BundleError(f"hybrid weight must be in [0, 1], got {w}")
    h = np.concatenate(
        [
            np.sqrt(w) * np.asarray(siglip, np.float64),
            np.sqrt(1.0 - w) * np.asarray(dino, np.float64),
        ],
        axis=1,
    )
    return _unit(h)


def _unit(x: NDArray[np.float64]) -> NDArray[np.float32]:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def synthetic_bundle(
    n: int = 400,
    *,
    seed: int = 0,
    n_clusters: int = 8,
    latent_dim: int = 12,
    dims: Mapping[str, int] | None = None,
    noise: float = 0.35,
    missing_rate: float = 0.2,
) -> EvalBundle:
    """Build a deterministic, *structured* synthetic bundle for tests and ``eval-smoke``.

    Ids (``item-0000`` ...) and categories (``i % 4``) match
    :func:`tastegraph_ml.testing.synthetic_catalog`. Unlike that random catalog, items here
    share a latent cluster structure: every space (served and held-out) is a different random
    linear map of the same latent vectors plus independent noise, and the visual attributes
    (material / colour / style) are drawn per cluster with noise, so that attribute users,
    held-out users and in-space users are all learnable but not identical. ``missing_rate`` of
    material/colour/style values are left missing, as in ABO.
    """
    if n < n_clusters or n_clusters < 1:
        raise BundleError("need n >= n_clusters >= 1")
    rng = np.random.default_rng(seed)
    dims = dict(dims or {"siglip2": 24, "dinov2": 20, "hybrid": 32, HELDOUT_SPACE: 16})
    centres = rng.standard_normal((n_clusters, latent_dim)) * 1.6
    cluster = np.arange(n) % n_clusters
    rng.shuffle(cluster)
    latent = centres[cluster] + rng.standard_normal((n, latent_dim))
    emb: dict[str, NDArray[np.float32]] = {}
    for space in ALL_SPACES:
        proj = rng.standard_normal((latent_dim, dims[space]))
        emb[space] = _unit(latent @ proj + noise * rng.standard_normal((n, dims[space])) * 3.0)
    profile_mat = rng.integers(0, len(_SYN_MATERIALS), size=n_clusters)
    profile_col = rng.integers(0, len(_SYN_COLORS), size=n_clusters)
    profile_sty = rng.integers(0, len(_SYN_STYLES), size=n_clusters)
    attrs: list[ItemAttributes] = []
    for i in range(n):
        c = int(cluster[i])

        def pick(
            values: Sequence[str], profile: NDArray[np.int64], c: int = c, p: float = 0.75
        ) -> str | None:
            if rng.random() < missing_rate:
                return None
            idx = int(profile[c]) if rng.random() < p else int(rng.integers(0, len(values)))
            return values[idx]

        category = _SYN_CATEGORIES[i % 4]
        attrs.append(
            ItemAttributes(
                category=category,
                super_category=_SYN_SUPER[category],
                material_bucket=pick(_SYN_MATERIALS, profile_mat),
                color=pick(_SYN_COLORS, profile_col),
                style=pick(_SYN_STYLES, profile_sty, p=0.6),
                brand=_SYN_BRANDS[int(rng.integers(0, len(_SYN_BRANDS)))],
                display_name=f"Synthetic {category} {i}",
            )
        )
    # Persona "text" directions: a held-out-space direction near each latent cluster, standing
    # in for CLIP text embeddings of the persona prompts (alternating tuning / evaluation).
    heldout_c = np.stack([emb[HELDOUT_SPACE][cluster == c].mean(axis=0) for c in range(n_clusters)])
    personas = _unit(
        heldout_c.astype(np.float64)
        + 0.3 * rng.standard_normal(heldout_c.shape) / np.sqrt(heldout_c.shape[1])
    )
    persona_meta = [
        {"prompt": f"synthetic persona {c}", "split": "evaluation" if c % 2 else "tuning"}
        for c in range(n_clusters)
    ]
    manifest = {
        "format_version": FORMAT_VERSION,
        "personas": persona_meta,
        "projection_version": f"synthetic-n{n}-s{seed}",
        "models": {
            "siglip2": {"name": "synthetic/siglip2-like", "revision": "v1"},
            "dinov2": {"name": "synthetic/dinov2-like", "revision": "v1"},
            "hybrid": {"name": "synthetic/hybrid-like", "revision": "v1"},
            HELDOUT_SPACE: {"name": f"synthetic/{HELDOUT_MODEL}-like", "revision": "v1"},
        },
        "counts": {"items": n, "clusters": n_clusters},
        "created_by": f"tastegraph_eval.bundle.synthetic_bundle(n={n}, seed={seed})",
        "synthetic": True,
    }
    return EvalBundle(
        ids=tuple(f"item-{i:04d}" for i in range(n)),
        embeddings=emb,
        cluster=cluster.astype(np.int64),
        attributes=tuple(attrs),
        manifest=manifest,
        extras={"persona_text_emb": personas},
    )
