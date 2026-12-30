"""Stage 7 — eval bundle: the catalog in the format of :mod:`tastegraph_eval.bundle` (shared
contract with the eval harness; written with its :func:`~tastegraph_eval.bundle.write_bundle`).

``data/derived/eval_bundle/<projection_version>/`` holds ``bundle.npz`` (``ids`` in catalog
order = item id ascending = the API's ``CatalogView`` order; ``emb_siglip2``, ``emb_dinov2``,
``emb_hybrid``, ``emb_clip_heldout``; ``cluster`` = the served space's k-medoids labels; extras
``reduced_<space>``, ``medoid_indices`` and ``umap_xy`` of the served default space and, when
``packages/eval/configs/personas.toml`` exists, ``persona_text_emb``: CLIP B/32 *text*
embeddings of the persona prompts, in ``load_personas()`` order, with ``manifest["personas"]``),
``attributes.json`` and ``manifest.json``.

Per-space geometry (review MLR-01): ``cluster_<space>``, ``medoid_indices_<space>`` and
``umap_xy_<space>`` for every served space (``siglip2``, ``dinov2``, ``hybrid``), each from that
space's own k-medoids / UMAP in the project stage, so a space ablation no longer runs DINOv2 or
SigLIP 2 posteriors on top of hybrid-space coverage. The shared ``cluster`` / ``medoid_indices``
/ ``umap_xy`` stay (= the hybrid ones, for format-v1 readers); ``manifest["per_space_arrays"]``
lists the spaces that have their own arrays. If the installed ``tastegraph_eval.bundle`` does
not validate these extras yet, they are added to ``bundle.npz`` after :func:`write_bundle`
(its loader ignores unknown arrays, so older readers keep working).

``emb_clip_heldout`` is simulation ground truth only (ADR-0007): it is computed by the embed
stage with ``served: false`` and never reaches the database or the API.
"""

from __future__ import annotations

import json
import os
import pathlib
import shlex
import sys
from typing import Any

import numpy as np

from tastegraph_pipeline.cache import StageDir, code_digest, file_fingerprint, stage_key
from tastegraph_pipeline.config import Paths, repo_root
from tastegraph_pipeline.dedupe import load_kept, load_photo
from tastegraph_pipeline.embed import load_embeddings, spaces
from tastegraph_pipeline.embedders import HYBRID, SERVED_DEFAULT, Embedder, get_spec
from tastegraph_pipeline.ingest import load_items
from tastegraph_pipeline.project import load_projection

STAGE = "eval_bundle"
CODE_VERSION = "eval_bundle/v2+" + code_digest(sys.modules[__name__])

#: bundle space name -> pipeline space name
SPACE_MAP = {
    "siglip2": "siglip2-base",
    "dinov2": "dinov2-base",
    "hybrid": HYBRID.name,
    "clip_heldout": "clip-heldout",
}
HELDOUT = "clip-heldout"
PER_SPACE_PREFIXES = ("cluster_", "medoid_indices_", "umap_xy_")
"""Per-space array name prefixes (``<prefix><bundle space>``, review MLR-01)."""


def per_space_arrays(proj: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """``cluster_<b>``, ``medoid_indices_<b>`` and ``umap_xy_<b>`` of every projected space."""
    out: dict[str, np.ndarray] = {}
    for b, pr in proj.items():
        out[f"cluster_{b}"] = np.ascontiguousarray(pr["cluster_labels"], dtype=np.int64)
        out[f"medoid_indices_{b}"] = np.ascontiguousarray(pr["medoid_indices"], dtype=np.int64)
        out[f"umap_xy_{b}"] = np.ascontiguousarray(pr["umap_xy"], dtype=np.float32)
    return out


def _npz_has(path: pathlib.Path, names: list[str]) -> bool:
    try:
        with np.load(path, allow_pickle=False) as z:
            return set(names) <= set(z.files)
    except (OSError, ValueError):
        return False


def add_arrays_to_npz(path: pathlib.Path, arrays: dict[str, np.ndarray]) -> None:
    """Rewrite ``path`` atomically with ``arrays`` added (existing names are kept as they are)."""
    with np.load(path, allow_pickle=False) as z:
        merged = {k: z[k] for k in z.files}
    for k, v in arrays.items():
        merged.setdefault(k, v)
    tmp = path.with_name(f".{path.name}.add.npz")
    try:
        np.savez(tmp, **merged)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def personas_path() -> pathlib.Path:
    from tastegraph_eval.personas import DEFAULT_PERSONAS_PATH

    return pathlib.Path(DEFAULT_PERSONAS_PATH)


def read_personas(path: pathlib.Path) -> list[dict[str, str]]:
    """The eval harness's persona prompt bank (``tastegraph_eval.personas.load_personas``,
    tuning first, order kept); empty if the file does not exist."""
    if not path.is_file():
        return []
    from tastegraph_eval.personas import load_personas

    return load_personas(path)


def attributes_of(item: dict[str, Any]) -> dict[str, str | None]:
    return {
        "category": item["category"],
        "super_category": item.get("super_category"),
        "material_bucket": item.get("material"),
        "color": item.get("color"),
        "style": item.get("style"),
        "brand": item.get("brand"),
        "display_name": item.get("title"),
    }


def bundle_root(paths: Paths) -> pathlib.Path:
    return paths.derived_dir / "eval_bundle"


def run(
    paths: Paths,
    *,
    ingest_sd: StageDir,
    embed_sd: StageDir,
    dedupe_sd: StageDir,
    project_sd: StageDir,
    force: bool = False,
    device: str | None = None,
) -> pathlib.Path:
    """Write (or reuse) the bundle for ``project_sd``'s projection version; returns its dir."""
    from tastegraph_eval.bundle import ItemAttributes

    space_meta = {s["name"]: s for s in spaces(embed_sd)}
    missing = [p for p in SPACE_MAP.values() if p not in space_meta]
    if missing:
        raise RuntimeError(f"embed stage {embed_sd.key[:16]} lacks spaces {missing}")
    pfile = personas_path()
    personas = read_personas(pfile)
    pv = str(project_sd.manifest()["projection_version"])
    inputs = {
        "ingest": ingest_sd.key,
        "embed": embed_sd.key,
        "dedupe": dedupe_sd.key,
        "project": project_sd.key,
        "personas": file_fingerprint(pfile) if pfile.is_file() else "none",
    }
    key = stage_key(STAGE, CODE_VERSION, {"served_default": SERVED_DEFAULT}, inputs)
    out = bundle_root(paths) / pv
    mpath = out / "manifest.json"
    if mpath.is_file() and not force:
        try:
            same = json.loads(mpath.read_text(encoding="utf-8")).get("bundle_key") == key
        except json.JSONDecodeError:
            same = False
        want = [f"{p}{b}" for b in SPACE_MAP if SPACE_MAP[b] != HELDOUT for p in PER_SPACE_PREFIXES]
        if same and _npz_has(out / "bundle.npz", want):
            return out

    kept = load_kept(dedupe_sd)
    kept_set = set(kept)
    items = {r["item_id"]: r for r in load_items(ingest_sd) if r["item_id"] in kept_set}
    emb: dict[str, np.ndarray] = {}
    for bname, pname in SPACE_MAP.items():
        ids, vecs = load_embeddings(embed_sd, pname)
        pos = {x: n for n, x in enumerate(ids)}
        emb[bname] = np.ascontiguousarray(vecs[[pos[i] for i in kept]], dtype=np.float32)
    proj = {b: load_projection(project_sd, p) for b, p in SPACE_MAP.items() if p != HELDOUT}
    for b, pr in proj.items():
        if [str(x) for x in pr["item_ids"]] != kept:
            raise AssertionError(f"projection order of {b} does not match the dedupe output")
    default = next(b for b, p in SPACE_MAP.items() if p == SERVED_DEFAULT)
    extras: dict[str, np.ndarray] = {
        f"reduced_{b}": np.ascontiguousarray(pr["pca_coords"], dtype=np.float32)
        for b, pr in proj.items()
    }
    extras["medoid_indices"] = proj[default]["medoid_indices"].astype(np.int64)
    extras["umap_xy"] = np.ascontiguousarray(proj[default]["umap_xy"], dtype=np.float32)
    persona_meta: list[dict[str, str]] = []
    if personas:
        clip = Embedder.load(get_spec(HELDOUT), device)
        extras["persona_text_emb"] = clip.embed_texts([p["prompt"] for p in personas])
        persona_meta = personas
        del clip
    attrs = [attributes_of(items[i]) for i in kept]
    photo = load_photo(dedupe_sd)
    models = {
        b: {
            "name": space_meta[p]["hf_id"],
            "revision": space_meta[p].get("revision") or space_meta[p]["model_version"],
            "model_version": space_meta[p]["model_version"],
            "dim": int(space_meta[p]["dim"]),
            "served": bool(space_meta[p].get("served", True)),
        }
        for b, p in SPACE_MAP.items()
    }
    models["hybrid"]["w"] = HYBRID.w
    models["hybrid"]["parts"] = list(HYBRID.parts)
    n_clusters = len(np.unique(proj[default]["cluster_labels"]))
    per_space = per_space_arrays(proj)
    manifest: dict[str, Any] = {
        "projection_version": pv,
        "models": models,
        "served_default": default,
        "cluster_space": default,
        "per_space_arrays": sorted(proj),
        "per_space_clusters": {
            b: len(np.unique(pr["cluster_labels"])) for b, pr in sorted(proj.items())
        },
        "counts": {
            "items": len(kept),
            "clusters": n_clusters,
            "personas": len(persona_meta),
            "attribute_coverage": {
                k: round(sum(1 for a in attrs if a[k]) / max(len(attrs), 1), 4)
                for k in ("material_bucket", "color", "style", "brand")
            },
            "photo_kind": {
                k: sum(1 for i in kept if photo.get(i, {}).get("photo_kind") == k)
                for k in ("studio_white", "studio_tinted", "lifestyle")
            },
        },
        "order": "item_id ascending (= the API CatalogView order: ORDER BY item_id)",
        "created_by": "uv run tastegraph-pipeline " + shlex.join(sys.argv[1:])
        if sys.argv and sys.argv[0].endswith("tastegraph-pipeline")
        else "tastegraph_pipeline.bundle.run",
        "stages": {k: v for k, v in inputs.items() if k != "personas"},
        "personas_file": str(pfile.relative_to(repo_root())) if persona_meta else None,
        "bundle_key": key,
    }
    if persona_meta:
        manifest["personas"] = persona_meta
    return write_with_per_space(
        {
            "ids": tuple(kept),
            "embeddings": emb,
            "cluster": proj[default]["cluster_labels"].astype(np.int64),
            "attributes": tuple(ItemAttributes.from_dict(a) for a in attrs),
            "manifest": manifest,
        },
        extras,
        per_space,
        bundle_root(paths),
    )


def write_with_per_space(
    fields: dict[str, Any],
    extras: dict[str, np.ndarray],
    per_space: dict[str, np.ndarray],
    root: pathlib.Path,
) -> pathlib.Path:
    """Write the bundle with its per-space arrays: as validated ``EvalBundle`` extras when the
    installed eval package knows them, else added to ``bundle.npz`` after ``write_bundle``."""
    from tastegraph_eval.bundle import BundleError, EvalBundle, write_bundle

    try:
        bundle = EvalBundle(**fields, extras={**extras, **per_space})
        late: dict[str, np.ndarray] = {}
    except BundleError as exc:
        if "unknown extra" not in str(exc):
            raise
        bundle = EvalBundle(**fields, extras=extras)
        late = per_space
    out_dir = write_bundle(bundle, root)
    if late:
        add_arrays_to_npz(out_dir / "bundle.npz", late)
    return out_dir
