"""Opt-in stage — originals: fetch the ABO original-resolution images of the *kept* catalog and
encode 512 / 1024 px AVIF + WebP variants from them (ADR-0008 option (b), recommendation GO).

The 256 px variants from ``abo-images-small`` stay the fallback (``item_images.storage_key``),
so ``make seed`` works without this step. ``tastegraph-pipeline seed`` runs it in ``auto`` mode
by default (review UX2-06): variants from originals already on disk are always built; new
originals are fetched only for the whole catalog (``--limit 0``), when the bucket answers and
the disk guard below passes; any failure falls back to the 256 px images. ``--originals``
forces the fetch (errors are fatal), ``--no-originals`` skips the step.

1. **Selection:** the kept item ids from the dedupe stage -> the image id each one serves
   (the studio alternate chosen by the images stage, else ``main_image_id``).
2. **Plan + disk guard:** ``scripts/originals/fetch_selected.py --dry-run --source objects``
   (run with ``python -I``: it parses untrusted downloaded metadata) sizes every original.
   The step proceeds only if ``free - to_download - variant_estimate >= MIN_FREE_AFTER``
   (5 GiB); otherwise it stops and reports (``status: skipped_disk_guard``) and the seed
   continues with the small images.
3. **Fetch:** the same script without ``--dry-run`` (resumable; skips files already present).
4. **Variants** (:func:`run`): per original, decode with the same guards as the images stage,
   pad to a square (white, or the median border colour), resize to ``min(w, side)`` for
   ``w in HIRES_WIDTHS`` (never upscaled) and encode AVIF and WebP. Keys are content-addressed
   on the *original's* bytes: ``img/{sha256(original)[:16]}/{w}.{fmt}``.

Output (``<derived>/hires/<key>/``): ``hires.jsonl`` (item id, original sha, variants with
bytes, encode ms), ``media/img/...`` and ``manifest.json``.
"""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

from PIL import Image

from tastegraph_pipeline import images as _images
from tastegraph_pipeline.cache import StageDir, code_digest, stage_dir, stage_key
from tastegraph_pipeline.config import Paths, repo_root
from tastegraph_pipeline.dedupe import load_kept, load_photo
from tastegraph_pipeline.images import (
    AVIF_QUALITY,
    WEBP_QUALITY,
    WHITE_BG_FRACTION,
    ImageRejectedError,
    border_stats,
    decode,
    encode,
    pad_square,
    thumb_key,
)
from tastegraph_pipeline.ingest import load_items

STAGE = "hires"
CODE_VERSION_BASE = "hires/v1"
CODE_VERSION = CODE_VERSION_BASE + "+" + code_digest(sys.modules[__name__], _images)

HIRES_WIDTHS = (512, 1024)
FORMATS = ("avif", "webp")
MIN_FREE_AFTER = 5 * 1024**3
"""Free bytes that must remain on the data volume after the download and the variants."""
VARIANT_BYTES_PER_ORIGINAL_BYTE = 0.4
"""Disk-guard estimate of variant bytes per original byte, before the variants exist. Measured
afterwards and recorded in the stage manifest (``variant_bytes_ratio``): 0.3301 on the whole
catalog (750,422,915 variant bytes for 2,273,558,540 original bytes), so 0.4 keeps headroom."""
PATH_RE = re.compile(r"^[0-9a-f]{2}/[0-9a-f]+\.(jpg|png)$")


def originals_dir(paths: Paths) -> pathlib.Path:
    return paths.abo_dir.parent / "abo_originals"


def fetch_script() -> pathlib.Path:
    return repo_root() / "scripts" / "originals" / "fetch_selected.py"


def served_images(ingest_sd: StageDir, dedupe_sd: StageDir) -> dict[str, str]:
    """Kept item id -> the image id the catalog serves: the studio alternate the images stage
    chose (recorded in the dedupe ``photo.json``), else the ABO ``main_image_id``."""
    kept = set(load_kept(dedupe_sd))
    photo = load_photo(dedupe_sd)
    return {
        r["item_id"]: str(photo.get(r["item_id"], {}).get("image_id") or r["main_image_id"])
        for r in load_items(ingest_sd)
        if r["item_id"] in kept
    }


def write_selection(paths: Paths, ingest_sd: StageDir, dedupe_sd: StageDir) -> pathlib.Path:
    """The served image id per kept item, one per line (``fetch_selected.py --items``)."""
    ids = sorted(served_images(ingest_sd, dedupe_sd).values())
    out = paths.derived_dir / "originals" / f"selection_{dedupe_sd.key[:16]}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(ids) + "\n", encoding="utf-8")
    return out


def _fetch(selection: pathlib.Path, out_dir: pathlib.Path, *extra: str) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-I",
        str(fetch_script()),
        "--items",
        str(selection),
        "--images-csv",
        str(out_dir / "metadata" / "images.csv.gz"),
        "--out-dir",
        str(out_dir),
        "--source",
        "objects",
        "--workers",
        "16",
        *extra,
    ]
    res = subprocess.run(  # noqa: S603 - fixed argv, no shell
        cmd, check=False, capture_output=True, text=True, cwd=str(repo_root())
    )
    if res.returncode not in (0, 3):
        raise RuntimeError(f"fetch_selected failed ({res.returncode}): {res.stderr[-2000:]}")
    report: dict[str, Any] = json.loads(res.stdout)
    return report


@dataclass(frozen=True)
class DiskDecision:
    proceed: bool
    free_bytes: int
    to_download_bytes: int
    variant_estimate_bytes: int
    free_after_bytes: int
    min_free_after_bytes: int


def disk_guard(
    free_bytes: int,
    to_download_bytes: int,
    planned_bytes: int,
    min_free_after: int = MIN_FREE_AFTER,
) -> DiskDecision:
    """Proceed only if the volume keeps ``min_free_after`` bytes after download + variants."""
    variants = int(planned_bytes * VARIANT_BYTES_PER_ORIGINAL_BYTE)
    after = free_bytes - to_download_bytes - variants
    return DiskDecision(
        proceed=after >= min_free_after,
        free_bytes=free_bytes,
        to_download_bytes=to_download_bytes,
        variant_estimate_bytes=variants,
        free_after_bytes=after,
        min_free_after_bytes=min_free_after,
    )


def fetch_originals(
    paths: Paths,
    ingest_sd: StageDir,
    dedupe_sd: StageDir,
    *,
    min_free_after: int = MIN_FREE_AFTER,
) -> dict[str, Any]:
    """Plan, check the disk guard, then fetch. Never deletes anything under ``data/raw``."""
    out_dir = originals_dir(paths)
    ensure_images_csv(out_dir / "metadata" / "images.csv.gz")
    selection = write_selection(paths, ingest_sd, dedupe_sd)
    t0 = time.perf_counter()
    plan = _fetch(selection, out_dir, "--dry-run")
    free = shutil.disk_usage(out_dir).free
    decision = disk_guard(
        free, int(plan["to_download_bytes"]), int(plan["planned_bytes"]), min_free_after
    )
    report: dict[str, Any] = {
        "selection": str(selection),
        "plan": plan,
        "disk_guard": decision.__dict__,
        "plan_seconds": round(time.perf_counter() - t0, 2),
    }
    if plan.get("status") == "over_budget_stop_and_ask":
        report["status"] = "over_budget_stop_and_ask"
        return report
    if not decision.proceed:
        report["status"] = "skipped_disk_guard"
        return report
    t1 = time.perf_counter()
    report["fetch"] = _fetch(selection, out_dir)
    report["fetch_seconds"] = round(time.perf_counter() - t1, 2)
    report["status"] = report["fetch"].get("status", "unknown")
    return report


IMAGES_CSV_URL = "https://amazon-berkeley-objects.s3.amazonaws.com/images/metadata/images.csv.gz"
IMAGES_CSV_SIZE = 6_430_535
"""Bytes of ``images/metadata/images.csv.gz`` (ADR-0008 investigation, 2026-12-29)."""
IMAGES_CSV_SHA256 = "915263ef354d7a5d3503e899e610082f510c0011cccd5b4dc4f4c5efa86ef539"
"""SHA-256 of ``images/metadata/images.csv.gz`` (review SEC-P2-03; ``shasum -a 256
data/raw/abo_originals/metadata/images.csv.gz`` on the size-verified 2026-12-29 download, whose
MD5 also equals the S3 ETag ``d919359284ace5bb02b8bc1345785571``; recorded in ADR-0008). This
file decides every original path that is fetched, so it is pinned like the two archives."""


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_images_csv(path: pathlib.Path) -> None:
    """Raise ``RuntimeError`` unless ``path`` has the pinned size and SHA-256."""
    size = path.stat().st_size
    if size != IMAGES_CSV_SIZE:
        raise RuntimeError(f"images.csv.gz: {size} bytes, expected {IMAGES_CSV_SIZE}")
    sha = _sha256_file(path)
    if sha != IMAGES_CSV_SHA256:
        raise RuntimeError(f"images.csv.gz: SHA-256 {sha}, expected {IMAGES_CSV_SHA256}")


def _download_images_csv(dest: pathlib.Path, url: str = IMAGES_CSV_URL) -> None:
    """Download, verify size + SHA-256, then move into place (deleted on mismatch)."""
    import urllib.request

    if not url.startswith("https://"):
        raise ValueError(f"only https URLs are supported: {url!r}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 - https only (above)
        tmp.write_bytes(resp.read())
    try:
        verify_images_csv(tmp)
    except RuntimeError:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, dest)


def ensure_images_csv(csv_path: pathlib.Path) -> None:
    """Download ``images.csv.gz`` if absent; verify it (also when reused from disk)."""
    if not csv_path.is_file():
        _download_images_csv(csv_path)
    verify_images_csv(csv_path)


def reachable(url: str = IMAGES_CSV_URL, timeout: float = 10.0) -> bool:
    """One HEAD request: is the ABO bucket reachable (``auto`` mode probes before planning)?"""
    import urllib.error
    import urllib.request

    if not url.startswith("https://"):
        return False
    req = urllib.request.Request(url, method="HEAD")  # noqa: S310 - https only (above)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return int(resp.status) == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def cached_originals(paths: Paths) -> bool:
    """A previous fetch left originals on disk (``abo_originals/manifest.jsonl``)."""
    return (originals_dir(paths) / "manifest.jsonl").is_file()


def image_paths(csv_path: pathlib.Path, wanted: set[str]) -> dict[str, str]:
    """``image_id -> <xx>/<hex>.jpg`` from the untrusted ``images.csv.gz`` (paths validated)."""
    out: dict[str, str] = {}
    with gzip.open(csv_path, "rt", encoding="utf-8") as fh:
        header = fh.readline().strip().split(",")
        idx_id, idx_path = header.index("image_id"), header.index("path")
        for line in fh:
            cols = line.rstrip("\n").split(",")
            if len(cols) <= max(idx_id, idx_path) or cols[idx_id] not in wanted:
                continue
            if PATH_RE.match(cols[idx_path]):
                out[cols[idx_id]] = cols[idx_path]
    return out


@dataclass(frozen=True)
class HiresJob:
    item_id: str
    image_id: str
    source: str
    out_dir: str


def process_original(job: HiresJob) -> dict[str, Any]:
    """Encode the 512 / 1024 variants of one original; ``{"rejected": reason}`` on failure."""
    out = pathlib.Path(job.out_dir)
    try:
        data = pathlib.Path(job.source).read_bytes()
        img = decode(data)
    except (ImageRejectedError, OSError) as exc:
        reason = exc.reason if isinstance(exc, ImageRejectedError) else "unreadable"
        return {"item_id": job.item_id, "rejected": reason}
    sha = hashlib.sha256(data).hexdigest()
    stats = border_stats(img)
    pad = (
        (255, 255, 255)
        if stats["bg_white_fraction"] >= WHITE_BG_FRACTION
        else tuple(int(x) for x in stats["bg_median_rgb"])
    )
    square = pad_square(img, (int(pad[0]), int(pad[1]), int(pad[2])))
    side = square.width
    variants: list[dict[str, Any]] = []
    ms: dict[str, float] = collections.defaultdict(float)
    for target in HIRES_WIDTHS:
        vw = min(target, side)
        if any(v["width"] == vw for v in variants):
            continue  # small original: 512 and 1024 would be the same image
        resized = square if vw == side else square.resize((vw, vw), Image.Resampling.LANCZOS)
        for fmt in FORMATS:
            t0 = time.perf_counter()
            blob = encode(resized, fmt, AVIF_QUALITY if fmt == "avif" else WEBP_QUALITY)
            ms[f"{fmt}_{target}"] += (time.perf_counter() - t0) * 1000
            key = thumb_key(sha, vw, fmt)
            dest = out / "media" / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)
            variants.append(
                {"format": fmt, "width": vw, "height": vw, "key": key, "bytes": len(blob)}
            )
    return {
        "item_id": job.item_id,
        "image_id": job.image_id,
        "original_sha256": sha,
        "original_bytes": len(data),
        "original_width": img.width,
        "original_height": img.height,
        "variants": variants,
        "encode_ms": {k: round(v, 2) for k, v in ms.items()},
    }


MAX_DEFAULT_WORKERS = 6
"""Default worker cap (QA3): ``cpu_count - 1`` = 11 encoders took a shared 12-core machine to a
1-minute load of 58. ``TASTEGRAPH_PIPELINE_WORKERS`` overrides it."""


def default_workers() -> int:
    """``TASTEGRAPH_PIPELINE_WORKERS`` if set (>= 1), else ``min(cpu_count - 1, 6)``."""
    raw = os.environ.get("TASTEGRAPH_PIPELINE_WORKERS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return max(1, min((os.cpu_count() or 2) - 1, MAX_DEFAULT_WORKERS))


def originals_fingerprint(jobs: list[HiresJob], root: pathlib.Path) -> str:
    """Digest of the selected originals: item, image, path relative to ``root`` and byte size.

    Independent of the checkout location (relative paths) and of ``manifest.jsonl`` bookkeeping.
    """
    h = hashlib.sha256()
    for j in sorted(jobs, key=lambda j: (j.item_id, j.image_id)):
        src = pathlib.Path(j.source)
        try:
            rel = src.relative_to(root).as_posix()
        except ValueError:
            rel = src.name
        h.update(f"{j.item_id}\t{j.image_id}\t{rel}\t{src.stat().st_size}\n".encode())
    return h.hexdigest()


def run(
    paths: Paths,
    ingest_sd: StageDir,
    dedupe_sd: StageDir,
    *,
    workers: int | None = None,
    force: bool = False,
) -> StageDir | None:
    """Variants from the fetched originals; ``None`` if no original of the selection exists."""
    out_dir = originals_dir(paths)
    manifest = out_dir / "manifest.jsonl"
    csv_path = out_dir / "metadata" / "images.csv.gz"
    if not manifest.is_file() or not csv_path.is_file():
        return None
    kept = set(load_kept(dedupe_sd))
    served = served_images(ingest_sd, dedupe_sd)
    by_image = {image_id: item_id for item_id, image_id in served.items()}
    rel = image_paths(csv_path, set(by_image))
    jobs = []
    for image_id, item_id in sorted(by_image.items(), key=lambda kv: kv[1]):
        p = rel.get(image_id)
        src = out_dir / "original" / p if p else None
        if src is not None and src.is_file():
            jobs.append(HiresJob(item_id, image_id, str(src), ""))
    if not jobs:
        return None
    params = {
        "widths": HIRES_WIDTHS,
        "formats": FORMATS,
        "webp": WEBP_QUALITY,
        "avif": AVIF_QUALITY,
    }
    inputs = {
        "dedupe": dedupe_sd.key,
        "ingest": ingest_sd.key,
        # QA3: keyed on the selected originals themselves, not on manifest.jsonl, which the
        # originals stage rewrites on every run (per-row status) and so missed the cache.
        "originals": originals_fingerprint(jobs, out_dir / "original"),
        "n_originals": str(len(jobs)),
    }
    sd = stage_dir(paths.derived_dir, STAGE, stage_key(STAGE, CODE_VERSION, params, inputs))
    if sd.complete and not force:
        return sd
    sd.prepare()
    jobs = [HiresJob(j.item_id, j.image_id, j.source, str(sd.path)) for j in jobs]
    n_workers = workers or default_workers()
    t0 = time.perf_counter()
    if n_workers == 1:
        results = [process_original(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(process_original, jobs, chunksize=8))
    seconds = time.perf_counter() - t0
    ok = [r for r in results if "rejected" not in r]
    rejected = [r for r in results if "rejected" in r]
    with (sd.path / "hires.jsonl").open("w", encoding="utf-8") as fh:
        for r in ok:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    by_variant: dict[str, list[float]] = collections.defaultdict(list)
    for r in ok:
        for v in r["variants"]:
            by_variant[f"{v['format']}_{v['width']}"].append(v["bytes"])
    enc: dict[str, list[float]] = collections.defaultdict(list)
    for r in ok:
        for k, v in r["encode_ms"].items():
            enc[k].append(v)
    variant_total = sum(sum(v) for v in by_variant.values())
    original_total = sum(r["original_bytes"] for r in ok)
    sd.finish(
        {
            "code_version": CODE_VERSION,
            "params": params,
            "inputs": inputs,
            "n_kept_items": len(kept),
            "n_originals": len(jobs),
            "n_encoded": len(ok),
            "rejected_by_reason": dict(collections.Counter(r["rejected"] for r in rejected)),
            "original_total_bytes": original_total,
            "variant_total_bytes": variant_total,
            "variant_bytes_ratio": round(variant_total / max(original_total, 1), 4),
            "variant_bytes": {k: _images._quantiles(v) for k, v in sorted(by_variant.items())},
            "variant_count": {k: len(v) for k, v in sorted(by_variant.items())},
            "variant_total_bytes_by_kind": {k: int(sum(v)) for k, v in sorted(by_variant.items())},
            "encode_ms_per_image": {k: _images._quantiles(v) for k, v in sorted(enc.items())},
            "workers": n_workers,
            "seconds": round(seconds, 2),
        }
    )
    return sd


def load_hires(sd: StageDir) -> list[dict[str, Any]]:
    with (sd.path / "hires.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def latest_for(paths: Paths, ingest_sd: StageDir, dedupe_sd: StageDir) -> StageDir | None:
    """The hires stage for this selection if the originals are on disk (cached, else built)."""
    return run(paths, ingest_sd, dedupe_sd)
