"""Stage 2 — images: extract the selected main images from the tar (random access, no full
extraction), drop broken / undecodable / too-small images, compute a 64-bit pHash, a
background-whiteness statistic, and the ADR-0008 thumbnail variants.

Variants (ADR-0008 as amended for the 256 px small set): the image is padded to a square
(white, or the median border colour when the background is not white) and encoded at
``min(256, long edge)`` px as WebP and AVIF, plus a 16 px WebP blur placeholder inlined as a
``data:`` URL. Keys are content-addressed: ``img/{sha256(source)[:16]}/{w}.{fmt}``.

Output (``<derived>/images/<key>/``): ``images.jsonl`` (kept), ``rejected.jsonl``,
``src/<image_id>.jpg`` (source bytes, input to the embed stage), ``media/img/...`` (variants,
uploaded by the load stage) and ``manifest.json``.
"""

from __future__ import annotations

import base64
import collections
import hashlib
import io
import json
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn

from tastegraph_pipeline.cache import StageDir, code_digest, stage_dir, stage_key
from tastegraph_pipeline.config import Paths
from tastegraph_pipeline.ingest import load_items
from tastegraph_pipeline.tarindex import IMAGES_PREFIX, TarIndex

STAGE = "images"
CODE_VERSION_BASE = "images/v1"
CODE_VERSION = CODE_VERSION_BASE + "+" + code_digest(sys.modules[__name__])

MIN_LONG_EDGE = 128
"""Reject images whose long edge is below this (px). The small set is <= 256 px."""
MIN_SOURCE_BYTES = 1024
"""Reject sources under 1 KiB (placeholders / truncated files)."""
VARIANT_WIDTHS = (256,)
"""Target widths; each is emitted as ``min(w, long edge)`` and never upscaled (ADR-0008)."""
FORMATS = ("avif", "webp")
WEBP_QUALITY = 82
AVIF_QUALITY = 60
BLUR_WIDTH = 16
BLUR_QUALITY = 40
WHITE_LEVEL = 235
"""A border pixel counts as white when all channels are >= this."""
WHITE_BG_FRACTION = 0.9
"""Pad with pure white when at least this fraction of the border is white."""
MAX_DECODE_PIXELS = 4096 * 4096

Image.MAX_IMAGE_PIXELS = MAX_DECODE_PIXELS  # decompression-bomb guard for untrusted input

CONTENT_TYPES = {"avif": "image/avif", "webp": "image/webp", "jpeg": "image/jpeg"}

DECODE_FORMATS = ("JPEG", "PNG", "WEBP")
"""Formats Pillow may decode from untrusted ABO bytes; anything else (TIFF, ...) is rejected."""


class ImageRejectedError(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


def thumb_key(source_sha256: str, width: int, fmt: str) -> str:
    """Content-addressed object key, e.g. ``img/3fa9c0e1d2b4a6f8/256.webp``."""
    if fmt not in CONTENT_TYPES:
        raise ValueError(f"unknown format {fmt!r}")
    if width < 1:
        raise ValueError("width must be >= 1")
    return f"img/{source_sha256[:16]}/{width}.{fmt}"


def decode(data: bytes) -> Image.Image:
    """Decode untrusted bytes to an RGB image (alpha composited on white)."""
    if len(data) < MIN_SOURCE_BYTES:
        raise ImageRejectedError("too_small_bytes", f"{len(data)} B")
    try:
        with Image.open(io.BytesIO(data), formats=DECODE_FORMATS) as probe:
            probe.verify()
        img = Image.open(io.BytesIO(data), formats=DECODE_FORMATS)
        img.load()
    except Exception as exc:  # PIL raises many types for corrupt input
        raise ImageRejectedError("undecodable", type(exc).__name__) from exc
    rgb: Image.Image = ImageOps.exif_transpose(img) or img
    if rgb.mode in ("RGBA", "LA", "P"):
        rgba = rgb.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(bg, rgba)
    return rgb.convert("RGB")


def phash64(img: Image.Image) -> int:
    """64-bit DCT perceptual hash (Zauner 2010 / ``imagehash.phash``): grey 32x32, 2-D DCT,
    top-left 8x8 block, bit = coefficient > median. Returned as an unsigned int."""
    g = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = dctn(g, type=2, norm="ortho")[:8, :8]
    bits = (low > np.median(low)).flatten()
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def to_signed64(v: int) -> int:
    """Unsigned 64-bit -> two's-complement int64 (Postgres BIGINT)."""
    return v - (1 << 64) if v >= 1 << 63 else v


def hamming(a: int, b: int) -> int:
    return ((a ^ b) & ((1 << 64) - 1)).bit_count()


def border_stats(img: Image.Image) -> dict[str, Any]:
    """Background statistics of the outer ring (4% of the short side, >= 2 px)."""
    a = np.asarray(img, dtype=np.uint8)
    h, w = a.shape[:2]
    r = max(2, round(0.04 * min(h, w)))
    ring = np.concatenate(
        [
            a[:r].reshape(-1, 3),
            a[-r:].reshape(-1, 3),
            a[:, :r].reshape(-1, 3),
            a[:, -r:].reshape(-1, 3),
        ]
    )
    white = (ring.min(axis=1) >= WHITE_LEVEL).mean()
    med = np.median(ring, axis=0).astype(int)
    lum = (0.2126 * ring[:, 0] + 0.7152 * ring[:, 1] + 0.0722 * ring[:, 2]).mean()
    return {
        "bg_white_fraction": round(float(white), 4),
        "bg_median_rgb": [int(x) for x in med],
        "bg_mean_luminance": round(float(lum), 2),
    }


def pad_square(img: Image.Image, color: tuple[int, int, int]) -> Image.Image:
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), color)
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def encode(img: Image.Image, fmt: str, quality: int) -> bytes:
    buf = io.BytesIO()
    if fmt == "webp":
        img.save(buf, format="WEBP", quality=quality, method=6)
    elif fmt == "avif":
        img.save(buf, format="AVIF", quality=quality, speed=6)
    else:
        raise ValueError(fmt)
    return buf.getvalue()


def blur_data_url(img: Image.Image) -> str:
    small = img.resize(
        (BLUR_WIDTH, max(1, round(BLUR_WIDTH * img.height / img.width))), Image.Resampling.BOX
    )
    data = encode(small, "webp", BLUR_QUALITY)
    return "data:image/webp;base64," + base64.b64encode(data).decode("ascii")


@dataclass(frozen=True)
class Job:
    item_id: str
    image_id: str
    data: bytes
    out_dir: str


def source_path(out: pathlib.Path, image_id: str) -> pathlib.Path:
    """``<out>/src/<image_id>.jpg``, refusing ids that would escape ``<out>/src`` (untrusted)."""
    base = (out / "src").resolve()
    path = (base / f"{image_id}.jpg").resolve()
    if path.parent != base:
        raise ImageRejectedError("bad_image_id", image_id[:80])
    return path


def process_one(job: Job) -> dict[str, Any]:
    """Process one source image; returns a kept row or ``{"rejected": reason}``."""
    out = pathlib.Path(job.out_dir)
    try:
        src = source_path(out, job.image_id)
        img = decode(job.data)
        w, h = img.size
        if max(w, h) < MIN_LONG_EDGE:
            raise ImageRejectedError("too_small", f"{w}x{h}")
    except ImageRejectedError as rej:
        return {
            "item_id": job.item_id,
            "image_id": job.image_id,
            "rejected": rej.reason,
            "detail": rej.detail,
        }
    sha = hashlib.sha256(job.data).hexdigest()
    stats = border_stats(img)
    pad = (
        (255, 255, 255)
        if stats["bg_white_fraction"] >= WHITE_BG_FRACTION
        else tuple(stats["bg_median_rgb"])
    )
    square = pad_square(img, (int(pad[0]), int(pad[1]), int(pad[2])))
    side = square.width
    variants = []
    timings: dict[str, float] = {}
    for target in VARIANT_WIDTHS:
        vw = min(target, side)
        resized = square if vw == side else square.resize((vw, vw), Image.Resampling.LANCZOS)
        for fmt in FORMATS:
            t0 = time.perf_counter()
            data = encode(resized, fmt, AVIF_QUALITY if fmt == "avif" else WEBP_QUALITY)
            timings[fmt] = timings.get(fmt, 0.0) + (time.perf_counter() - t0) * 1000
            key = thumb_key(sha, vw, fmt)
            dest = out / "media" / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            variants.append(
                {"format": fmt, "width": vw, "height": vw, "key": key, "bytes": len(data)}
            )
    t0 = time.perf_counter()
    blur = blur_data_url(square)
    timings["blur"] = (time.perf_counter() - t0) * 1000
    src.write_bytes(job.data)
    return {
        "item_id": job.item_id,
        "image_id": job.image_id,
        "sha256": sha,
        "source_width": w,
        "source_height": h,
        "source_bytes": len(job.data),
        "width": side if side <= max(VARIANT_WIDTHS) else max(VARIANT_WIDTHS),
        "height": side if side <= max(VARIANT_WIDTHS) else max(VARIANT_WIDTHS),
        "phash": phash64(img),
        "pad_rgb": list(pad),
        **stats,
        "variants": variants,
        "blur_data_url": blur,
        "encode_ms": {k: round(v, 3) for k, v in timings.items()},
    }


def _quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    a = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(a.min()), 4),
        "p05": round(float(np.percentile(a, 5)), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "max": round(float(a.max()), 4),
        "mean": round(float(a.mean()), 4),
    }


def run(
    paths: Paths, ingest_sd: StageDir, *, workers: int | None = None, force: bool = False
) -> StageDir:
    params = {
        "min_long_edge": MIN_LONG_EDGE,
        "min_source_bytes": MIN_SOURCE_BYTES,
        "widths": VARIANT_WIDTHS,
        "formats": FORMATS,
        "webp_quality": WEBP_QUALITY,
        "avif_quality": AVIF_QUALITY,
        "blur": [BLUR_WIDTH, BLUR_QUALITY],
        "white_level": WHITE_LEVEL,
        "white_bg_fraction": WHITE_BG_FRACTION,
    }
    sd = stage_dir(
        paths.derived_dir, STAGE, stage_key(STAGE, CODE_VERSION, params, {"ingest": ingest_sd.key})
    )
    if sd.complete and not force:
        return sd
    sd.prepare()
    (sd.path / "src").mkdir()
    t0 = time.perf_counter()
    items = load_items(ingest_sd)
    by_name = {IMAGES_PREFIX + r["image"]["path"]: r for r in items}
    tar = TarIndex.build(paths.images_tar, paths.derived_dir)
    jobs = [
        Job(by_name[name]["item_id"], by_name[name]["main_image_id"], data, str(sd.path))
        for name, data in tar.read_many(list(by_name))
    ]
    t_read = time.perf_counter() - t0
    n_workers = workers or max(1, (os.cpu_count() or 2) - 1)
    t1 = time.perf_counter()
    if n_workers == 1:
        results = [process_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(process_one, jobs, chunksize=16))
    t_proc = time.perf_counter() - t1
    kept = sorted((r for r in results if "rejected" not in r), key=lambda r: r["item_id"])
    rejected = sorted((r for r in results if "rejected" in r), key=lambda r: r["item_id"])
    with (sd.path / "images.jsonl").open("w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    with (sd.path / "rejected.jsonl").open("w", encoding="utf-8") as fh:
        for r in rejected:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    bytes_by_fmt: dict[str, list[float]] = collections.defaultdict(list)
    for r in kept:
        for v in r["variants"]:
            bytes_by_fmt[v["format"]].append(v["bytes"])
    sd.finish(
        {
            "code_version": CODE_VERSION,
            "params": params,
            "inputs": {"ingest": ingest_sd.key},
            "n_input": len(items),
            "n_kept": len(kept),
            "rejected_by_reason": dict(collections.Counter(r["rejected"] for r in rejected)),
            "source_long_edge": _quantiles(
                [max(r["source_width"], r["source_height"]) for r in kept]
            ),
            "source_short_edge": _quantiles(
                [min(r["source_width"], r["source_height"]) for r in kept]
            ),
            "variant_bytes": {f: _quantiles(v) for f, v in bytes_by_fmt.items()},
            "variant_total_bytes": {f: int(sum(v)) for f, v in bytes_by_fmt.items()},
            "blur_data_url_chars": _quantiles([len(r["blur_data_url"]) for r in kept]),
            "encode_ms_per_image": {
                f: _quantiles([r["encode_ms"][f] for r in kept]) for f in (*FORMATS, "blur")
            },
            "bg_white_fraction": _quantiles([r["bg_white_fraction"] for r in kept]),
            "n_white_background": sum(
                1 for r in kept if r["bg_white_fraction"] >= WHITE_BG_FRACTION
            ),
            "workers": n_workers,
            "seconds_read": round(t_read, 2),
            "seconds_process": round(t_proc, 2),
        }
    )
    return sd


def load_images(sd: StageDir) -> list[dict[str, Any]]:
    with (sd.path / "images.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]
