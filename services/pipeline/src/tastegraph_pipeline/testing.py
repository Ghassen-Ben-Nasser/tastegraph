"""Test helpers: a tiny synthetic ABO download (listings + image tar) and a torch-free fake
embed stage. Used by ``services/pipeline/tests``; not imported by the pipeline itself."""

from __future__ import annotations

import csv
import gzip
import io
import json
import pathlib
import tarfile
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from tastegraph_pipeline.config import Paths

SHAPES = ("rect", "ellipse", "triangle", "bar")


def product_image(seed: int, *, size: tuple[int, int] = (256, 256), bg: int = 255) -> Image.Image:
    """A synthetic 'product shot': one coloured shape on a plain background."""
    rng = np.random.default_rng(seed)
    w, h = size
    img = Image.new("RGB", size, (bg, bg, bg))
    d = ImageDraw.Draw(img)
    color = tuple(int(c) for c in rng.integers(0, 200, 3))
    x0, y0 = int(w * rng.uniform(0.1, 0.3)), int(h * rng.uniform(0.1, 0.3))
    x1, y1 = int(w * rng.uniform(0.6, 0.9)), int(h * rng.uniform(0.6, 0.9))
    shape = SHAPES[seed % len(SHAPES)]
    if shape == "rect":
        d.rectangle((x0, y0, x1, y1), fill=color)
    elif shape == "ellipse":
        d.ellipse((x0, y0, x1, y1), fill=color)
    elif shape == "triangle":
        d.polygon([(x0, y1), (x1, y1), ((x0 + x1) // 2, y0)], fill=color)
    else:
        d.rectangle((x0, (y0 + y1) // 2 - 10, x1, (y0 + y1) // 2 + 10), fill=color)
    for _ in range(3):  # texture so the pHash has structure
        cx, cy = int(rng.integers(x0, x1)), int(rng.integers(y0, y1))
        d.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), fill=tuple(255 - c for c in color))
    return img


def jpeg_bytes(img: Image.Image, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def listing(
    item_id: str,
    ptype: str,
    name: str,
    image_id: str,
    *,
    brand: str = "Rivet",
    color: str | None = "Navy",
    color_std: str | None = "blue",
    material: str | None = "Oak wood",
    style: str | None = "Mid-Century Modern",
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "item_id": item_id,
        "product_type": [{"value": ptype}],
        "item_name": [{"language_tag": "en_US", "value": name}],
        "brand": [{"language_tag": "en_US", "value": brand}],
        "main_image_id": image_id,
        "domain_name": "example.com",
    }
    if color:
        rec["color"] = [
            {
                "language_tag": "en_US",
                "value": color,
                "standardized_values": [color_std] if color_std else [],
            }
        ]
    if material:
        rec["material"] = [{"language_tag": "en_US", "value": material}]
    if style:
        rec["style"] = [{"language_tag": "en_US", "value": style}]
    return rec


CATEGORIES = [
    ("CHAIR", "Lounge Chair"),
    ("SOFA", "Tufted Sofa"),
    ("TABLE", "Coffee Table"),
    ("LAMP", "Floor Lamp"),
    ("RUG", "Area Rug"),
    ("VASE", "Ceramic Vase"),
    ("SHELF", "Bookshelf"),
    ("BED", "Platform Bed"),
]


def build_abo(root: pathlib.Path, n_per_type: int = 6) -> dict[str, Any]:  # noqa: PLR0915
    """Write ``root/listings/metadata/listings_0.json.gz`` and ``root/abo-images-small.tar``.

    Contents: ``n_per_type`` items per category, plus deliberate junk: a non-English listing,
    a rejected type, a swatch, a duplicate item_id, a shared main image, a third colour variant
    of one family, an undecodable image and a too-small image, and an exact duplicate image
    under a different id (near-duplicate removal).
    """
    meta = root / "listings" / "metadata"
    meta.mkdir(parents=True)
    recs: list[dict[str, Any]] = []
    images: dict[str, bytes] = {}
    sizes: dict[str, tuple[int, int]] = {}
    seed = 0
    for ptype, noun in CATEGORIES:
        for k in range(n_per_type):
            seed += 1
            iid = f"B{ptype[:3]}{k:04d}"
            img_id = f"img{seed:05d}"
            recs.append(
                listing(iid, ptype, f'Amazon Brand - Rivet Model{seed} {noun}, 30"W, Navy', img_id)
            )
            im = product_image(seed)
            images[img_id] = jpeg_bytes(im)
            sizes[img_id] = im.size
    # junk
    recs.append(
        {
            **listing("BNOEN0001", "CHAIR", "x", "imgjunk1"),
            "item_name": [{"language_tag": "de_DE", "value": "Stuhl"}],
        }
    )
    recs.append(listing("BREJ00001", "LIGHT_BULB", "LED Bulb", "imgjunk2"))
    recs.append(listing("BSWA00001", "CHAIR", "Navy Swatch, Rivet", "imgjunk3"))
    recs.append(
        listing("BCHA0000", "CHAIR", "Amazon Brand - Rivet Dup Lounge Chair", "imgjunk4")
    )  # dup id
    recs.append(
        listing("BSHARED01", "CHAIR", "Shared Image Chair", "img00001")
    )  # shared main image
    for c, cs in (("Grey", "gray"), ("Red", "red"), ("Green", "green")):
        seed += 1
        img_id = f"img{seed:05d}"
        recs.append(
            listing(
                f"BFAM{c.upper():0<5}",
                "SOFA",
                f"Rivet Family Sofa {c}",
                img_id,
                color=c,
                color_std=cs,
            )
        )
        images[img_id] = jpeg_bytes(product_image(seed))
        sizes[img_id] = (256, 256)
    seed += 1
    recs.append(listing("BBROKEN01", "TABLE", "Rivet Broken Side Table", "imgbroken"))
    images["imgbroken"] = b"\xff\xd8\xff" + b"\x00" * 4000  # truncated JPEG
    sizes["imgbroken"] = (256, 256)
    recs.append(listing("BSMALL001", "TABLE", "Rivet Tiny Side Table", "imgsmall"))
    small = product_image(999, size=(64, 64))
    images["imgsmall"] = jpeg_bytes(small, quality=100) + b"\x00" * 2048  # pad past byte floor
    sizes["imgsmall"] = (64, 64)
    recs.append(listing("BDUPE0001", "LAMP", "Rivet Copy Floor Lamp", "imgdupe"))
    images["imgdupe"] = images["img00025"]  # identical bytes to BRUG0000 (seed 25)
    sizes["imgdupe"] = (256, 256)

    with gzip.open(meta / "listings_0.json.gz", "wt", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")

    csv_buf = io.StringIO()
    w = csv.writer(csv_buf)
    w.writerow(["image_id", "height", "width", "path"])
    tar_path = root / "abo-images-small.tar"
    with tarfile.open(tar_path, "w") as tf:
        for img_id, data in images.items():
            path = f"{img_id[-2:]}/{img_id}.jpg"
            info = tarfile.TarInfo(f"images/small/{path}")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
            w.writerow([img_id, sizes[img_id][1], sizes[img_id][0], path])
        gz = gzip.compress(csv_buf.getvalue().encode())
        info = tarfile.TarInfo("images/metadata/images.csv.gz")
        info.size = len(gz)
        tf.addfile(info, io.BytesIO(gz))
    return {"n_listings": len(recs), "n_per_type": n_per_type}


def fake_embed_stage(
    paths: Paths, images_sd: Any, *, non_product: tuple[str, ...] = (), dim: int = 32
) -> Any:
    """An embed-stage directory without torch: a Gaussian vector seeded by the image's sha256
    (identical bytes -> identical vector; different images -> near-orthogonal)."""
    from tastegraph_pipeline.cache import stage_dir, stage_key
    from tastegraph_pipeline.embedders import get_spec
    from tastegraph_pipeline.images import load_images

    rows = load_images(images_sd)
    ids = [r["item_id"] for r in rows]
    vecs = []
    for r in rows:
        rng = np.random.default_rng(int(r["sha256"][:15], 16))
        v = rng.standard_normal(dim)
        vecs.append(v / np.linalg.norm(v))
    arr = np.asarray(vecs, dtype=np.float32)
    sd = stage_dir(
        paths.derived_dir, "embed", stage_key("embed", "fake", {}, {"images": images_sd.key})
    )
    sd.prepare()
    (sd.path / "ids.json").write_text(json.dumps(ids))
    np.save(sd.path / "siglip2-base.npy", arr)
    zs = {
        i: {"p_non_product": 0.99 if i in non_product else 0.01, "top_prompt": "fake"} for i in ids
    }
    (sd.path / "zeroshot.json").write_text(json.dumps(zs))
    spec = get_spec("siglip2-base")
    sd.finish(
        {
            "models": [
                {
                    "name": "siglip2-base",
                    "hf_id": spec.hf_id,
                    "model_version": spec.model_version,
                    "dim": dim,
                }
            ]
        }
    )
    return sd
