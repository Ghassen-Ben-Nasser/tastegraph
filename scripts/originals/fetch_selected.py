"""Fetch ABO original-resolution images for the selected catalog items only.

Inputs:

* ``--items``: the selection. ``.jsonl`` (objects with ``main_image_id`` or ``image_id``),
  ``.csv`` (a ``main_image_id`` or ``image_id`` column) or plain text (one image id per line,
  ``#`` comments allowed).
* ``--images-csv``: ABO ``images/metadata/images.csv.gz`` (``image_id,height,width,path``;
  the dims are the originals'). Maps image ids to ``<xx>/<hex>.jpg`` paths.

Sources:

* ``--source objects`` (default): GET ``images/original/<path>`` as individual S3 objects.
* ``--source index``: byte-range GET from ``abo-images-original.tar`` using the offset index
  written by ``index_tar.py`` (fallback if per-object access ever disappears).

Two passes. The *plan* pass sizes every selected original (HEAD per object, or the index's
recorded size) and refuses to continue if the total exceeds ``--budget-gb`` (default 20, the
brief's stop-and-ask limit) unless ``--allow-over-budget`` is given. ``--dry-run`` stops after
the plan. The *fetch* pass downloads with ``--workers`` threads (one keep-alive connection
each) into ``--out-dir/original/<path>``, skips files already present with the planned size
(resumable), writes atomically, and appends ``manifest.jsonl``. In objects mode each body (and
each reused file) must also match the HEAD ETag when that ETag is a single-part S3 MD5; a
reused file that does not is fetched again, a fetched body that does not is an error
(review SEC-P2-03). ``manifest.jsonl`` records the ETag next to the SHA-256.

All paths come from untrusted downloaded metadata and are validated against
``^[0-9a-f]{2}/[0-9a-f]+\\.(jpg|png)$`` before use.

Usage (repository root; standard library only):

    python3 -I scripts/originals/fetch_selected.py --items selected_image_ids.txt --dry-run
    python3 -I scripts/originals/fetch_selected.py --items data/derived/catalog.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import dataclasses
import gzip
import hashlib
import io
import json
import os
import pathlib
import re
import sys
import threading
import time
from collections.abc import Callable, Iterable

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from abo_http import (
    ORIGINAL_PREFIX_URL,
    ORIGINAL_TAR_URL,
    RangeClient,
    split_url,
)
from tarwalk import IndexStore

DEFAULT_IMAGES_CSV = pathlib.Path("data/raw/abo_originals/metadata/images.csv.gz")
DEFAULT_OUT = pathlib.Path("data/raw/abo_originals")
DEFAULT_INDEX = pathlib.Path("data/derived/originals_index")
PATH_RE = re.compile(r"^[0-9a-f]{2}/[0-9a-f]+\.(jpg|png)$")
IMAGE_ID_RE = re.compile(r"^[0-9A-Za-z+\-_.]{6,40}$")
MD5_RE = re.compile(r"^[0-9a-f]{32}$")
GB = 1_000_000_000


@dataclasses.dataclass(frozen=True)
class ImageMeta:
    image_id: str
    height: int
    width: int
    path: str


@dataclasses.dataclass
class PlanItem:
    meta: ImageMeta
    size: int
    data_offset: int | None = None  # tar offset in index mode
    etag: str = ""  # HEAD ETag in objects mode ("" in index mode: the index has no digest)


def etag_md5(etag: str) -> str | None:
    """The body MD5 an S3 ETag stands for, or ``None`` if it does not stand for one.

    A single-part S3 object's ETag is the hex MD5 of its body (quoted); a multipart upload's
    ETag carries a ``-<parts>`` suffix and is not a body digest (review SEC-P2-03)."""
    tag = etag.strip().removeprefix("W/").strip('"').lower()
    if "-" in tag or not MD5_RE.match(tag):
        return None
    return tag


def check_etag(item: PlanItem, data: bytes) -> None:
    """Raise ``RuntimeError`` if ``data`` does not match the planned single-part ETag."""
    want = etag_md5(item.etag)
    if want is None:
        return
    got = hashlib.md5(data, usedforsecurity=False).hexdigest()
    if got != want:
        raise RuntimeError(f"{item.meta.path}: body MD5 {got} does not match ETag {item.etag}")


# ------------------------------------------------------------------ inputs


def read_selection(path: pathlib.Path) -> list[str]:
    """Image ids from a .jsonl / .csv / text selection file, de-duplicated, order kept."""
    text = path.read_text(encoding="utf-8")
    ids: list[str] = []
    if path.suffix == ".jsonl":
        for line in text.splitlines():
            if line.strip():
                obj = json.loads(line)
                val = obj.get("main_image_id") or obj.get("image_id")
                if val:
                    ids.append(str(val))
    elif path.suffix == ".csv":
        reader = csv.DictReader(io.StringIO(text))
        col = "main_image_id" if "main_image_id" in (reader.fieldnames or []) else "image_id"
        ids.extend(row[col] for row in reader if row.get(col))
    else:
        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if line:
                ids.append(line)
    seen: set[str] = set()
    out: list[str] = []
    for i in ids:
        if not IMAGE_ID_RE.match(i):
            raise ValueError(f"invalid image id {i!r} in {path}")
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def load_images_csv(path: pathlib.Path, wanted: set[str] | None = None) -> dict[str, ImageMeta]:
    out: dict[str, ImageMeta] = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            iid = row["image_id"]
            if wanted is not None and iid not in wanted:
                continue
            p = row["path"]
            if not PATH_RE.match(p):
                raise ValueError(f"unexpected image path {p!r} for {iid}")
            out[iid] = ImageMeta(iid, int(row["height"]), int(row["width"]), p)
    return out


# ------------------------------------------------------------------ plan


def plan_from_index(metas: list[ImageMeta], index_dir: pathlib.Path) -> list[PlanItem]:
    want = {f"images/original/{m.path}": m for m in metas}
    found: dict[str, PlanItem] = {}
    for member in IndexStore(index_dir).iter_members():
        m = want.get(member.name)
        if m is not None:
            found[m.image_id] = PlanItem(m, member.size, member.data_offset)
    missing = [m.image_id for m in metas if m.image_id not in found]
    if missing:
        raise SystemExit(
            f"{len(missing)} selected images are not in the index yet (first: {missing[0]}); "
            "continue the walk with index_tar.py --resume"
        )
    return [found[m.image_id] for m in metas]


ClientFactory = Callable[[], RangeClient]


class Pool:
    """Thread pool with one keep-alive ``RangeClient`` per worker thread."""

    def __init__(self, factory: ClientFactory, workers: int) -> None:
        self.factory = factory
        self.workers = workers
        self._local = threading.local()
        self._clients: list[RangeClient] = []
        self._lock = threading.Lock()

    def client(self) -> RangeClient:
        client: RangeClient | None = getattr(self._local, "client", None)
        if client is None:
            client = self.factory()
            self._local.client = client
            with self._lock:
                self._clients.append(client)
        return client

    def map[T, R](self, fn: Callable[[RangeClient, T], R], items: Iterable[T]) -> list[R]:
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as ex:
            return list(ex.map(lambda it: fn(self.client(), it), items))

    def totals(self) -> tuple[int, int, int]:
        with self._lock:
            return (
                sum(c.stats.requests for c in self._clients),
                sum(c.stats.bytes_downloaded for c in self._clients),
                sum(c.stats.retries for c in self._clients),
            )

    def close(self) -> None:
        with self._lock:
            for c in self._clients:
                c.close()


def plan_from_objects(metas: list[ImageMeta], base_path: str, pool: Pool) -> list[PlanItem]:
    def size_of(client: RangeClient, m: ImageMeta) -> PlanItem:
        info = client.head(f"{base_path}/{m.path}")
        if info.status != 200:
            raise SystemExit(f"HEAD {m.path} -> {info.status}")
        return PlanItem(m, info.content_length, etag=info.etag)

    return pool.map(size_of, metas)


# ------------------------------------------------------------------ fetch


def write_atomic(dest: pathlib.Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def already_present(item: PlanItem, out_dir: pathlib.Path) -> bool:
    """A previous run left this original with the planned size (it will be skipped)."""
    dest = out_dir / "original" / item.meta.path
    return dest.is_file() and dest.stat().st_size == item.size


def fetch_one(
    client: RangeClient, item: PlanItem, out_dir: pathlib.Path, source: str, remote_path: str
) -> dict[str, object]:
    dest = out_dir / "original" / item.meta.path
    if already_present(item, out_dir):
        data = dest.read_bytes()
        status = "skipped"
        try:
            check_etag(item, data)
        except RuntimeError:
            # Same size, different content (corrupt or tampered): fetch it again.
            dest.unlink()
            return fetch_one(client, item, out_dir, source, remote_path)
    else:
        if source == "index":
            assert item.data_offset is not None  # noqa: S101 - set by plan_from_index
            data = client.get_range(remote_path, item.data_offset, item.size)
        else:
            data = client.get(f"{remote_path}/{item.meta.path}")
        if len(data) != item.size:
            raise RuntimeError(f"{item.meta.path}: got {len(data)} bytes, planned {item.size}")
        check_etag(item, data)
        write_atomic(dest, data)
        status = "fetched"
    return {
        "image_id": item.meta.image_id,
        "path": item.meta.path,
        "bytes": item.size,
        "width": item.meta.width,
        "height": item.meta.height,
        "sha256": hashlib.sha256(data).hexdigest(),
        "etag": item.etag.strip('"') or None,
        "status": status,
    }


# ------------------------------------------------------------------ CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--items", type=pathlib.Path, required=True)
    ap.add_argument("--images-csv", type=pathlib.Path, default=DEFAULT_IMAGES_CSV)
    ap.add_argument("--source", choices=("objects", "index"), default="objects")
    ap.add_argument("--index-dir", type=pathlib.Path, default=DEFAULT_INDEX)
    ap.add_argument("--tar-url", default=ORIGINAL_TAR_URL)
    ap.add_argument("--objects-url", default=ORIGINAL_PREFIX_URL)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-items", type=int, default=None, help="first N selected ids only")
    ap.add_argument("--budget-gb", type=float, default=20.0)
    ap.add_argument("--allow-over-budget", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="plan (size) only, fetch nothing")
    return ap.parse_args(argv)


def run(args: argparse.Namespace, factory: ClientFactory | None = None) -> dict[str, object]:
    ids = read_selection(args.items)
    if args.max_items is not None:
        ids = ids[: args.max_items]
    metas_by_id = load_images_csv(args.images_csv, set(ids))
    unknown = [i for i in ids if i not in metas_by_id]
    metas = [metas_by_id[i] for i in ids if i in metas_by_id]

    url = args.tar_url if args.source == "index" else args.objects_url
    host, remote_path = split_url(url)
    pool = Pool(factory or (lambda: RangeClient(host)), args.workers)
    t0 = time.monotonic()
    if args.source == "index":
        plan = plan_from_index(metas, args.index_dir)
    else:
        plan = plan_from_objects(metas, remote_path.rstrip("/"), pool)
    plan_s = time.monotonic() - t0
    total = sum(p.size for p in plan)
    present = [p for p in plan if already_present(p, args.out_dir)]
    present_bytes = sum(p.size for p in present)
    report: dict[str, object] = {
        "selected_ids": len(ids),
        "unknown_ids": len(unknown),
        "planned_images": len(plan),
        "planned_bytes": total,
        "planned_gb": round(total / GB, 3),
        "already_present_images": len(present),
        "already_present_bytes": present_bytes,
        "to_download_bytes": total - present_bytes,
        "budget_gb": args.budget_gb,
        "plan_elapsed_s": round(plan_s, 2),
        "source": args.source,
    }
    if total > args.budget_gb * GB and not args.allow_over_budget:
        report["status"] = "over_budget_stop_and_ask"
        pool.close()
        return report
    if args.dry_run:
        report["status"] = "dry_run"
        pool.close()
        return report

    req0, bytes0, _ = pool.totals()
    t1 = time.monotonic()
    rows = pool.map(lambda c, it: fetch_one(c, it, args.out_dir, args.source, remote_path), plan)
    fetch_s = time.monotonic() - t1
    req1, bytes1, retries = pool.totals()
    pool.close()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "manifest.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    fetched = sum(1 for r in rows if r["status"] == "fetched")
    report.update(
        {
            "status": "ok",
            "fetched": fetched,
            "skipped_existing": len(rows) - fetched,
            "fetch_requests": req1 - req0,
            "fetch_bytes_downloaded": bytes1 - bytes0,
            "fetch_elapsed_s": round(fetch_s, 2),
            "fetch_mb_per_s": round((bytes1 - bytes0) / 1e6 / fetch_s, 2) if fetch_s else 0.0,
            "retries": retries,
        }
    )
    return report


def main(argv: list[str] | None = None) -> int:
    report = run(parse_args(argv))
    print(json.dumps(report, indent=2))
    return 3 if report.get("status") == "over_budget_stop_and_ask" else 0


if __name__ == "__main__":
    raise SystemExit(main())
