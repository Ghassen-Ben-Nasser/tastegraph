"""Random access into the (uncompressed) ``abo-images-small.tar`` without extracting it.

A POSIX tar is a sequence of 512-byte headers each followed by the member data, so one pass over
the headers (``tarfile`` seeks past the data; about 5 s for the 398,474 members on an M3 Pro)
gives ``member -> (data offset, size)``. The index is cached under ``<derived>/tarindex/`` keyed
by the archive fingerprint; after that, reading one image is a single ``seek`` + ``read``.
The archive is untrusted input: member names are only used as dictionary keys, never as
filesystem paths, and sizes are bounded.
"""

from __future__ import annotations

import csv
import gzip
import io
import pathlib
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass

from tastegraph_pipeline.cache import file_fingerprint, write_json_atomic

IMAGES_PREFIX = "images/small/"
IMAGES_CSV = "images/metadata/images.csv.gz"
MAX_MEMBER_BYTES = 64 << 20  # refuse absurd members (the CSV is ~6.4 MB, images ~10 KB)


@dataclass(frozen=True)
class Member:
    offset: int
    size: int


@dataclass(frozen=True)
class ImageMeta:
    image_id: str
    width: int
    height: int
    path: str  # relative to images/small/, e.g. "14/14fe8812.jpg"


class TarIndex:
    def __init__(self, tar_path: pathlib.Path, members: dict[str, Member], fingerprint: str):
        self.tar_path = tar_path
        self.members = members
        self.fingerprint = fingerprint

    @classmethod
    def build(cls, tar_path: pathlib.Path, cache_dir: pathlib.Path) -> TarIndex:
        fp = file_fingerprint(tar_path, full=False)
        idx_path = cache_dir / "tarindex" / fp[:16] / "index.tsv"
        members: dict[str, Member] = {}
        if idx_path.is_file():
            with idx_path.open(encoding="utf-8") as fh:
                for line in fh:
                    name, off, size = line.rstrip("\n").split("\t")
                    members[name] = Member(int(off), int(size))
            return cls(tar_path, members, fp)
        with tar_path.open("rb") as raw, tarfile.open(fileobj=raw, mode="r:") as tf:
            for m in tf:
                if m.isfile() and (m.name.startswith(IMAGES_PREFIX) or m.name == IMAGES_CSV):
                    members[m.name] = Member(m.offset_data, m.size)
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = idx_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for name, mem in members.items():
                fh.write(f"{name}\t{mem.offset}\t{mem.size}\n")
        tmp.replace(idx_path)
        write_json_atomic(
            idx_path.parent / "manifest.json",
            {"tar": str(tar_path), "fingerprint": fp, "members_indexed": len(members)},
        )
        return cls(tar_path, members, fp)

    def read(self, name: str) -> bytes:
        mem = self.members[name]
        if mem.size > MAX_MEMBER_BYTES:
            raise ValueError(f"tar member {name!r} too large ({mem.size} B)")
        with self.tar_path.open("rb") as fh:
            fh.seek(mem.offset)
            data = fh.read(mem.size)
        if len(data) != mem.size:
            raise ValueError(f"short read for {name!r}: {len(data)} of {mem.size} B")
        return data

    def read_many(self, names: list[str]) -> Iterator[tuple[str, bytes]]:
        """Read members in archive order (sequential I/O) and yield ``(name, bytes)``."""
        ordered = sorted(names, key=lambda n: self.members[n].offset)
        with self.tar_path.open("rb") as fh:
            for name in ordered:
                mem = self.members[name]
                if mem.size > MAX_MEMBER_BYTES:
                    raise ValueError(f"tar member {name!r} too large ({mem.size} B)")
                fh.seek(mem.offset)
                data = fh.read(mem.size)
                if len(data) != mem.size:
                    # A stale index or a truncated archive: fail here, not as a "broken" image.
                    raise ValueError(f"short read for {name!r}: {len(data)} of {mem.size} B")
                yield name, data

    def image_metadata(self) -> dict[str, ImageMeta]:
        """Parse ``images/metadata/images.csv.gz`` (image_id,height,width,path)."""
        raw = gzip.decompress(self.read(IMAGES_CSV)).decode("utf-8")
        out: dict[str, ImageMeta] = {}
        for row in csv.DictReader(io.StringIO(raw)):
            out[row["image_id"]] = ImageMeta(
                image_id=row["image_id"],
                width=int(row["width"]),
                height=int(row["height"]),
                path=row["path"],
            )
        return out
