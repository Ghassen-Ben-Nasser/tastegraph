"""Pure tar-header parsing and a resumable header walk over a random-access byte source.

A POSIX/GNU tar archive is a sequence of 512-byte headers, each followed by the member's
data padded to a 512-byte boundary, terminated by two zero blocks. Walking the headers only
(``read(offset, 512)`` per member, then jumping over the data) yields an index
``{member path -> (data offset, size)}`` without reading any member data.

Supported header kinds:

* ustar / GNU regular headers, including the ustar ``prefix`` field and GNU base-256 sizes;
* GNU long-name (``L``) and long-link (``K``) pseudo-members, whose data is the real name of
  the next member;
* PAX extended headers (``x``: next member only; ``g``: global), whose ``path`` and ``size``
  records override the next member's header fields.

This module is standard-library only and has no I/O of its own: the walk takes a
``read(offset, length) -> bytes`` callable, so it is tested against in-memory archives.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
from collections.abc import Callable, Iterator

BLOCK = 512
EXTENDED_TYPES = frozenset({"L", "K", "x", "g"})


class TarFormatError(ValueError):
    """The bytes at an offset are not a valid tar header."""


@dataclasses.dataclass(frozen=True)
class RawHeader:
    name: str
    size: int
    typeflag: str


@dataclasses.dataclass(frozen=True)
class Member:
    """One real (non-extended) archive member."""

    name: str
    header_offset: int
    data_offset: int
    size: int
    typeflag: str

    def to_json(self) -> str:
        return json.dumps(
            {
                "name": self.name,
                "header_offset": self.header_offset,
                "data_offset": self.data_offset,
                "size": self.size,
                "type": self.typeflag,
            },
            separators=(",", ":"),
        )

    @staticmethod
    def from_json(line: str) -> Member:
        d = json.loads(line)
        return Member(
            name=str(d["name"]),
            header_offset=int(d["header_offset"]),
            data_offset=int(d["data_offset"]),
            size=int(d["size"]),
            typeflag=str(d["type"]),
        )


def padded(size: int) -> int:
    """Size rounded up to the next 512-byte boundary."""
    return (size + BLOCK - 1) // BLOCK * BLOCK


def _cstr(field: bytes) -> str:
    return field.split(b"\0", 1)[0].decode("utf-8", errors="surrogateescape")


def parse_number(field: bytes) -> int:
    """Octal ASCII number, or GNU base-256 (high bit of the first byte set)."""
    if field and field[0] & 0x80:
        value = field[0] & 0x7F
        for b in field[1:]:
            value = (value << 8) | b
        return value
    text = field.split(b"\0", 1)[0].strip(b" \0").decode("ascii", errors="strict")
    if not text:
        return 0
    try:
        return int(text, 8)
    except ValueError as exc:
        raise TarFormatError(f"bad numeric field {field!r}") from exc


def is_zero_block(block: bytes) -> bool:
    return len(block) == BLOCK and not any(block)


def parse_header(block: bytes) -> RawHeader:
    """Parse one 512-byte header block (checksum-verified)."""
    if len(block) != BLOCK:
        raise TarFormatError(f"short header: {len(block)} bytes")
    stored = parse_number(block[148:156])
    computed = sum(block[:148]) + 8 * 0x20 + sum(block[156:])
    if stored != computed:
        raise TarFormatError(f"checksum mismatch: stored {stored}, computed {computed}")
    name = _cstr(block[0:100])
    magic = block[257:263]
    if magic.startswith(b"ustar"):
        prefix = _cstr(block[345:500])
        # GNU format ("ustar  \0") uses bytes 345+ for atime/ctime, not a prefix.
        if magic == b"ustar\x00" and prefix:
            name = f"{prefix}/{name}"
    typeflag = chr(block[156]) if block[156] else "0"
    return RawHeader(name=name, size=parse_number(block[124:136]), typeflag=typeflag)


def parse_pax(data: bytes) -> dict[str, str]:
    """Parse PAX records ``"<len> <key>=<value>\\n"``."""
    out: dict[str, str] = {}
    pos = 0
    while pos < len(data):
        if data[pos] == 0:
            break
        sp = data.index(b" ", pos)
        length = int(data[pos:sp])
        if length <= 0:
            raise TarFormatError("bad PAX record length")
        record = data[sp + 1 : pos + length]
        key, _, value = record.rstrip(b"\n").partition(b"=")
        out[key.decode("utf-8")] = value.decode("utf-8", errors="surrogateescape")
        pos += length
    return out


ReadFn = Callable[[int, int], bytes]


def walk(read: ReadFn, start: int = 0, max_members: int | None = None) -> Iterator[Member]:
    """Yield real members from ``start`` (which must be a real header offset, not inside an
    extended-header sequence). Stops at the end-of-archive marker, EOF or ``max_members``."""
    offset = start
    count = 0
    pending_name: str | None = None
    pending_pax: dict[str, str] = {}
    global_pax: dict[str, str] = {}
    first_ext_offset: int | None = None
    while max_members is None or count < max_members:
        block = read(offset, BLOCK)
        if len(block) < BLOCK or is_zero_block(block):
            return
        hdr = parse_header(block)
        data_offset = offset + BLOCK
        if hdr.typeflag in EXTENDED_TYPES:
            if first_ext_offset is None:
                first_ext_offset = offset
            data = read(data_offset, hdr.size) if hdr.size else b""
            if hdr.typeflag == "L":
                pending_name = _cstr(data)
            elif hdr.typeflag == "x":
                pending_pax.update(parse_pax(data))
            elif hdr.typeflag == "g":
                global_pax.update(parse_pax(data))
            offset = data_offset + padded(hdr.size)
            continue
        merged = {**global_pax, **pending_pax}
        name = merged.get("path") or pending_name or hdr.name
        size = int(merged["size"]) if "size" in merged else hdr.size
        yielded = Member(
            name=name,
            header_offset=first_ext_offset if first_ext_offset is not None else offset,
            data_offset=data_offset,
            size=size,
            typeflag=hdr.typeflag,
        )
        yield yielded
        count += 1
        pending_name = None
        pending_pax = {}
        first_ext_offset = None
        offset = next_offset(yielded)


# Links, devices, directories and FIFOs carry no data blocks even if a size is recorded.
NO_DATA_TYPES = frozenset({"1", "2", "3", "4", "5", "6"})


def next_offset(member: Member) -> int:
    """Offset of the header that follows ``member``."""
    data_len = 0 if member.typeflag in NO_DATA_TYPES else member.size
    return member.data_offset + padded(data_len)


# ------------------------------------------------------------------ persistence


@dataclasses.dataclass
class Checkpoint:
    url: str
    etag: str
    content_length: int
    next_offset: int = 0
    members: int = 0
    requests: int = 0
    bytes_downloaded: int = 0
    elapsed_s: float = 0.0
    done: bool = False

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


class IndexStore:
    """Append-only ``members.jsonl`` plus an atomically replaced ``checkpoint.json``.

    The checkpoint is the source of truth: on load, any member lines beyond
    ``checkpoint.members`` (written after the last checkpoint, before a crash) are truncated.
    """

    def __init__(self, directory: pathlib.Path) -> None:
        self.dir = directory
        self.members_path = directory / "members.jsonl"
        self.checkpoint_path = directory / "checkpoint.json"

    def load(self) -> Checkpoint | None:
        if not self.checkpoint_path.exists():
            return None
        d = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
        cp = Checkpoint(**d)
        self._truncate_members(cp.members)
        return cp

    def _truncate_members(self, keep: int) -> None:
        if not self.members_path.exists():
            if keep:
                raise RuntimeError("checkpoint lists members but members.jsonl is missing")
            return
        pos = 0
        with self.members_path.open("rb") as fh:
            for _ in range(keep):
                line = fh.readline()
                if not line.endswith(b"\n"):
                    raise RuntimeError("members.jsonl is shorter than the checkpoint")
                pos += len(line)
        with self.members_path.open("r+b") as fh:
            fh.truncate(pos)

    def reset(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        for p in (self.members_path, self.checkpoint_path):
            if p.exists():
                p.unlink()

    def append(self, members: list[Member]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with self.members_path.open("a", encoding="utf-8") as fh:
            for m in members:
                fh.write(m.to_json() + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def save(self, cp: Checkpoint) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.checkpoint_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cp.to_dict(), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.checkpoint_path)

    def iter_members(self) -> Iterator[Member]:
        if not self.members_path.exists():
            return
        with self.members_path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield Member.from_json(line)
