"""Tests for the originals probe: tar header walk, resumable index, selective fetch.

All tests are offline: archives are built in memory with ``tarfile`` and served through a
fake ``RangeClient`` that implements HEAD / GET / ranged GET over a bytes buffer.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import pathlib
import sys
import tarfile

import pytest

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import abo_http  # noqa: E402
import fetch_selected  # noqa: E402
import index_tar  # noqa: E402
import tarwalk  # noqa: E402

# ------------------------------------------------------------------ fixtures


def make_tar(members: list[tuple[str, bytes]], fmt: int = tarfile.GNU_FORMAT) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=fmt) as tf:
        dirs: set[str] = set()
        for name, data in members:
            parent = name.rsplit("/", 1)[0] if "/" in name else ""
            if parent and parent not in dirs:
                dirs.add(parent)
                d = tarfile.TarInfo(parent)
                d.type = tarfile.DIRTYPE
                tf.addfile(d)
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def reader(blob: bytes) -> tarwalk.ReadFn:
    def read(offset: int, length: int) -> bytes:
        return blob[offset : offset + length]

    return read


def expected(blob: bytes) -> list[tuple[str, int, int]]:
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:") as tf:
        return [(m.name, m.offset_data, m.size) for m in tf.getmembers()]


def walked(blob: bytes, **kw: int) -> list[tuple[str, int, int]]:
    # tarfile strips the trailing "/" that directory entries carry in the raw header.
    return [(m.name.rstrip("/"), m.data_offset, m.size) for m in tarwalk.walk(reader(blob), **kw)]


class FakeClient(abo_http.RangeClient):
    """Serves ``objects`` (path -> bytes) without any network I/O."""

    def __init__(self, objects: dict[str, bytes], etag: str = '"e1"') -> None:
        super().__init__("example.invalid")
        self.objects = objects
        self.etag = etag
        self.fail_after: int | None = None

    def _request(
        self, method: str, path: str, headers: dict[str, str]
    ) -> tuple[int, dict[str, str], bytes]:
        if self.fail_after is not None and self.stats.requests >= self.fail_after:
            raise RuntimeError("simulated network failure")
        self.stats.requests += 1
        data = self.objects.get(path)
        if data is None:
            return 404, {}, b""
        h = {"content-length": str(len(data)), "etag": self.etag, "accept-ranges": "bytes"}
        if method == "HEAD":
            return 200, h, b""
        rng = headers.get("Range")
        if rng:
            start_s, end_s = rng.removeprefix("bytes=").split("-")
            start, end = int(start_s), int(end_s)
            if start >= len(data):
                return 416, h, b""
            body = data[start : end + 1]
            self.stats.bytes_downloaded += len(body)
            h["content-range"] = f"bytes {start}-{start + len(body) - 1}/{len(data)}"
            return 206, h, body
        self.stats.bytes_downloaded += len(data)
        return 200, h, data


# ------------------------------------------------------------------ tarwalk


@pytest.mark.parametrize("fmt", [tarfile.GNU_FORMAT, tarfile.PAX_FORMAT, tarfile.USTAR_FORMAT])
def test_walk_matches_tarfile(fmt: int) -> None:
    members = [(f"images/original/{i:02x}/{i:08x}.jpg", bytes([i]) * (i * 397)) for i in range(20)]
    blob = make_tar(members, fmt)
    assert walked(blob) == expected(blob)


@pytest.mark.parametrize("fmt", [tarfile.GNU_FORMAT, tarfile.PAX_FORMAT])
def test_walk_long_names(fmt: int) -> None:
    long_name = "images/" + "x" * 150 + "/deep/" + "y" * 120 + ".jpg"
    blob = make_tar([("short.txt", b"abc"), (long_name, b"z" * 1000), ("after.bin", b"q")], fmt)
    assert walked(blob) == expected(blob)
    got = {m.name: m for m in tarwalk.walk(reader(blob))}
    assert {"short.txt", long_name, "after.bin"} <= set(got)
    m = got[long_name]
    assert blob[m.data_offset : m.data_offset + m.size] == b"z" * 1000
    # header_offset points at the first extended header of the sequence
    assert m.header_offset < m.data_offset - 512


def test_walk_max_members_and_resume_offset() -> None:
    blob = make_tar([(f"f{i}.bin", b"a" * (i * 700)) for i in range(10)])
    first = list(tarwalk.walk(reader(blob), max_members=4))
    rest = list(tarwalk.walk(reader(blob), start=tarwalk.next_offset(first[-1])))
    assert [m.name for m in first + rest] == [n for n, _, _ in expected(blob)]


def test_parse_header_rejects_bad_checksum() -> None:
    blob = bytearray(make_tar([("a.txt", b"hello")]))
    blob[0] ^= 0xFF
    with pytest.raises(tarwalk.TarFormatError):
        tarwalk.parse_header(bytes(blob[:512]))
    with pytest.raises(tarwalk.TarFormatError):
        tarwalk.parse_header(b"\0" * 100)


def test_parse_number_octal_and_base256() -> None:
    assert tarwalk.parse_number(b"00000001750\0") == 0o1750
    assert tarwalk.parse_number(b"\0" * 12) == 0
    big = 10**11
    field = bytes([0x80]) + big.to_bytes(11, "big")
    assert tarwalk.parse_number(field) == big
    with pytest.raises(tarwalk.TarFormatError):
        tarwalk.parse_number(b"12x45\0")


def test_parse_pax_records() -> None:
    rec = b"29 path=images/a/b/c/d/e.jpg\n" + b"11 size=42\n"
    assert tarwalk.parse_pax(rec) == {"path": "images/a/b/c/d/e.jpg", "size": "42"}
    with pytest.raises(tarwalk.TarFormatError):
        tarwalk.parse_pax(b"0 x=y\n")


def test_padded_and_zero_block() -> None:
    assert [tarwalk.padded(n) for n in (0, 1, 512, 513)] == [0, 512, 512, 1024]
    assert tarwalk.is_zero_block(b"\0" * 512)
    assert not tarwalk.is_zero_block(b"\0" * 511)


def test_index_store_truncates_lines_after_checkpoint(tmp_path: pathlib.Path) -> None:
    store = tarwalk.IndexStore(tmp_path)
    store.reset()
    ms = [tarwalk.Member(f"m{i}", i * 1024, i * 1024 + 512, 10, "0") for i in range(5)]
    store.append(ms[:3])
    store.save(tarwalk.Checkpoint(url="u", etag="e", content_length=1, members=3))
    store.append(ms[3:])  # written after the checkpoint, then "crash"
    cp = store.load()
    assert cp is not None
    assert cp.members == 3
    assert [m.name for m in store.iter_members()] == ["m0", "m1", "m2"]


# ------------------------------------------------------------------ index_tar CLI


def _index_args(out: pathlib.Path, **kw: object) -> argparse.Namespace:
    argv = ["--url", "https://example.invalid/a.tar", "--out-dir", str(out)]
    ns = index_tar.parse_args(argv)
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def test_index_tar_resumable(tmp_path: pathlib.Path) -> None:
    blob = make_tar(
        [(f"images/original/0{i % 3}/{i:08x}.jpg", b"x" * (i * 900)) for i in range(30)]
    )
    out = tmp_path / "idx"
    client = FakeClient({"/a.tar": blob})
    r1 = index_tar.run(_index_args(out, max_members=10, checkpoint_every=4), client)
    assert r1["status"] == "partial"
    assert r1["total_members_indexed"] == 10
    assert r1["run_bytes_downloaded"] == 10 * 512

    with pytest.raises(SystemExit, match="--resume"):
        index_tar.run(_index_args(out, max_members=5), FakeClient({"/a.tar": blob}))

    r2 = index_tar.run(
        _index_args(out, resume=True, max_members=None, expected_members=40),
        FakeClient({"/a.tar": blob}),
    )
    assert r2["status"] == "done"
    got = [
        (m.name.rstrip("/"), m.data_offset, m.size) for m in tarwalk.IndexStore(out).iter_members()
    ]
    assert got == expected(blob)
    assert "projected_full_walk_s" in r2
    r3 = index_tar.run(_index_args(out, resume=True), FakeClient({"/a.tar": blob}))
    assert r3["status"] == "already_done"


def test_index_tar_refuses_changed_archive(tmp_path: pathlib.Path) -> None:
    blob = make_tar([("a", b"1"), ("b", b"2"), ("c", b"3")])
    out = tmp_path / "idx"
    index_tar.run(_index_args(out, max_members=1), FakeClient({"/a.tar": blob}))
    with pytest.raises(SystemExit, match="changed"):
        index_tar.run(_index_args(out, resume=True), FakeClient({"/a.tar": blob}, etag='"e2"'))
    r = index_tar.run(_index_args(out, force=True), FakeClient({"/a.tar": blob}, etag='"e2"'))
    assert r["status"] == "done"
    assert r["total_members_indexed"] == 3


def test_index_tar_crash_then_resume(tmp_path: pathlib.Path) -> None:
    blob = make_tar([(f"f{i}", b"y" * 600) for i in range(12)])
    out = tmp_path / "idx"
    client = FakeClient({"/a.tar": blob})
    client.fail_after = 8  # 1 HEAD + 7 header reads, then the "network" dies
    with pytest.raises(RuntimeError):
        index_tar.run(_index_args(out, checkpoint_every=3), client)
    r = index_tar.run(_index_args(out, resume=True), FakeClient({"/a.tar": blob}))
    assert r["status"] == "done"
    names = [m.name for m in tarwalk.IndexStore(out).iter_members()]
    assert names == [n for n, _, _ in expected(blob)]


# ------------------------------------------------------------------ fetch_selected


def _images_csv(path: pathlib.Path, rows: list[tuple[str, int, int, str]]) -> None:
    lines = ["image_id,height,width,path"] + [f"{i},{h},{w},{p}" for i, h, w, p in rows]
    path.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode()))


@pytest.fixture
def catalog(tmp_path: pathlib.Path) -> dict[str, object]:
    rows = [
        ("81aaaaaaaaL", 2560, 2000, "0a/0a000001.jpg"),
        ("81bbbbbbbbL", 1000, 1000, "0b/0b000002.jpg"),
        ("81ccccccccL", 500, 400, "0c/0c000003.png"),
    ]
    data = {p: bytes([n + 1]) * (1000 + 777 * n) for n, (_, _, _, p) in enumerate(rows)}
    csv_path = tmp_path / "images.csv.gz"
    _images_csv(csv_path, rows)
    objects = {f"/images/original/{p}": b for p, b in data.items()}
    blob = make_tar([(f"images/original/{p}", b) for p, b in data.items()])
    items = tmp_path / "sel.txt"
    items.write_text("# selection\n81aaaaaaaaL\n81ccccccccL\n81aaaaaaaaL\n", encoding="utf-8")
    return {"csv": csv_path, "objects": objects, "tar": blob, "items": items, "data": data}


def _fetch_args(
    tmp_path: pathlib.Path, catalog: dict[str, object], *extra: str
) -> argparse.Namespace:
    return fetch_selected.parse_args(
        [
            "--items",
            str(catalog["items"]),
            "--images-csv",
            str(catalog["csv"]),
            "--out-dir",
            str(tmp_path / "out"),
            "--index-dir",
            str(tmp_path / "idx"),
            "--objects-url",
            "https://example.invalid/images/original",
            "--tar-url",
            "https://example.invalid/a.tar",
            "--workers",
            "2",
            *extra,
        ]
    )


def test_fetch_objects_then_resume(tmp_path: pathlib.Path, catalog: dict[str, object]) -> None:
    objects = catalog["objects"]
    assert isinstance(objects, dict)
    r = fetch_selected.run(_fetch_args(tmp_path, catalog), lambda: FakeClient(objects))
    assert r["status"] == "ok"
    assert r["fetched"] == 2
    assert r["selected_ids"] == 2
    data = catalog["data"]
    assert isinstance(data, dict)
    for p in ("0a/0a000001.jpg", "0c/0c000003.png"):
        assert (tmp_path / "out" / "original" / p).read_bytes() == data[p]
    manifest = [
        json.loads(x) for x in (tmp_path / "out" / "manifest.jsonl").read_text().splitlines()
    ]
    assert {m["width"] for m in manifest} == {2000, 400}
    r2 = fetch_selected.run(_fetch_args(tmp_path, catalog), lambda: FakeClient(objects))
    assert r2["fetched"] == 0
    assert r2["skipped_existing"] == 2


def test_fetch_from_index(tmp_path: pathlib.Path, catalog: dict[str, object]) -> None:
    tar = catalog["tar"]
    assert isinstance(tar, bytes)
    index_tar.run(_index_args(tmp_path / "idx"), FakeClient({"/a.tar": tar}))
    args = _fetch_args(tmp_path, catalog, "--source", "index")
    r = fetch_selected.run(args, lambda: FakeClient({"/a.tar": tar}))
    assert r["status"] == "ok"
    assert r["fetched"] == 2
    data = catalog["data"]
    assert isinstance(data, dict)
    assert (tmp_path / "out" / "original" / "0a/0a000001.jpg").read_bytes() == data[
        "0a/0a000001.jpg"
    ]


def test_fetch_index_missing_members(tmp_path: pathlib.Path, catalog: dict[str, object]) -> None:
    tar = catalog["tar"]
    assert isinstance(tar, bytes)
    index_tar.run(_index_args(tmp_path / "idx", max_members=1), FakeClient({"/a.tar": tar}))
    with pytest.raises(SystemExit, match="not in the index"):
        fetch_selected.run(_fetch_args(tmp_path, catalog, "--source", "index"))


def test_fetch_budget_stop_and_dry_run(tmp_path: pathlib.Path, catalog: dict[str, object]) -> None:
    objects = catalog["objects"]
    assert isinstance(objects, dict)
    r = fetch_selected.run(
        _fetch_args(tmp_path, catalog, "--budget-gb", "0.000001"), lambda: FakeClient(objects)
    )
    assert r["status"] == "over_budget_stop_and_ask"
    assert not (tmp_path / "out").exists()
    r2 = fetch_selected.run(
        _fetch_args(tmp_path, catalog, "--dry-run"), lambda: FakeClient(objects)
    )
    assert r2["status"] == "dry_run"
    assert r2["planned_bytes"] == 1000 + 1000 + 2 * 777


def test_read_selection_formats(tmp_path: pathlib.Path) -> None:
    j = tmp_path / "a.jsonl"
    j.write_text('{"main_image_id": "81aaaaaaaaL"}\n{"image_id": "71bbbbbbbbL"}\n\n')
    c = tmp_path / "a.csv"
    c.write_text("item_id,main_image_id\nB1,81aaaaaaaaL\nB2,81aaaaaaaaL\n")
    assert fetch_selected.read_selection(j) == ["81aaaaaaaaL", "71bbbbbbbbL"]
    assert fetch_selected.read_selection(c) == ["81aaaaaaaaL"]
    bad = tmp_path / "bad.txt"
    bad.write_text("../../etc/passwd\n")
    with pytest.raises(ValueError, match="invalid image id"):
        fetch_selected.read_selection(bad)


def test_images_csv_rejects_path_traversal(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "i.csv.gz"
    _images_csv(p, [("81aaaaaaaaL", 1, 1, "../evil.jpg")])
    with pytest.raises(ValueError, match="unexpected image path"):
        fetch_selected.load_images_csv(p)


def test_split_url_https_only() -> None:
    assert abo_http.split_url("https://h.example/a/b?x=1") == ("h.example", "/a/b?x=1")
    assert abo_http.split_url("https://h.example:8443") == ("h.example:8443", "/")
    with pytest.raises(ValueError, match="https"):
        abo_http.split_url("http://h.example/a")


def test_range_client_rejects_non_206() -> None:
    client = FakeClient({"/x": b"abc"})
    assert client.get_range("/x", 1, 2) == b"bc"
    assert client.get_range("/x", 10, 2) == b""
    assert client.get_range("/x", 0, 0) == b""
    with pytest.raises(abo_http.HttpError):
        client.get_range("/missing", 0, 2)
    with pytest.raises(abo_http.HttpError):
        client.get("/missing")
