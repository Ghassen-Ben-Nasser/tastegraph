from __future__ import annotations

import pathlib

from tastegraph_pipeline import ingest
from tastegraph_pipeline.cache import file_fingerprint, latest, stage_dir, stage_key


def test_stage_key_is_stable_and_sensitive() -> None:
    k1 = stage_key("s", "v1", {"a": 1, "b": [1, 2]}, {"up": "x"})
    k2 = stage_key("s", "v1", {"b": [1, 2], "a": 1}, {"up": "x"})
    assert k1 == k2
    assert k1 != stage_key("s", "v1", {"a": 2, "b": [1, 2]}, {"up": "x"})
    assert k1 != stage_key("s", "v2", {"a": 1, "b": [1, 2]}, {"up": "x"})
    assert k1 != stage_key("s", "v1", {"a": 1, "b": [1, 2]}, {"up": "y"})


def test_stage_dir_lifecycle(tmp_path: pathlib.Path) -> None:
    sd = stage_dir(tmp_path, "demo", "ab" * 32)
    assert not sd.complete
    assert latest(tmp_path, "demo") is None
    sd.prepare()
    (sd.path / "partial").write_text("x")
    sd.prepare()  # a re-run wipes partial output
    assert not (sd.path / "partial").exists()
    sd.finish({"n": 3})
    assert sd.complete
    assert sd.manifest()["n"] == 3
    got = latest(tmp_path, "demo")
    assert got is not None
    assert got.key == sd.key


def test_file_fingerprint_partial(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "f.bin"
    p.write_bytes(b"a" * (3 << 20))
    assert file_fingerprint(p, full=False) != file_fingerprint(p, full=True)
    assert file_fingerprint(p, full=False) == file_fingerprint(p, full=False)


def test_code_version_includes_source_digest() -> None:
    assert ingest.CODE_VERSION.startswith(ingest.CODE_VERSION_BASE + "+")
    assert len(ingest.CODE_VERSION.split("+")[1]) == 12
