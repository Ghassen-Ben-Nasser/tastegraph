"""Phase 3 performance fixes (docs/perf.md): response compression and media caching.

Lighthouse on `/evaluation` found the 2.2 MB eval report served uncompressed (LCP 2.2 s,
"enable text compression"); session JSON (Lab 78 KB, recommendations 12 KB) was uncompressed
too. The report is now gzipped once per file version, and other JSON bodies >= 1 KB go through
Starlette's GZipMiddleware. Images and small bodies are left alone.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from tastegraph_api import routes
from tastegraph_api.main import GZIP_MIN_BYTES, MEDIA_CACHE_CONTROL

pytestmark = pytest.mark.anyio


def _raw_client(api: Any) -> httpx.AsyncClient:
    """A client on the same app that does not decode Content-Encoding (raw wire bytes)."""
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://testserver"
    )


async def test_eval_report_is_gzipped_once_and_matches_the_file(
    make_client: Any, tmp_path: Path
) -> None:
    path = tmp_path / "report.json"
    report = {"schema_version": 1, "strategies": {f"s{i}": {"x": [i] * 50} for i in range(200)}}
    path.write_text(json.dumps(report))
    api = await make_client(eval_report_path=path)

    async with _raw_client(api) as raw:
        gz = await raw.get("/v1/eval/report", headers={"Accept-Encoding": "gzip"})
        plain = await raw.get("/v1/eval/report", headers={"Accept-Encoding": "identity"})
    assert gz.status_code == plain.status_code == 200
    assert gz.headers["content-encoding"] == "gzip"
    assert "accept-encoding" in gz.headers["vary"].lower()
    # httpx decodes transparently, so compare the decoded body and check it really shrank.
    assert json.loads(gz.content) == report
    assert int(gz.headers["content-length"]) < len(path.read_bytes()) / 5
    assert "content-encoding" not in plain.headers
    assert plain.content == path.read_bytes()
    # Review RV3-07: a strong validator differs per encoding (RFC 9110 8.8.3), and each
    # variant answers 304 with its own tag.
    assert gz.headers["etag"] == routes.gzip_etag(plain.headers["etag"])
    assert gz.headers["etag"] != plain.headers["etag"]
    async with _raw_client(api) as raw:
        for enc, tag in (("gzip", gz.headers["etag"]), ("identity", plain.headers["etag"])):
            nm = await raw.get(
                "/v1/eval/report", headers={"Accept-Encoding": enc, "If-None-Match": tag}
            )
            assert nm.status_code == 304
            assert nm.headers["etag"] == tag
    # Compressed once at load (not per request by the middleware): the cached entry holds it.
    cached = routes._REPORT_CACHE[path]
    assert gzip.decompress(cached.gzip_body) == path.read_bytes()
    async with (
        _raw_client(api) as raw,
        raw.stream("GET", "/v1/eval/report", headers={"Accept-Encoding": "gzip"}) as stream,
    ):
        wire = b"".join([chunk async for chunk in stream.aiter_raw()])
    assert wire == cached.gzip_body


async def test_large_json_is_gzipped_by_the_middleware(api: Any) -> None:
    async with _raw_client(api) as raw:
        resp = await raw.get("/openapi.json", headers={"Accept-Encoding": "gzip"})
        plain = await raw.get("/openapi.json", headers={"Accept-Encoding": "identity"})
    assert resp.status_code == 200
    assert len(plain.content) >= GZIP_MIN_BYTES
    assert resp.headers["content-encoding"] == "gzip"
    assert json.loads(resp.content) == json.loads(plain.content)
    assert "content-encoding" not in plain.headers


async def test_session_json_is_gzipped(api: Any) -> None:
    sid, auth = await api.new_session()
    async with _raw_client(api) as raw:
        resp = await raw.get(
            f"/v1/sessions/{sid}/recommendations?n=24",
            headers={**auth, "Accept-Encoding": "gzip"},
        )
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-encoding"] == "gzip"
    assert len(resp.json()["items"]) > 0


async def test_small_bodies_and_images_are_not_gzipped(make_client: Any, tmp_path: Path) -> None:
    media = tmp_path / "m"
    (media / "img").mkdir(parents=True)
    (media / "img" / "a.webp").write_bytes(b"RIFF" + b"\0" * 4000)
    api = await make_client(media_root=media)
    async with _raw_client(api) as raw:
        health = await raw.get("/v1/health", headers={"Accept-Encoding": "gzip"})
        image = await raw.get("/media/img/a.webp", headers={"Accept-Encoding": "gzip"})
    assert health.status_code == 200
    assert "content-encoding" not in health.headers
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/webp"
    assert "content-encoding" not in image.headers


async def test_media_is_served_immutable(make_client: Any, tmp_path: Path) -> None:
    """ADR-0008: content-addressed media get the same Cache-Control as the S3 objects."""
    media = tmp_path / "m"
    (media / "img" / "abc").mkdir(parents=True)
    (media / "img" / "abc" / "256.avif").write_bytes(b"\0" * 64)
    api = await make_client(media_root=media)
    ok = await api.http.get("/media/img/abc/256.avif")
    assert ok.status_code == 200
    assert ok.headers["cache-control"] == MEDIA_CACHE_CONTROL
    assert "immutable" in MEDIA_CACHE_CONTROL
    revalidated = await api.http.get(
        "/media/img/abc/256.avif", headers={"If-None-Match": ok.headers["etag"]}
    )
    assert revalidated.status_code == 304
    missing = await api.http.get("/media/img/abc/512.avif")
    assert missing.status_code == 404
    assert "immutable" not in missing.headers.get("cache-control", "")


async def test_gzip_q0_is_a_refusal(make_client: Any, tmp_path: Path) -> None:
    """Review RV3-07: ``gzip;q=0`` gets identity, for the report and the middleware alike."""
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"schema_version": 1, "x": list(range(2000))}))
    api = await make_client(eval_report_path=path)
    async with _raw_client(api) as raw:
        for header in ("gzip;q=0", "gzip; q=0.0, identity", "*;q=1, gzip;q=0"):
            report = await raw.get("/v1/eval/report", headers={"Accept-Encoding": header})
            assert "content-encoding" not in report.headers, header
            assert report.content == path.read_bytes()
            spec = await raw.get("/openapi.json", headers={"Accept-Encoding": header})
            assert "content-encoding" not in spec.headers, header
        for header in ("gzip;q=0.5", "*", "deflate, x-gzip"):
            report = await raw.get("/v1/eval/report", headers={"Accept-Encoding": header})
            assert report.headers.get("content-encoding") == "gzip", header


def test_accepts_gzip_parsing() -> None:
    assert routes.accepts_gzip("gzip, deflate, br")
    assert routes.accepts_gzip("GZIP;Q=1")
    assert not routes.accepts_gzip(None)
    assert not routes.accepts_gzip("")
    assert not routes.accepts_gzip("identity")
    assert not routes.accepts_gzip("gzip;q=0")
    assert not routes.accepts_gzip("gzip;q=bad")
    assert not routes.accepts_gzip("*;q=0")
    assert routes.accepts_gzip("br, *;q=0.1")
    assert not routes.accepts_gzip("*;q=1, gzip;q=0")
