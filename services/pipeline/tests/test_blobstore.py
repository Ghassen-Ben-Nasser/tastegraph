from __future__ import annotations

import os
import pathlib
import uuid
from typing import Any

import pytest

from tastegraph_pipeline.blobstore import (
    IMMUTABLE_CACHE_CONTROL,
    MEDIA_DIR_MODE,
    MEDIA_FILE_MODE,
    LocalFSStore,
    S3Store,
    store_from_env,
    validate_key,
)


@pytest.mark.parametrize("bad", ["", "/abs", "a//b", "../x", "a/./b", "a\\b"])
def test_validate_key_rejects(bad: str) -> None:
    with pytest.raises(ValueError, match="invalid"):
        validate_key(bad)


def test_local_store(tmp_path: pathlib.Path) -> None:
    s = LocalFSStore(tmp_path, "http://localhost:8000/media/")
    key = "img/0123456789abcdef/256.webp"
    assert not s.exists(key)
    s.put(key, b"data", "image/webp")
    assert s.exists(key)
    assert (tmp_path / key).read_bytes() == b"data"
    assert s.public_url(key) == "http://localhost:8000/media/img/0123456789abcdef/256.webp"
    s.put(key, b"data2", "image/webp")  # overwrite is atomic and allowed
    assert (tmp_path / key).read_bytes() == b"data2"


def test_local_store_files_are_world_readable(tmp_path: pathlib.Path) -> None:
    """The API serving /media may run as another user (uid 10001 in the api image, reading a
    bind mount on a Linux host), so a put must not leave mkstemp's 0600 mode behind, whatever
    the umask."""
    s = LocalFSStore(tmp_path)
    key = "img/0123456789abcdef/256.avif"
    old_umask = os.umask(0o077)
    try:
        s.put(key, b"data", "image/avif")
    finally:
        os.umask(old_umask)
    assert (tmp_path / key).stat().st_mode & 0o777 == MEDIA_FILE_MODE == 0o644
    # The folders the put created must be traversable by that other user as well.
    for d in (tmp_path / "img", tmp_path / "img/0123456789abcdef"):
        assert d.stat().st_mode & 0o777 == MEDIA_DIR_MODE == 0o755


def test_local_store_creates_a_missing_root_traversable(tmp_path: pathlib.Path) -> None:
    root = tmp_path / "media"
    old_umask = os.umask(0o077)
    try:
        LocalFSStore(root).put("img/ab/1.avif", b"x", "image/avif")
    finally:
        os.umask(old_umask)
    for d in (root, root / "img", root / "img/ab"):
        assert d.stat().st_mode & 0o777 == MEDIA_DIR_MODE


class FakeClientError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class FakeS3:
    """Minimal in-memory stand-in for the boto3 S3 client methods S3Store uses."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict[str, Any]] = {}

    def put_object(
        self, *, Bucket: str, Key: str, Body: bytes, ContentType: str, CacheControl: str
    ) -> None:
        self.objects[(Bucket, Key)] = {
            "Body": Body,
            "ContentType": ContentType,
            "CacheControl": CacheControl,
        }

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            from botocore.exceptions import ClientError

            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {}


def test_s3_store_with_fake_client() -> None:
    fake = FakeS3()
    s = S3Store(fake, "bucket", "http://minio:9000/bucket/")
    key = "img/0123456789abcdef/256.avif"
    assert not s.exists(key)
    s.put(key, b"x", "image/avif")
    assert s.exists(key)
    obj = fake.objects[("bucket", key)]
    assert obj["ContentType"] == "image/avif"
    assert obj["CacheControl"] == IMMUTABLE_CACHE_CONTROL
    assert s.public_url(key) == f"http://minio:9000/bucket/{key}"


def test_store_from_env(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TASTEGRAPH_MEDIA_BACKEND", "local")
    monkeypatch.delenv("TASTEGRAPH_MEDIA_BASE_URL", raising=False)
    s = store_from_env(tmp_path)
    assert isinstance(s, LocalFSStore)
    assert s.public_url("img/a/1.webp") == "http://localhost:8000/media/img/a/1.webp"
    monkeypatch.setenv("TASTEGRAPH_MEDIA_BACKEND", "ftp")
    with pytest.raises(ValueError, match="local"):
        store_from_env(tmp_path)


S3_ENDPOINT = os.environ.get("TG_TEST_S3_ENDPOINT")


@pytest.mark.integration
@pytest.mark.skipif(
    not S3_ENDPOINT, reason="set TG_TEST_S3_ENDPOINT (MinIO, e.g. http://localhost:59000)"
)
def test_s3_store_against_minio() -> None:
    import urllib.request

    bucket = f"tg-test-{uuid.uuid4().hex[:8]}"
    s = S3Store.from_config(
        endpoint_url=S3_ENDPOINT,
        bucket=bucket,
        access_key_id=os.environ.get("TG_TEST_S3_KEY", "tastegraph"),
        secret_access_key=os.environ.get("TG_TEST_S3_SECRET", "tastegraph-dev-secret"),
    )
    s.ensure_bucket()
    s.ensure_bucket()  # idempotent
    key = "img/0123456789abcdef/256.webp"
    assert not s.exists(key)
    s.put(key, b"RIFFxxxxWEBP", "image/webp")
    assert s.exists(key)
    with urllib.request.urlopen(s.public_url(key), timeout=5) as resp:  # anonymous read
        assert resp.read() == b"RIFFxxxxWEBP"
        assert resp.headers["Cache-Control"] == IMMUTABLE_CACHE_CONTROL
        assert resp.headers["Content-Type"] == "image/webp"
    s.client.put_object(Bucket=bucket, Key="private/x", Body=b"x")
    with pytest.raises(urllib.error.HTTPError):  # only img/ is public
        urllib.request.urlopen(s.public_url("private/x"), timeout=5)
