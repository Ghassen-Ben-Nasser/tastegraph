"""Write-once media store (ADR-0008): ``put`` / ``exists`` / ``public_url``.

* :class:`LocalFSStore` writes ``<root>/<key>`` (default ``data/media``), served by the API at
  ``/media`` (base URL ``http://localhost:8000/media``).
* :class:`S3Store` talks plain S3 (MinIO in compose, R2/S3 in prod), so the backends differ by
  configuration only. :meth:`S3Store.ensure_bucket` creates the bucket and an anonymous
  read-only policy on the ``img/`` prefix (needed for MinIO; harmless elsewhere).

Selected by :func:`store_from_env` from ``TASTEGRAPH_MEDIA_BACKEND`` (``local`` | ``s3``),
``TASTEGRAPH_MEDIA_BASE_URL`` and ``TASTEGRAPH_S3_*``.
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import tempfile
from typing import Any, Protocol

IMMUTABLE_CACHE_CONTROL = "public, max-age=31536000, immutable"
PUBLIC_PREFIX = "img/"
# World-readable, like the public-read S3 objects: whoever serves /media must be able to read it.
MEDIA_FILE_MODE = 0o644
MEDIA_DIR_MODE = 0o755


class BlobStore(Protocol):
    def put(
        self, key: str, data: bytes, content_type: str, cache_control: str = IMMUTABLE_CACHE_CONTROL
    ) -> None: ...
    def exists(self, key: str) -> bool: ...
    def public_url(self, key: str) -> str: ...


def validate_key(key: str) -> str:
    """Keys are relative, slash-separated, without ``..`` / empty segments."""
    parts = key.split("/")
    if not key or key.startswith("/") or any(p in ("", ".", "..") for p in parts) or "\\" in key:
        raise ValueError(f"invalid blob key {key!r}")
    return key


class LocalFSStore:
    def __init__(self, root: pathlib.Path, base_url: str = "http://localhost:8000/media"):
        self.root = pathlib.Path(root)
        self.base_url = base_url.rstrip("/")

    def _path(self, key: str) -> pathlib.Path:
        return self.root / validate_key(key)

    def put(
        self, key: str, data: bytes, content_type: str, cache_control: str = IMMUTABLE_CACHE_CONTROL
    ) -> None:
        dest = self._path(key)
        # mkdir honours the umask (0700 under 077), and the API must traverse these folders too.
        created = [d for d in (dest.parent, *dest.parent.parents) if not d.exists()]
        dest.parent.mkdir(parents=True, exist_ok=True)
        for d in created:
            with contextlib.suppress(PermissionError):  # made meanwhile by another user
                os.chmod(d, MEDIA_DIR_MODE)
        fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".tmp-")
        # mkstemp creates the file 0600. The media is public (served at /media, public-read on
        # S3), and the API that serves it may run as another user: the api image runs as uid
        # 10001, so on a Linux host a bind-mounted 0600 file owned by the seeding user is
        # unreadable (PermissionError -> 500 -> every <img> falls back to "Image unavailable").
        os.fchmod(fd, MEDIA_FILE_MODE)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, dest)

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def public_url(self, key: str) -> str:
        return f"{self.base_url}/{validate_key(key)}"


class S3Store:
    def __init__(self, client: Any, bucket: str, base_url: str):
        self.client = client
        self.bucket = bucket
        self.base_url = base_url.rstrip("/")

    @classmethod
    def from_config(
        cls,
        *,
        endpoint_url: str | None,
        bucket: str,
        access_key_id: str | None,
        secret_access_key: str | None,
        region: str = "us-east-1",
        base_url: str | None = None,
    ) -> S3Store:
        import boto3  # type: ignore[import-untyped]
        from botocore.config import Config  # type: ignore[import-untyped]

        client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name=region,
            config=Config(
                s3={"addressing_style": "path"}, retries={"max_attempts": 5, "mode": "standard"}
            ),
        )
        url = base_url or f"{(endpoint_url or 'https://s3.amazonaws.com').rstrip('/')}/{bucket}"
        return cls(client, bucket, url)

    def ensure_bucket(self, public_prefix: str = PUBLIC_PREFIX) -> None:
        from botocore.exceptions import ClientError  # type: ignore[import-untyped]

        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            self.client.create_bucket(Bucket=self.bucket)
        policy = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": {"AWS": ["*"]},
                    "Action": ["s3:GetObject"],
                    "Resource": [f"arn:aws:s3:::{self.bucket}/{public_prefix}*"],
                }
            ],
        }
        try:
            self.client.put_bucket_policy(Bucket=self.bucket, Policy=json.dumps(policy))
        except ClientError as exc:  # e.g. R2 manages public access outside the S3 API
            print(f"warning: could not set public-read policy on {self.bucket}: {exc}")

    def put(
        self, key: str, data: bytes, content_type: str, cache_control: str = IMMUTABLE_CACHE_CONTROL
    ) -> None:
        self.client.put_object(
            Bucket=self.bucket,
            Key=validate_key(key),
            Body=data,
            ContentType=content_type,
            CacheControl=cache_control,
        )

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self.bucket, Key=validate_key(key))
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in ("404", "NoSuchKey", "NotFound"):
                return False
            raise
        return True

    def public_url(self, key: str) -> str:
        return f"{self.base_url}/{validate_key(key)}"


def store_from_env(media_dir: pathlib.Path) -> BlobStore:
    backend = os.environ.get("TASTEGRAPH_MEDIA_BACKEND", "local").strip().lower()
    base = os.environ.get("TASTEGRAPH_MEDIA_BASE_URL")
    if backend == "local":
        return LocalFSStore(media_dir, base or "http://localhost:8000/media")
    if backend == "s3":
        bucket = os.environ.get("TASTEGRAPH_S3_BUCKET", "tastegraph-media")
        store = S3Store.from_config(
            endpoint_url=os.environ.get("TASTEGRAPH_S3_ENDPOINT_URL"),
            bucket=bucket,
            access_key_id=os.environ.get("TASTEGRAPH_S3_ACCESS_KEY_ID"),
            secret_access_key=os.environ.get("TASTEGRAPH_S3_SECRET_ACCESS_KEY"),
            region=os.environ.get("TASTEGRAPH_S3_REGION", "us-east-1"),
            base_url=base,
        )
        store.ensure_bucket()
        return store
    raise ValueError(f"TASTEGRAPH_MEDIA_BACKEND must be 'local' or 's3', got {backend!r}")
