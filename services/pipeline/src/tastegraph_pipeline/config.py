"""Pipeline configuration from environment variables (no secrets in code).

| Variable | Default | Meaning |
|---|---|---|
| ``TASTEGRAPH_ABO_DIR`` | ``<repo>/data/raw/abo`` | ABO download (``listings/metadata/*.json.gz`` + ``abo-images-small.tar``) |
| ``TASTEGRAPH_DERIVED_DIR`` | ``<repo>/data/derived`` | Stage caches (content-hashed) |
| ``TASTEGRAPH_MEDIA_DIR`` | ``<repo>/data/media`` | ``LocalFSStore`` root (served by the API at ``/media``) |
| ``TASTEGRAPH_DATABASE_URL`` | ``postgresql://tastegraph:tastegraph@localhost:5432/tastegraph`` | Target DB (asyncpg URLs are accepted and rewritten) |
| ``TASTEGRAPH_MEDIA_BACKEND`` | ``local`` | ``local`` or ``s3`` |
| ``TASTEGRAPH_MEDIA_BASE_URL`` | backend-dependent | Public base URL of the media keys |
| ``TASTEGRAPH_S3_ENDPOINT_URL`` / ``_BUCKET`` / ``_ACCESS_KEY_ID`` / ``_SECRET_ACCESS_KEY`` / ``_REGION`` | | S3-compatible store (MinIO in compose) |
| ``TASTEGRAPH_DEVICE`` | auto (``mps`` > ``cuda`` > ``cpu``) | Torch device for embedding |
"""  # noqa: E501

from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass


def repo_root() -> pathlib.Path:
    """Repository root (``services/pipeline/src/tastegraph_pipeline`` -> 4 levels up)."""
    return pathlib.Path(__file__).resolve().parents[4]


def _path_env(name: str, default: pathlib.Path) -> pathlib.Path:
    value = os.environ.get(name)
    return pathlib.Path(value).expanduser().resolve() if value else default


def normalize_sync_db_url(url: str) -> str:
    """Return a libpq / psycopg URL (drops SQLAlchemy driver suffixes such as ``+asyncpg``).

    >>> normalize_sync_db_url("postgresql+asyncpg://u:p@h:5432/d")
    'postgresql://u:p@h:5432/d'
    >>> normalize_sync_db_url("postgres://u@h/d")
    'postgresql://u@h/d'
    """
    for prefix in ("postgresql+asyncpg://", "postgresql+psycopg://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql://" + url[len(prefix) :]
    return url


DEFAULT_DATABASE_URL = "postgresql://tastegraph:tastegraph@localhost:5432/tastegraph"


@dataclass(frozen=True)
class Paths:
    abo_dir: pathlib.Path
    derived_dir: pathlib.Path
    media_dir: pathlib.Path

    @property
    def listings_dir(self) -> pathlib.Path:
        return self.abo_dir / "listings" / "metadata"

    @property
    def images_tar(self) -> pathlib.Path:
        return self.abo_dir / "abo-images-small.tar"

    @classmethod
    def from_env(cls) -> Paths:
        root = repo_root()
        return cls(
            abo_dir=_path_env("TASTEGRAPH_ABO_DIR", root / "data" / "raw" / "abo"),
            derived_dir=_path_env("TASTEGRAPH_DERIVED_DIR", root / "data" / "derived"),
            media_dir=_path_env("TASTEGRAPH_MEDIA_DIR", root / "data" / "media"),
        )


def database_url_from_env() -> str:
    return normalize_sync_db_url(os.environ.get("TASTEGRAPH_DATABASE_URL", DEFAULT_DATABASE_URL))
