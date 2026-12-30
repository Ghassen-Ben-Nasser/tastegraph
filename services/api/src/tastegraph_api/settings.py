"""Runtime configuration (pydantic-settings). Every variable uses the ``TASTEGRAPH_`` prefix.

List / mapping values are given as comma-separated strings so that they are easy to set in a
compose file or a hosting dashboard::

    TASTEGRAPH_CORS_ORIGINS=http://localhost:3000,https://tastegraph.example
    TASTEGRAPH_STAGE_TARGETS=swipe=10,pair=12,grid=1
    TASTEGRAPH_EMBEDDING_SPACES=siglip2-base=google/siglip2-base-patch16-256,dinov2-base=...

No secret has a usable default outside local development: the database URL default points at
the local compose stack only.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from tastegraph_api.db.engine import DEFAULT_DATABASE_URL, normalize_database_url

__all__ = ["DEFAULT_EMBEDDING_SPACES", "Settings", "get_settings"]

DEFAULT_EMBEDDING_SPACES = (
    "siglip2-base=google/siglip2-base-patch16-256,"
    "dinov2-base=facebook/dinov2-base,"
    "hybrid=hybrid:siglip2+dinov2"
)
"""Logical ``EmbeddingModelName`` -> ``embeddings.model`` (ADR-0002)."""

_API_ROOT = Path(__file__).resolve().parents[2]
"""``services/api`` in a source checkout or the Docker image (the package is installed editable)."""

_REPO_ROOT = _API_ROOT.parents[1]


def _parse_mapping(raw: str, what: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for chunk in raw.split(","):
        part = chunk.strip()
        if not part:
            continue
        key, sep, value = part.partition("=")
        if not sep or not key.strip() or not value.strip():
            raise ValueError(f"{what}: expected 'key=value' pairs, got {part!r}")
        out[key.strip()] = value.strip()
    return out


class Settings(BaseSettings):
    """API settings. See ``services/api/README.md`` for the full table."""

    model_config = SettingsConfigDict(env_prefix="TASTEGRAPH_", extra="ignore")

    # --- process
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    workers: int = Field(default=1, ge=1, le=16)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True

    # --- database
    database_url: str = DEFAULT_DATABASE_URL
    db_pool_size: int = Field(default=10, ge=1, le=100)
    db_max_overflow: int = Field(default=10, ge=0, le=100)
    db_statement_timeout_ms: int = Field(default=5_000, ge=100)
    alembic_ini: Path = _API_ROOT / "alembic.ini"

    # --- strategies / catalog
    default_strategy: str = Field(
        default="bayes_bt",
        description="Strategy of new sessions. If it is not registered in tastegraph_ml (yet), "
        "sessions fall back to rocchio_mmr, then random (logged).",
    )
    default_embedding: str = "siglip2-base"
    embedding_spaces: str = DEFAULT_EMBEDDING_SPACES
    catalog_retry_s: float = Field(
        default=5.0,
        ge=0.0,
        description="Minimum seconds between catalog load attempts while no catalog is loaded "
        "(the API starts before `make seed` and picks the catalog up without a restart).",
    )
    stage_targets: str = "swipe=10,pair=12,grid=1"
    max_session_events: int = Field(
        default=2_000,
        ge=10,
        description="Per-session log cap (every row: evidence, edits, undo, served). An append "
        "beyond it is 422 `session-event-limit` (review SEC-04). It also bounds the O(events) "
        "replay of a Lab strategy switch / comparison.",
    )
    lab_cache_size: int = Field(
        default=256,
        ge=0,
        description="Replayed (session, strategy) states kept in memory for Lab comparisons.",
    )
    lab_workers: int = Field(
        default=2,
        ge=1,
        le=16,
        description="Threads of the Lab comparison pool. At most 2x this many comparisons are "
        "in flight; more are shed with 503 + Retry-After (review SEC-P2-01).",
    )
    retention_idle_days: int = Field(
        default=30,
        ge=1,
        description="`tastegraph-api-purge` deletes sessions idle for longer than this.",
    )
    eval_report_path: Path | None = Field(
        default=None,
        description="JSON served by `GET /v1/eval/report`. Unset: docs/eval/report.json, else "
        "docs/eval/results.json, of the source checkout.",
    )

    # --- HTTP edge
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    rate_limit_per_s: float = Field(default=20.0, gt=0)
    rate_limit_burst: int = Field(default=60, ge=1)
    rate_limit_enabled: bool = True
    session_rate_per_s: float = Field(
        default=0.5,
        gt=0,
        description="Extra bucket for `POST /v1/sessions` (anonymous session creation).",
    )
    session_rate_burst: int = Field(default=30, ge=1)
    lab_rate_per_s: float = Field(
        default=1.0,
        gt=0,
        description="Extra bucket for `POST .../lab` and `PUT .../strategy` (each replays up "
        "to max_session_events rows; review SEC-P2-01).",
    )
    lab_rate_burst: int = Field(default=5, ge=1)
    trusted_proxy_hops: int = Field(
        default=0,
        ge=0,
        le=8,
        description="Number of reverse proxies in front of the API that append to "
        "X-Forwarded-For. 0 = use the TCP peer. 1 = one appending proxy (Render, Fly, nginx); "
        "the client key is then the 1st hop from the right, never a client-written one.",
    )
    max_body_bytes: int = Field(default=64 * 1024, ge=1024)
    limit_concurrency: int = Field(
        default=200, ge=1, description="uvicorn: 503 above this many in-flight requests."
    )

    # --- media (ADR-0008)
    media_backend: Literal["local", "s3"] = "local"
    media_root: Path = _REPO_ROOT / "data" / "media"
    media_base_url: str = "http://localhost:8000/media"

    @cached_property
    def eval_report_candidates(self) -> tuple[Path, ...]:
        """Paths tried, in order, by ``GET /v1/eval/report``."""
        if self.eval_report_path is not None:
            return (self.eval_report_path,)
        docs = _REPO_ROOT / "docs" / "eval"
        return (docs / "report.json", docs / "results.json")

    @field_validator("database_url")
    @classmethod
    def _normalize_url(cls, value: str) -> str:
        return normalize_database_url(value)

    @field_validator("stage_targets", "embedding_spaces")
    @classmethod
    def _check_mapping(cls, value: str) -> str:
        _parse_mapping(value, "mapping")
        return value

    @cached_property
    def cors_origin_list(self) -> list[str]:
        """The CORS allowlist (exact origins; ``*`` is rejected to keep CORS strict)."""
        origins = [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]
        if "*" in origins:
            raise ValueError("TASTEGRAPH_CORS_ORIGINS must list explicit origins, not '*'")
        return origins

    @cached_property
    def embedding_space_map(self) -> dict[str, str]:
        """Logical embedding name -> ``embeddings.model``."""
        return _parse_mapping(self.embedding_spaces, "TASTEGRAPH_EMBEDDING_SPACES")

    @cached_property
    def stage_target_map(self) -> dict[str, int]:
        """Onboarding stage targets per mode (``swipe``, ``pair``, ``grid``)."""
        raw = _parse_mapping(self.stage_targets, "TASTEGRAPH_STAGE_TARGETS")
        targets = {"swipe": 10, "pair": 12, "grid": 1}
        for mode, value in raw.items():
            if mode not in targets:
                raise ValueError(f"TASTEGRAPH_STAGE_TARGETS: unknown mode {mode!r}")
            if not value.isdigit() or int(value) < 1:
                raise ValueError(f"TASTEGRAPH_STAGE_TARGETS: {mode} must be an int >= 1")
            targets[mode] = int(value)
        return targets


def get_settings() -> Settings:
    """Read settings from the environment (a fresh instance; the app keeps its own copy)."""
    return Settings()
