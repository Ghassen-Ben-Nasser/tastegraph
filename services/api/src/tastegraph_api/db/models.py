"""SQLAlchemy 2 ORM models. They mirror ``alembic/versions/0001_initial.py`` exactly.

Schema overview (see docs/adr/ADR-0005-state-persistence.md and docs/ARCHITECTURE.md):

* ``items`` / ``item_images``: the cleaned catalog (offline, written by the pipeline).
* ``embeddings``: one row per (item, model, model_version). ``vec`` is a dimensionless pgvector
  column; each embedding space gets its own *partial expression* HNSW index created by
  ``tastegraph_ensure_embedding_hnsw(model, model_version, dim)`` (see ``db/vector.py``).
* ``projections`` / ``projection_points``: UMAP 2-D, PCA bases and k-medoids clusterings per
  embedding model version.
* ``sessions``: anonymous sessions; only a SHA-256 hash of the resume token is stored.
* ``strategy_states``: serialized strategy ``State`` per (session, strategy) with an integer
  ``version`` used for optimistic concurrency.
* ``events``: append-only session log — evidence, profile edits, ``undo`` and server-generated
  ``served`` rows (UPDATE is rejected by a trigger).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    LargeBinary,
    PrimaryKeyConstraint,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, REAL, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from tastegraph_api.db.base import Base

INTERACTION_MODES: tuple[str, ...] = ("swipe", "pair", "grid", "feed")
"""Frozen ``InteractionMode`` values."""

INTERACTION_KINDS: tuple[str, ...] = INTERACTION_MODES
"""Event kinds produced by an interaction; for these ``events.mode == events.kind``."""

EDIT_KINDS: tuple[str, ...] = (
    "remove_item",
    "mute_facet",
    "unmute_facet",
    "boost_facet",
    "set_exploration",
    "undo",
)
"""Event kinds produced by profile edits and undo; for these ``events.mode IS NULL``.

``undo`` (payload ``{"kind": "undo", "target_seq": n}``) retracts the session's evidence or
edit event with ``seq == n``; ``Strategy.update`` refits from the observation list without it
(ADR-0004 / ADR-0005)."""

SERVED_KINDS: tuple[str, ...] = ("served",)
"""Server-generated, non-evidence event appended whenever the API serves a selection or a page
of recommendations (impression log; replaying it re-keys the strategy RNG, ADR-0005). For these
``events.mode`` is the served mode (``feed`` for recommendations); ``idempotency_key`` is
server-generated (``served:<request id>``) and ``request_hash`` hashes the request params."""

EVENT_KINDS: tuple[str, ...] = INTERACTION_KINDS + EDIT_KINDS + SERVED_KINDS
"""Every ``events.kind``; equals ``tastegraph_ml.EVENT_KINDS`` (checked by the contract test)."""

JOURNEY_KINDS: tuple[str, ...] = ("early_results_choice", "example_session_created")
"""Kinds of ``journey_events``: product-funnel facts (what a visitor chose on the early-results
screen, that an example session was cloned). They are **not** part of the strategy log: no
``seq``, never passed to ``Strategy.update`` and never replayed, so they cannot change a
strategy state (ADR-0005 amendment 2026-12-31)."""

IMAGE_ROLES: tuple[str, ...] = ("main", "alternate")
PROJECTION_KINDS: tuple[str, ...] = ("umap2d", "pca", "kmedoids")


def _sql_in(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{v}'" for v in values)


def _timestamp() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())


class Item(Base):
    """A catalog item (one ABO listing that survived cleaning)."""

    __tablename__ = "items"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    source: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'abo'"))
    title: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(Text, nullable=False)
    product_type: Mapped[str | None] = mapped_column(Text)
    brand: Mapped[str | None] = mapped_column(Text)
    color: Mapped[str | None] = mapped_column(Text)
    material: Mapped[str | None] = mapped_column(Text)
    style: Mapped[str | None] = mapped_column(Text)
    attributes: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    license: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'CC BY 4.0'"))
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))
    created_at: Mapped[datetime] = _timestamp()
    updated_at: Mapped[datetime] = _timestamp()

    images: Mapped[list[ItemImage]] = relationship(
        back_populates="item", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (Index("ix_items_category", "category"),)


class ItemImage(Base):
    """An image of an item plus its pre-generated thumbnail variants."""

    __tablename__ = "item_images"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    item_id: Mapped[str] = mapped_column(
        Text, ForeignKey("items.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'main'"))
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    storage_key: Mapped[str] = mapped_column(Text, nullable=False)
    variants: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    blur_data_url: Mapped[str | None] = mapped_column(Text)
    phash: Mapped[int | None] = mapped_column(BigInteger)
    created_at: Mapped[datetime] = _timestamp()

    item: Mapped[Item] = relationship(back_populates="images")

    __table_args__ = (
        CheckConstraint(f"role IN ({_sql_in(IMAGE_ROLES)})", name="role_valid"),
        CheckConstraint("width > 0 AND height > 0", name="size_positive"),
        Index("ix_item_images_item_id", "item_id"),
        Index(
            "uq_item_images_one_main_per_item",
            "item_id",
            unique=True,
            postgresql_where=text("role = 'main'"),
        ),
    )


class Embedding(Base):
    """One L2-normalized image embedding of an item in one embedding space."""

    __tablename__ = "embeddings"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    item_id: Mapped[str] = mapped_column(
        Text, ForeignKey("items.id", ondelete="CASCADE"), nullable=False
    )
    model: Mapped[str] = mapped_column(Text, nullable=False)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    dim: Mapped[int] = mapped_column(Integer, nullable=False)
    vec: Mapped[Any] = mapped_column(Vector(), nullable=False)
    created_at: Mapped[datetime] = _timestamp()

    __table_args__ = (
        UniqueConstraint("item_id", "model", "model_version"),
        CheckConstraint("dim > 0 AND dim <= 2000", name="dim_range"),
        CheckConstraint("vector_dims(vec) = dim", name="dim_matches_vec"),
        Index("ix_embeddings_model_model_version", "model", "model_version"),
    )


class Projection(Base):
    """A fitted projection / clustering of one embedding space (UMAP 2-D, PCA basis, k-medoids)."""

    __tablename__ = "projections"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    version: Mapped[str] = mapped_column(Text, nullable=False)
    params: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    artifact: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    n_items: Mapped[int] = mapped_column(Integer, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    created_at: Mapped[datetime] = _timestamp()

    __table_args__ = (
        CheckConstraint(f"kind IN ({_sql_in(PROJECTION_KINDS)})", name="kind_valid"),
        UniqueConstraint("model", "model_version", "kind", "version"),
        Index(
            "uq_projections_one_active",
            "model",
            "model_version",
            "kind",
            unique=True,
            postgresql_where=text("is_active"),
        ),
    )


class ProjectionPoint(Base):
    """Per-item output of a projection: coordinates and/or cluster assignment."""

    __tablename__ = "projection_points"

    projection_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("projections.id", ondelete="CASCADE"), nullable=False
    )
    item_id: Mapped[str] = mapped_column(
        Text, ForeignKey("items.id", ondelete="CASCADE"), nullable=False
    )
    coords: Mapped[list[float] | None] = mapped_column(ARRAY(REAL))
    cluster: Mapped[int | None] = mapped_column(Integer)
    is_medoid: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))

    __table_args__ = (
        PrimaryKeyConstraint("projection_id", "item_id"),
        Index("ix_projection_points_item_id", "item_id"),
    )


class UserSession(Base):
    """An anonymous, resumable discovery session."""

    __tablename__ = "sessions"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()")
    )
    resume_token_hash: Mapped[bytes] = mapped_column(LargeBinary, nullable=False, unique=True)
    strategy: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_model: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_model_version: Mapped[str] = mapped_column(Text, nullable=False)
    seed: Mapped[int] = mapped_column(BigInteger, nullable=False)
    created_at: Mapped[datetime] = _timestamp()
    updated_at: Mapped[datetime] = _timestamp()
    last_seen_at: Mapped[datetime] = _timestamp()

    __table_args__ = (
        CheckConstraint("octet_length(resume_token_hash) = 32", name="token_hash_sha256"),
    )


class StrategyState(Base):
    """Serialized ``State`` of one strategy for one session (optimistic concurrency on version)."""

    __tablename__ = "strategy_states"

    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    strategy: Mapped[str] = mapped_column(Text, nullable=False)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("1"))
    state: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    last_event_id: Mapped[int | None] = mapped_column(BigInteger)
    pending_selection: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    updated_at: Mapped[datetime] = _timestamp()

    # SQLAlchemy's built-in optimistic concurrency: UPDATE ... WHERE version = :old, raising
    # StaleDataError if no row matched. Core-level updates must do the same check by hand.
    __mapper_args__ = {"version_id_col": version}  # noqa: RUF012

    __table_args__ = (
        PrimaryKeyConstraint("session_id", "strategy"),
        CheckConstraint("version >= 1", name="version_positive"),
        CheckConstraint("schema_version >= 1", name="schema_version_positive"),
    )


class Event(Base):
    """Append-only session log row (evidence, edit, undo or served). UPDATE is rejected by a
    DB trigger. ``seq`` numbers a session's rows 1, 2, 3, ... without gaps (replay order)."""

    __tablename__ = "events"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    ts: Mapped[datetime] = _timestamp()
    client_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    mode: Mapped[str | None] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    strategy: Mapped[str] = mapped_column(Text, nullable=False)
    state_version: Mapped[int | None] = mapped_column(Integer)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    idempotency_key: Mapped[str] = mapped_column(Text, nullable=False)
    request_hash: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)

    __table_args__ = (
        UniqueConstraint("session_id", "idempotency_key"),
        UniqueConstraint("session_id", "seq"),
        CheckConstraint(f"kind IN ({_sql_in(EVENT_KINDS)})", name="kind_valid"),
        CheckConstraint(
            f"(kind IN ({_sql_in(INTERACTION_KINDS)}) AND mode IS NOT NULL AND mode = kind)"
            f" OR (kind IN ({_sql_in(EDIT_KINDS)}) AND mode IS NULL)"
            f" OR (kind IN ({_sql_in(SERVED_KINDS)}) AND mode IS NOT NULL"
            f" AND mode IN ({_sql_in(INTERACTION_MODES)}))",
            name="mode_matches_kind",
        ),
        CheckConstraint(
            "char_length(idempotency_key) BETWEEN 1 AND 255", name="idempotency_key_length"
        ),
        CheckConstraint("seq >= 1", name="seq_positive"),
        CheckConstraint("latency_ms IS NULL OR latency_ms >= 0", name="latency_nonnegative"),
        Index("ix_events_session_id_id", "session_id", "id"),
        Index("ix_events_ts", "ts"),
    )


class JourneyEvent(Base):
    """Append-only funnel log row (``JOURNEY_KINDS``), outside the strategy log. UPDATE is
    rejected by a DB trigger; rows go with their session (FK cascade, retention purge)."""

    __tablename__ = "journey_events"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    ts: Mapped[datetime] = _timestamp()
    client_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)

    __table_args__ = (
        CheckConstraint(f"kind IN ({_sql_in(JOURNEY_KINDS)})", name="kind_valid"),
        CheckConstraint("payload->>'kind' = kind", name="payload_kind"),
        Index("ix_journey_events_session_id_id", "session_id", "id"),
        Index("ix_journey_events_ts", "ts"),
    )
