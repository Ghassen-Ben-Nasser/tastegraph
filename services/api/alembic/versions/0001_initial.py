"""Initial schema: catalog, embeddings (pgvector), projections, sessions, strategy state, events.

See docs/adr/ADR-0005-state-persistence.md for the rationale behind each table and
``tastegraph_api/db/models.py`` for the matching ORM models.

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-29
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql as pg

revision: str = "0001_initial"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

INTERACTION_KINDS = ("swipe", "pair", "grid", "feed")
INTERACTION_MODES = INTERACTION_KINDS
# ``undo`` retracts an earlier evidence / edit event of the same session by ``seq`` (applied by
# ``Strategy.update``, which refits from the observation list; ADR-0004 / ADR-0005);
# ``unmute_facet`` reverses ``mute_facet``. Both are stored with ``mode IS NULL``.
EDIT_KINDS = (
    "remove_item",
    "mute_facet",
    "unmute_facet",
    "boost_facet",
    "set_exploration",
    "undo",
)
# ``served`` is server-generated (impression log + RNG re-key on replay, ADR-0005); its ``mode``
# is the served mode (``feed`` for recommendations).
SERVED_KINDS = ("served",)


def _in(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{v}'" for v in values)


def _ts(name: str) -> sa.Column[datetime]:
    return sa.Column(name, sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())


ENSURE_HNSW_FN = """
CREATE OR REPLACE FUNCTION tastegraph_ensure_embedding_hnsw(
    p_model text,
    p_model_version text,
    p_dim integer,
    p_m integer DEFAULT 16,
    p_ef_construction integer DEFAULT 64
) RETURNS text
LANGUAGE plpgsql AS $$
DECLARE
    idx_name text := 'ix_embeddings_hnsw_'
        || substr(md5(p_model || '@' || p_model_version), 1, 12);
BEGIN
    IF p_dim IS NULL OR p_dim < 1 OR p_dim > 2000 THEN
        RAISE EXCEPTION 'dim must be in [1, 2000], got %', p_dim;
    END IF;
    EXECUTE format(
        'CREATE INDEX IF NOT EXISTS %I ON embeddings '
        'USING hnsw ((vec::vector(%s)) vector_cosine_ops) '
        'WITH (m = %s, ef_construction = %s) '
        'WHERE model = %L AND model_version = %L',
        idx_name, p_dim, p_m, p_ef_construction, p_model, p_model_version
    );
    RETURN idx_name;
END;
$$;
"""

APPEND_ONLY_FN = """
CREATE OR REPLACE FUNCTION tastegraph_events_append_only() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'events is append-only: % is not allowed', TG_OP
        USING ERRCODE = 'restrict_violation';
END;
$$;
"""


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # ---------------------------------------------------------------- catalog
    op.create_table(
        "items",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False, server_default=sa.text("'abo'")),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("category", sa.Text(), nullable=False),
        sa.Column("product_type", sa.Text()),
        sa.Column("brand", sa.Text()),
        sa.Column("color", sa.Text()),
        sa.Column("material", sa.Text()),
        sa.Column("style", sa.Text()),
        sa.Column("attributes", pg.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("license", sa.Text(), nullable=False, server_default=sa.text("'CC BY 4.0'")),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        _ts("created_at"),
        _ts("updated_at"),
        sa.PrimaryKeyConstraint("id", name="pk_items"),
    )
    op.create_index("ix_items_category", "items", ["category"])

    op.create_table(
        "item_images",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("item_id", sa.Text(), nullable=False),
        sa.Column("role", sa.Text(), nullable=False, server_default=sa.text("'main'")),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("storage_key", sa.Text(), nullable=False),
        sa.Column("variants", pg.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("blur_data_url", sa.Text()),
        sa.Column("phash", sa.BigInteger()),
        _ts("created_at"),
        sa.PrimaryKeyConstraint("id", name="pk_item_images"),
        sa.ForeignKeyConstraint(
            ["item_id"], ["items.id"], ondelete="CASCADE", name="fk_item_images_item_id_items"
        ),
        sa.CheckConstraint("role IN ('main', 'alternate')", name="role_valid"),
        sa.CheckConstraint("width > 0 AND height > 0", name="size_positive"),
    )
    op.create_index("ix_item_images_item_id", "item_images", ["item_id"])
    op.create_index(
        "uq_item_images_one_main_per_item",
        "item_images",
        ["item_id"],
        unique=True,
        postgresql_where=sa.text("role = 'main'"),
    )

    # ------------------------------------------------------------- embeddings
    op.create_table(
        "embeddings",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("item_id", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column("dim", sa.Integer(), nullable=False),
        sa.Column("vec", Vector(), nullable=False),
        _ts("created_at"),
        sa.PrimaryKeyConstraint("id", name="pk_embeddings"),
        sa.ForeignKeyConstraint(
            ["item_id"], ["items.id"], ondelete="CASCADE", name="fk_embeddings_item_id_items"
        ),
        sa.UniqueConstraint(
            "item_id", "model", "model_version", name="uq_embeddings_item_id_model_model_version"
        ),
        sa.CheckConstraint("dim > 0 AND dim <= 2000", name="dim_range"),
        sa.CheckConstraint("vector_dims(vec) = dim", name="dim_matches_vec"),
    )
    op.create_index("ix_embeddings_model_model_version", "embeddings", ["model", "model_version"])
    # Per-(model, model_version) partial HNSW indexes are created by this function once a model
    # version has been backfilled (see tastegraph_api/db/vector.py and ADR-0005).
    op.execute(ENSURE_HNSW_FN)

    # ------------------------------------------------------------ projections
    op.create_table(
        "projections",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("model_version", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False),
        sa.Column("params", pg.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("artifact", pg.JSONB()),
        sa.Column("n_items", sa.Integer(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        _ts("created_at"),
        sa.PrimaryKeyConstraint("id", name="pk_projections"),
        sa.CheckConstraint("kind IN ('umap2d', 'pca', 'kmedoids')", name="kind_valid"),
        sa.UniqueConstraint(
            "model",
            "model_version",
            "kind",
            "version",
            name="uq_projections_model_model_version_kind_version",
        ),
    )
    op.create_index(
        "uq_projections_one_active",
        "projections",
        ["model", "model_version", "kind"],
        unique=True,
        postgresql_where=sa.text("is_active"),
    )

    op.create_table(
        "projection_points",
        sa.Column("projection_id", sa.BigInteger(), nullable=False),
        sa.Column("item_id", sa.Text(), nullable=False),
        sa.Column("coords", pg.ARRAY(pg.REAL())),
        sa.Column("cluster", sa.Integer()),
        sa.Column("is_medoid", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.PrimaryKeyConstraint("projection_id", "item_id", name="pk_projection_points"),
        sa.ForeignKeyConstraint(
            ["projection_id"],
            ["projections.id"],
            ondelete="CASCADE",
            name="fk_projection_points_projection_id_projections",
        ),
        sa.ForeignKeyConstraint(
            ["item_id"],
            ["items.id"],
            ondelete="CASCADE",
            name="fk_projection_points_item_id_items",
        ),
    )
    op.create_index("ix_projection_points_item_id", "projection_points", ["item_id"])

    # --------------------------------------------------------------- sessions
    op.create_table(
        "sessions",
        sa.Column(
            "id", pg.UUID(as_uuid=True), nullable=False, server_default=sa.text("gen_random_uuid()")
        ),
        sa.Column("resume_token_hash", sa.LargeBinary(), nullable=False),
        sa.Column("strategy", sa.Text(), nullable=False),
        sa.Column("embedding_model", sa.Text(), nullable=False),
        sa.Column("embedding_model_version", sa.Text(), nullable=False),
        sa.Column("seed", sa.BigInteger(), nullable=False),
        _ts("created_at"),
        _ts("updated_at"),
        _ts("last_seen_at"),
        sa.PrimaryKeyConstraint("id", name="pk_sessions"),
        sa.UniqueConstraint("resume_token_hash", name="uq_sessions_resume_token_hash"),
        sa.CheckConstraint("octet_length(resume_token_hash) = 32", name="token_hash_sha256"),
    )

    op.create_table(
        "strategy_states",
        sa.Column("session_id", pg.UUID(as_uuid=True), nullable=False),
        sa.Column("strategy", sa.Text(), nullable=False),
        sa.Column("schema_version", sa.Integer(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("state", pg.JSONB(), nullable=False),
        sa.Column("last_event_id", sa.BigInteger()),
        sa.Column("pending_selection", pg.JSONB()),
        _ts("updated_at"),
        sa.PrimaryKeyConstraint("session_id", "strategy", name="pk_strategy_states"),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["sessions.id"],
            ondelete="CASCADE",
            name="fk_strategy_states_session_id_sessions",
        ),
        sa.CheckConstraint("version >= 1", name="version_positive"),
        sa.CheckConstraint("schema_version >= 1", name="schema_version_positive"),
    )

    # ----------------------------------------------------------------- events
    # CHECK names are short: the metadata naming convention prefixes them with ck_<table>_.
    # A CHECK passes when it evaluates to NULL, hence the explicit ``mode IS NOT NULL`` terms.
    op.create_table(
        "events",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("session_id", pg.UUID(as_uuid=True), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        _ts("ts"),
        sa.Column("client_ts", sa.DateTime(timezone=True)),
        sa.Column("mode", sa.Text()),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("payload", pg.JSONB(), nullable=False),
        sa.Column("strategy", sa.Text(), nullable=False),
        sa.Column("state_version", sa.Integer()),
        sa.Column("latency_ms", sa.Float()),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.Column("request_hash", sa.LargeBinary(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_events"),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["sessions.id"],
            ondelete="CASCADE",
            name="fk_events_session_id_sessions",
        ),
        sa.UniqueConstraint(
            "session_id", "idempotency_key", name="uq_events_session_id_idempotency_key"
        ),
        sa.UniqueConstraint("session_id", "seq", name="uq_events_session_id_seq"),
        sa.CheckConstraint(
            f"kind IN ({_in(INTERACTION_KINDS + EDIT_KINDS + SERVED_KINDS)})", name="kind_valid"
        ),
        sa.CheckConstraint(
            f"(kind IN ({_in(INTERACTION_KINDS)}) AND mode IS NOT NULL AND mode = kind)"
            f" OR (kind IN ({_in(EDIT_KINDS)}) AND mode IS NULL)"
            f" OR (kind IN ({_in(SERVED_KINDS)}) AND mode IS NOT NULL"
            f" AND mode IN ({_in(INTERACTION_MODES)}))",
            name="mode_matches_kind",
        ),
        sa.CheckConstraint(
            "char_length(idempotency_key) BETWEEN 1 AND 255",
            name="idempotency_key_length",
        ),
        sa.CheckConstraint("seq >= 1", name="seq_positive"),
        sa.CheckConstraint("latency_ms IS NULL OR latency_ms >= 0", name="latency_nonnegative"),
    )
    op.create_index("ix_events_session_id_id", "events", ["session_id", "id"])
    op.create_index("ix_events_ts", "events", ["ts"])
    op.execute(APPEND_ONLY_FN)
    op.execute(
        "CREATE TRIGGER trg_events_append_only BEFORE UPDATE ON events "
        "FOR EACH ROW EXECUTE FUNCTION tastegraph_events_append_only()"
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_events_append_only ON events")
    op.drop_table("events")
    op.execute("DROP FUNCTION IF EXISTS tastegraph_events_append_only()")
    op.drop_table("strategy_states")
    op.drop_table("sessions")
    op.drop_table("projection_points")
    op.drop_table("projections")
    op.drop_table("embeddings")  # drops every per-model partial HNSW index with it
    op.execute(
        "DROP FUNCTION IF EXISTS "
        "tastegraph_ensure_embedding_hnsw(text, text, integer, integer, integer)"
    )
    op.drop_table("item_images")
    op.drop_table("items")
    # The `vector` extension is intentionally left installed: it is database-wide and may be
    # shared; dropping it is an operator decision, not a schema-downgrade side effect.
