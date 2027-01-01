"""journey_events: the append-only funnel log beside the strategy log.

Two kinds (``tastegraph_api.db.models.JOURNEY_KINDS``): ``early_results_choice`` (refine or
skip on the screen after stage 1) and ``example_session_created`` (a visitor cloned the example
session, with its origin). The table has no ``seq``: its rows are never replayed into a strategy
state (ADR-0005 amendment 2026-12-31). Additive only: no existing table, constraint or row
changes. The API role gets ``SELECT, INSERT`` from ``tastegraph_api.db.grants``.

Revision ID: 0002_journey_events
Revises: 0001_initial
Create Date: 2026-12-31
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0002_journey_events"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

JOURNEY_KINDS = ("early_results_choice", "example_session_created")

APPEND_ONLY_FN = """
CREATE OR REPLACE FUNCTION tastegraph_journey_events_append_only() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'journey_events is append-only: % is not allowed', TG_OP
        USING ERRCODE = 'restrict_violation';
END;
$$;
"""


def upgrade() -> None:
    kinds = ", ".join(f"'{k}'" for k in JOURNEY_KINDS)
    op.create_table(
        "journey_events",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("session_id", pg.UUID(as_uuid=True), nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("client_ts", sa.DateTime(timezone=True)),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("payload", pg.JSONB(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_journey_events"),
        sa.ForeignKeyConstraint(
            ["session_id"],
            ["sessions.id"],
            ondelete="CASCADE",
            name="fk_journey_events_session_id_sessions",
        ),
        sa.CheckConstraint(f"kind IN ({kinds})", name="kind_valid"),
        sa.CheckConstraint("payload->>'kind' = kind", name="payload_kind"),
    )
    op.create_index("ix_journey_events_session_id_id", "journey_events", ["session_id", "id"])
    op.create_index("ix_journey_events_ts", "journey_events", ["ts"])
    op.execute(APPEND_ONLY_FN)
    op.execute(
        "CREATE TRIGGER trg_journey_events_append_only BEFORE UPDATE ON journey_events "
        "FOR EACH ROW EXECUTE FUNCTION tastegraph_journey_events_append_only()"
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_journey_events_append_only ON journey_events")
    op.drop_table("journey_events")
    op.execute("DROP FUNCTION IF EXISTS tastegraph_journey_events_append_only()")
