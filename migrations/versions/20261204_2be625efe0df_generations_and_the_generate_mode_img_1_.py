"""Generated images and chat's *Generate* mode (IMG-1.1)

ADR-0026 rules 26 and 28: a ``generations`` row per request, its images under
``generated/<id>/``; ``generate`` joins the modes of a message and the kinds of a request.

Revision ID: 2be625efe0df
Revises: af86e8281ea3
Create Date: 2026-12-04 06:04:17
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "2be625efe0df"
down_revision: str | None = "af86e8281ea3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

CHECKS = (
    ("ck_inference_requests_kind", "inference_requests", "kind"),
    ("ck_chat_messages_mode", "chat_messages", "mode"),
)


def _checks(values: str) -> None:
    for name, table, column in CHECKS:
        op.drop_constraint(name, table, type_="check")
        op.create_check_constraint(name, table, f"{column} IN ({values})")


def upgrade() -> None:
    op.create_table(
        "generations",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("job_id", sa.Text(), nullable=True),
        sa.Column("session_id", sa.Text(), nullable=True),
        sa.Column("prompt", sa.Text(), nullable=False),
        sa.Column("negative_prompt", sa.Text(), server_default="", nullable=False),
        sa.Column("seed", sa.BigInteger(), nullable=False),
        sa.Column("images", sa.Integer(), nullable=False),
        sa.Column("steps", sa.Integer(), nullable=False),
        sa.Column("guidance", sa.Float(), nullable=False),
        sa.Column("scheduler", sa.Text(), nullable=False),
        sa.Column("size", sa.Integer(), nullable=False),
        sa.Column("base_model", sa.Text(), nullable=False),
        sa.Column("adapter_version_id", sa.Text(), nullable=True),
        sa.Column("files", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("details", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("seconds", sa.Float(), nullable=True),
        sa.Column("peak_vram_reserved_mb", sa.Float(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["adapter_version_id"], ["model_versions.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["job_id"], ["jobs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["session_id"], ["chat_sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_generations_created", "generations", [sa.literal_column("created_at DESC")])
    op.create_index("ix_generations_session", "generations", ["session_id"])
    _checks("'auto', 'llm', 'rag', 'images', 'generate'")


def downgrade() -> None:
    """*Generate*'s messages and requests have no mode in the older schema, so they go; the
    images' folders stay on disk for the purge."""
    op.execute("DELETE FROM chat_messages WHERE mode = 'generate'")
    op.execute("DELETE FROM inference_requests WHERE kind = 'generate'")
    _checks("'auto', 'llm', 'rag', 'images'")
    op.drop_index("ix_generations_session", table_name="generations")
    op.drop_index("ix_generations_created", table_name="generations")
    op.drop_table("generations")
