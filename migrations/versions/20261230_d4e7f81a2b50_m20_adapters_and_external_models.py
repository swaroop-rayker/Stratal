"""M20 adapter_eval reports and external_models registry (REG-1.6, EVAL-1.5, ADR-0034).

Revision ID: d4e7f81a2b50
Revises: b9e4d12a7c31
Create Date: 2026-12-30
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "d4e7f81a2b50"
down_revision: str | Sequence[str] | None = "b9e4d12a7c31"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_OLD = (
    "kind IN ('phase1_dataset', 'retrieval', 'caption_compare', 'img_compare', "
    "'translate_compare', 'lm_eval', 'gen_eval', 'dense_eval', 'multimodal_eval', "
    "'hybrid_eval')"
)
_NEW = (
    "kind IN ('phase1_dataset', 'retrieval', 'caption_compare', 'img_compare', "
    "'translate_compare', 'lm_eval', 'gen_eval', 'dense_eval', 'multimodal_eval', "
    "'hybrid_eval', 'adapter_eval')"
)


def upgrade() -> None:
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint("ck_eval_reports_kind", "eval_reports", _NEW)
    op.create_table(
        "external_models",
        sa.Column("name", sa.Text(), primary_key=True),
        sa.Column("display", sa.Text(), nullable=False),
        sa.Column("role", sa.Text(), nullable=False),
        sa.Column("family", sa.Text(), nullable=False),
        sa.Column("source_kind", sa.Text(), nullable=False),
        sa.Column("repo_id", sa.Text(), nullable=False),
        sa.Column("revision", sa.Text(), nullable=False),
        sa.Column("licence", sa.Text(), nullable=False),
        sa.Column("purpose", sa.Text(), nullable=False),
        sa.Column("files", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "config_summary",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "approved_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint(
            "source_kind IN ('local_folder', 'local_upload', 'huggingface')",
            name="ck_external_models_source_kind",
        ),
    )


def downgrade() -> None:
    op.drop_table("external_models")
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint("ck_eval_reports_kind", "eval_reports", _OLD)
