"""M21 generalized remote_runs columns and data_packs table (RUN-1.14, RUN-1.15, EVAL-1.6,
REG-1.8, DATA-1.6; ADR-0035).

Revision ID: e8b4a19c6d20
Revises: d4e7f81a2b50
Create Date: 2026-12-31
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "e8b4a19c6d20"
down_revision: str | Sequence[str] | None = "d4e7f81a2b50"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_REMOTE_KINDS = "kind IN ('train', 'eval', 'infer')"
_REMOTE_FAMILIES = (
    "family IN ('image_lora', 'builder', 'encoder_adapter', 'vision_adapter', "
    "'seq2seq_adapter', 'qlora')"
)
_PACK_KINDS = "kind IN ('data', 'weights')"


def upgrade() -> None:
    op.add_column(
        "remote_runs",
        sa.Column("kind", sa.Text(), nullable=False, server_default="train"),
    )
    op.add_column(
        "remote_runs",
        sa.Column("family", sa.Text(), nullable=False, server_default="image_lora"),
    )
    op.add_column(
        "remote_runs",
        sa.Column("target_profile", sa.Text(), nullable=False, server_default="t4_16gb"),
    )
    op.add_column(
        "remote_runs",
        sa.Column("format_version", sa.Integer(), nullable=False, server_default="1"),
    )
    op.add_column(
        "remote_runs",
        sa.Column("model_version_id", sa.Text(), nullable=True),
    )
    op.add_column(
        "remote_runs",
        sa.Column(
            "pack_ids",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
    )
    op.add_column(
        "remote_runs",
        sa.Column("output_dataset_version_id", sa.Text(), nullable=True),
    )
    op.add_column(
        "remote_runs",
        sa.Column("eval_report_id", sa.BigInteger(), nullable=True),
    )
    op.create_check_constraint("ck_remote_runs_kind", "remote_runs", _REMOTE_KINDS)
    op.create_check_constraint("ck_remote_runs_family", "remote_runs", _REMOTE_FAMILIES)
    op.create_foreign_key(
        "fk_remote_runs_model_version",
        "remote_runs",
        "model_versions",
        ["model_version_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_foreign_key(
        "fk_remote_runs_output_dataset_version",
        "remote_runs",
        "dataset_versions",
        ["output_dataset_version_id"],
        ["version_id"],
        ondelete="SET NULL",
    )
    op.create_foreign_key(
        "fk_remote_runs_eval_report",
        "remote_runs",
        "eval_reports",
        ["eval_report_id"],
        ["id"],
        ondelete="SET NULL",
    )

    op.create_table(
        "data_packs",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("dataset_version_id", sa.Text(), nullable=True),
        sa.Column("model_version_id", sa.Text(), nullable=True),
        sa.Column("external_model_name", sa.Text(), nullable=True),
        sa.Column("pack_path", sa.Text(), nullable=True),
        sa.Column("pack_bytes", sa.BigInteger(), nullable=False),
        sa.Column("pack_sha256", sa.Text(), nullable=False),
        sa.Column(
            "manifest_summary",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("export_job_id", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint(_PACK_KINDS, name="ck_data_packs_kind"),
        sa.ForeignKeyConstraint(
            ["dataset_version_id"],
            ["dataset_versions.version_id"],
            name="fk_data_packs_dataset_version",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            name="fk_data_packs_model_version",
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["export_job_id"],
            ["jobs.id"],
            name="fk_data_packs_export_job",
            ondelete="SET NULL",
        ),
    )
    op.create_index(
        "ix_data_packs_created",
        "data_packs",
        [sa.text("created_at DESC")],
    )


def downgrade() -> None:
    op.drop_index("ix_data_packs_created", table_name="data_packs")
    op.drop_table("data_packs")
    op.drop_constraint("fk_remote_runs_eval_report", "remote_runs", type_="foreignkey")
    op.drop_constraint("fk_remote_runs_output_dataset_version", "remote_runs", type_="foreignkey")
    op.drop_constraint("fk_remote_runs_model_version", "remote_runs", type_="foreignkey")
    op.drop_constraint("ck_remote_runs_family", "remote_runs", type_="check")
    op.drop_constraint("ck_remote_runs_kind", "remote_runs", type_="check")
    op.drop_column("remote_runs", "eval_report_id")
    op.drop_column("remote_runs", "output_dataset_version_id")
    op.drop_column("remote_runs", "pack_ids")
    op.drop_column("remote_runs", "model_version_id")
    op.drop_column("remote_runs", "format_version")
    op.drop_column("remote_runs", "target_profile")
    op.drop_column("remote_runs", "family")
    op.drop_column("remote_runs", "kind")
