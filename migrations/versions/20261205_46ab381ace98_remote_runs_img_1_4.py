"""Remote-offload bundles (IMG-1.4)

ADR-0027 rules 9 and 14: ``remote_runs``, one row per exported bundle and what came back
from it, and ``model_versions.remote_run_id`` for an adapter imported from one.

Revision ID: 46ab381ace98
Revises: f4a3736582d4
Create Date: 2026-12-05 03:27:40.124945
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "46ab381ace98"
down_revision: str | None = "f4a3736582d4"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "remote_runs",
        sa.Column("id", sa.Text(), nullable=False),
        sa.Column("export_job_id", sa.Text(), nullable=True),
        sa.Column("dataset_version_id", sa.Text(), nullable=False),
        sa.Column("config", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("seed", sa.BigInteger(), nullable=False),
        sa.Column("base_model", sa.Text(), nullable=False),
        sa.Column("bundle_path", sa.Text(), nullable=True),
        sa.Column("bundle_bytes", sa.BigInteger(), nullable=False),
        sa.Column("bundle_sha256", sa.Text(), nullable=False),
        sa.Column("state", sa.Text(), server_default="exported", nullable=False),
        sa.Column("import_job_id", sa.Text(), nullable=True),
        sa.Column("version_id", sa.Text(), nullable=True),
        sa.Column("refusal", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("imported_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "state IN ('exported', 'imported', 'refused')", name="ck_remote_runs_state"
        ),
        sa.ForeignKeyConstraint(
            ["dataset_version_id"],
            ["dataset_versions.version_id"],
            name="fk_remote_runs_dataset_version",
        ),
        sa.ForeignKeyConstraint(
            ["export_job_id"], ["jobs.id"], name="fk_remote_runs_export_job", ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(
            ["import_job_id"], ["jobs.id"], name="fk_remote_runs_import_job", ondelete="SET NULL"
        ),
        sa.ForeignKeyConstraint(
            ["version_id"],
            ["model_versions.id"],
            name="fk_remote_runs_version",
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_remote_runs_created",
        "remote_runs",
        [sa.literal_column("created_at DESC")],
        unique=False,
    )
    op.add_column("model_versions", sa.Column("remote_run_id", sa.Text(), nullable=True))
    op.create_foreign_key(
        "fk_model_versions_remote_run",
        "model_versions",
        "remote_runs",
        ["remote_run_id"],
        ["id"],
        ondelete="SET NULL",
    )


def downgrade() -> None:
    op.drop_constraint("fk_model_versions_remote_run", "model_versions", type_="foreignkey")
    op.drop_column("model_versions", "remote_run_id")
    op.drop_index("ix_remote_runs_created", table_name="remote_runs")
    op.drop_table("remote_runs")
