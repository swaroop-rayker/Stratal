"""A remote run outlives its split (IMG-1.4)

ADR-0027 rule 10: the purge deletes a split's bundles with it and the ``remote_runs`` row
stays, so ``dataset_version_id`` becomes nullable and is set to null when the split goes.

Revision ID: 9c1d2e4f6a7b
Revises: 46ab381ace98
Create Date: 2026-12-05 12:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "9c1d2e4f6a7b"
down_revision: str | None = "46ab381ace98"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint("fk_remote_runs_dataset_version", "remote_runs", type_="foreignkey")
    op.alter_column("remote_runs", "dataset_version_id", existing_type=sa.Text(), nullable=True)
    op.create_foreign_key(
        "fk_remote_runs_dataset_version",
        "remote_runs",
        "dataset_versions",
        ["dataset_version_id"],
        ["version_id"],
        ondelete="SET NULL",
    )


def downgrade() -> None:
    op.execute("DELETE FROM remote_runs WHERE dataset_version_id IS NULL")
    op.drop_constraint("fk_remote_runs_dataset_version", "remote_runs", type_="foreignkey")
    op.alter_column("remote_runs", "dataset_version_id", existing_type=sa.Text(), nullable=False)
    op.create_foreign_key(
        "fk_remote_runs_dataset_version",
        "remote_runs",
        "dataset_versions",
        ["dataset_version_id"],
        ["version_id"],
    )
