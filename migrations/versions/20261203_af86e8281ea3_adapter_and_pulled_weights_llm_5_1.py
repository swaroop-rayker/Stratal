"""Adapters and pulled bases in the registry: ``model_versions.weights_kind`` and
``base_model`` (LLM-5.1, REG-1.3; ADR-0014 Addendum B rule 12)

Every existing version is ``full``; an ``adapter`` or ``pulled`` version names its pulled
model.

Revision ID: af86e8281ea3
Revises: 1b7d4a90c6e5
Create Date: 2026-12-03 10:36:21
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "af86e8281ea3"
down_revision: str | None = "1b7d4a90c6e5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "model_versions",
        sa.Column("weights_kind", sa.Text(), server_default="full", nullable=False),
    )
    op.add_column("model_versions", sa.Column("base_model", sa.Text(), nullable=True))
    op.create_check_constraint(
        "ck_model_versions_weights_kind",
        "model_versions",
        "weights_kind IN ('full', 'adapter', 'pulled')",
    )
    op.create_check_constraint(
        "ck_model_versions_base_model_named",
        "model_versions",
        "weights_kind = 'full' OR base_model IS NOT NULL",
    )


def downgrade() -> None:
    op.drop_constraint("ck_model_versions_base_model_named", "model_versions", type_="check")
    op.drop_constraint("ck_model_versions_weights_kind", "model_versions", type_="check")
    op.drop_column("model_versions", "base_model")
    op.drop_column("model_versions", "weights_kind")
