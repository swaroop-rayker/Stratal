"""The image LoRA's before/after report (IMG-1.3)

ADR-0026 rule 25: ``img_compare`` joins the report kinds, and ``eval_reports`` gains
``model_version_id``, the adapter the report compares with its base (deleted with it).

Revision ID: f4a3736582d4
Revises: 2be625efe0df
Create Date: 2026-12-04 11:44:43
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "f4a3736582d4"
down_revision: str | None = "2be625efe0df"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

KINDS = "'phase1_dataset', 'retrieval', 'caption_compare'"


def upgrade() -> None:
    op.add_column("eval_reports", sa.Column("model_version_id", sa.Text(), nullable=True))
    op.create_foreign_key(
        "fk_eval_reports_model_version",
        "eval_reports",
        "model_versions",
        ["model_version_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint(
        "ck_eval_reports_kind", "eval_reports", f"kind IN ({KINDS}, 'img_compare')"
    )


def downgrade() -> None:
    op.execute("DELETE FROM eval_reports WHERE kind = 'img_compare'")
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint("ck_eval_reports_kind", "eval_reports", f"kind IN ({KINDS})")
    op.drop_constraint("fk_eval_reports_model_version", "eval_reports", type_="foreignkey")
    op.drop_column("eval_reports", "model_version_id")
