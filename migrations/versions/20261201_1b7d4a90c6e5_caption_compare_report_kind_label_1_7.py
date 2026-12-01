"""A third report kind, ``caption_compare``: raw against refined captions (LABEL-1.7, ADR-0025
rule 19)

Revision ID: 1b7d4a90c6e5
Revises: 9c2f5e71ab04
Create Date: 2026-12-01 21:00:00
"""

from collections.abc import Sequence

from alembic import op

revision: str = "1b7d4a90c6e5"
down_revision: str | None = "9c2f5e71ab04"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint(
        "ck_eval_reports_kind",
        "eval_reports",
        "kind IN ('phase1_dataset', 'retrieval', 'caption_compare')",
    )


def downgrade() -> None:
    op.execute("DELETE FROM eval_reports WHERE kind = 'caption_compare'")
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint(
        "ck_eval_reports_kind", "eval_reports", "kind IN ('phase1_dataset', 'retrieval')"
    )
