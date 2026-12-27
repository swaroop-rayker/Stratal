"""Held-out language model evaluation reports (EVAL-1.7, ADR-0031 §4)

Adds ``lm_eval`` to ``eval_reports.kind`` check constraint.

Revision ID: 9a4b7c81e3f0
Revises: 5def2ea0eeac
Create Date: 2026-12-26 23:10:00
"""

from collections.abc import Sequence

from alembic import op

revision: str = "9a4b7c81e3f0"
down_revision: str | None = "5def2ea0eeac"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

KINDS = "'phase1_dataset', 'retrieval', 'caption_compare', 'img_compare', 'translate_compare'"


def upgrade() -> None:
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint(
        "ck_eval_reports_kind", "eval_reports", f"kind IN ({KINDS}, 'lm_eval')"
    )


def downgrade() -> None:
    op.execute("DELETE FROM eval_reports WHERE kind = 'lm_eval'")
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint("ck_eval_reports_kind", "eval_reports", f"kind IN ({KINDS})")
