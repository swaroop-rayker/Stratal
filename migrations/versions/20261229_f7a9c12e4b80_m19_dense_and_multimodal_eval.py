"""M19 dense prediction & multimodal evaluation reports (EVAL-1.9, ADR-0033)

Adds ``dense_eval`` and ``multimodal_eval`` to ``eval_reports.kind`` check constraint.

Revision ID: f7a9c12e4b80
Revises: c3f8a21d9e40
Create Date: 2026-12-29 12:00:00
"""

from collections.abc import Sequence

from alembic import op

revision: str = "f7a9c12e4b80"
down_revision: str | None = "c3f8a21d9e40"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD_KINDS = (
    "'phase1_dataset', 'retrieval', 'caption_compare', "
    "'img_compare', 'translate_compare', 'lm_eval', 'gen_eval'"
)


def upgrade() -> None:
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint(
        "ck_eval_reports_kind",
        "eval_reports",
        f"kind IN ({OLD_KINDS}, 'dense_eval', 'multimodal_eval')",
    )


def downgrade() -> None:
    op.execute("DELETE FROM eval_reports WHERE kind IN ('dense_eval', 'multimodal_eval')")
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint("ck_eval_reports_kind", "eval_reports", f"kind IN ({OLD_KINDS})")
