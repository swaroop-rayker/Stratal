"""The translation report (TRANS-1.2, EVAL-1.4)

ADR-0028 rule 32: ``translate_compare`` joins the report kinds. The report is an
``eval_reports`` row on the split, with ``model_version_id`` the newest system compared.

Revision ID: 7e1c5a93b2d4
Revises: d28a0b752842
Create Date: 2026-12-12 16:20:00
"""

from collections.abc import Sequence

from alembic import op

revision: str = "7e1c5a93b2d4"
down_revision: str | None = "d28a0b752842"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

KINDS = "'phase1_dataset', 'retrieval', 'caption_compare', 'img_compare'"


def upgrade() -> None:
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint(
        "ck_eval_reports_kind", "eval_reports", f"kind IN ({KINDS}, 'translate_compare')"
    )


def downgrade() -> None:
    op.execute("DELETE FROM eval_reports WHERE kind = 'translate_compare'")
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint("ck_eval_reports_kind", "eval_reports", f"kind IN ({KINDS})")
