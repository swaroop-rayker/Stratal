"""M18 generative evaluation reports and scratch model sampling (EVAL-1.8, IMG-1.5, ADR-0032)

Adds ``gen_eval`` to ``eval_reports.kind`` check constraint and nullable
``model_version_id``, ``sampler``, and ``class_label`` columns to ``generations``.

Revision ID: c3f8a21d9e40
Revises: 9a4b7c81e3f0
Create Date: 2026-12-27 15:05:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c3f8a21d9e40"
down_revision: str | None = "9a4b7c81e3f0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD_KINDS = (
    "'phase1_dataset', 'retrieval', 'caption_compare', "
    "'img_compare', 'translate_compare', 'lm_eval'"
)


def upgrade() -> None:
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint(
        "ck_eval_reports_kind", "eval_reports", f"kind IN ({OLD_KINDS}, 'gen_eval')"
    )
    op.add_column(
        "generations",
        sa.Column(
            "model_version_id",
            sa.Text(),
            sa.ForeignKey("model_versions.id", ondelete="SET NULL"),
            nullable=True,
        ),
    )
    op.add_column("generations", sa.Column("sampler", sa.Text(), nullable=True))
    op.add_column("generations", sa.Column("class_label", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("generations", "class_label")
    op.drop_column("generations", "sampler")
    op.drop_column("generations", "model_version_id")
    op.execute("DELETE FROM eval_reports WHERE kind = 'gen_eval'")
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint("ck_eval_reports_kind", "eval_reports", f"kind IN ({OLD_KINDS})")
