"""M19b hybrid VLM dual-modality evaluation reports (EVAL-1.10, ADR-0033 Addendum A).

Revision ID: b9e4d12a7c31
Revises: f7a9c12e4b80
Create Date: 2026-12-29
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "b9e4d12a7c31"
down_revision: str | Sequence[str] | None = "f7a9c12e4b80"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_OLD = (
    "kind IN ('phase1_dataset', 'retrieval', 'caption_compare', 'img_compare', "
    "'translate_compare', 'lm_eval', 'gen_eval', 'dense_eval', 'multimodal_eval')"
)
_NEW = (
    "kind IN ('phase1_dataset', 'retrieval', 'caption_compare', 'img_compare', "
    "'translate_compare', 'lm_eval', 'gen_eval', 'dense_eval', 'multimodal_eval', "
    "'hybrid_eval')"
)


def upgrade() -> None:
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint("ck_eval_reports_kind", "eval_reports", _NEW)


def downgrade() -> None:
    op.drop_constraint("ck_eval_reports_kind", "eval_reports", type_="check")
    op.create_check_constraint("ck_eval_reports_kind", "eval_reports", _OLD)
