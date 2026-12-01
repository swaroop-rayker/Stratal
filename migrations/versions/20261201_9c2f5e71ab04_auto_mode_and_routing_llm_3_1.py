"""Chat's *Auto* mode: what chose the route, and the fallback that answered (LLM-3.1, LLM-3.2)

ADR-0025 rule 20: ``auto`` joins the modes of a message and the kinds of a request;
``inference_requests`` gains ``routed_by``, ``fallback_from`` and ``fallback_reason``.

Revision ID: 9c2f5e71ab04
Revises: 5a1c9e2f7b30
Create Date: 2026-12-01 11:20:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "9c2f5e71ab04"
down_revision: str | None = "5a1c9e2f7b30"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

CHECKS = (
    ("ck_inference_requests_kind", "inference_requests", "kind"),
    ("ck_chat_messages_mode", "chat_messages", "mode"),
)


def _checks(values: str) -> None:
    for name, table, column in CHECKS:
        op.drop_constraint(name, table, type_="check")
        op.create_check_constraint(name, table, f"{column} IN ({values})")


def upgrade() -> None:
    _checks("'auto', 'llm', 'rag', 'images'")
    for column in ("routed_by", "fallback_from", "fallback_reason"):
        op.add_column("inference_requests", sa.Column(column, sa.Text(), nullable=True))


def downgrade() -> None:
    """Auto's messages keep their text as *LLM* messages: the older schema has no other mode
    for them."""
    op.execute("UPDATE chat_messages SET mode = 'llm' WHERE mode = 'auto'")
    op.execute("UPDATE inference_requests SET kind = 'llm' WHERE kind = 'auto'")
    for column in ("fallback_reason", "fallback_from", "routed_by"):
        op.drop_column("inference_requests", column)
    _checks("'llm', 'rag', 'images'")
