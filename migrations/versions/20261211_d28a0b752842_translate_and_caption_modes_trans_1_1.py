"""Chat's *Translate* and *Caption* modes (TRANS-1.1, UI-1.1)

ADR-0028 rules 33 and 34: ``translate`` and ``caption`` join the modes of a message and the
kinds of a request. No table changes: a translation is the message's text and its
``details.translation``.

Revision ID: d28a0b752842
Revises: 9c1d2e4f6a7b
Create Date: 2026-12-11 18:00:00
"""

from collections.abc import Sequence

from alembic import op

revision: str = "d28a0b752842"
down_revision: str | None = "9c1d2e4f6a7b"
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
    _checks("'auto', 'llm', 'rag', 'images', 'generate', 'translate', 'caption'")


def downgrade() -> None:
    """The new modes' messages and requests have no mode in the older schema, so they go."""
    op.execute("DELETE FROM chat_messages WHERE mode IN ('translate', 'caption')")
    op.execute("DELETE FROM inference_requests WHERE kind IN ('translate', 'caption')")
    _checks("'auto', 'llm', 'rag', 'images', 'generate'")
