"""A seq2seq run's settings and the model families it adapts (TRANS-1.2; ADR-0028 rules 15
to 18 and 22).

``Seq2SeqConfig`` is the request's ``seq2seq`` field and SCR-09's form; ``Seq2SeqStageConfig``
is what the ``seq2seq`` stage runs, with the seed drawn, the split version, and the base and
direction fixed from the version's language pair, so the run's record trains the same way
again (NFR-4, OC-27).

The family table (rule 17) is the generic part: a family names the bases it adapts (by the
allow-list's role), the modules LoRA wraps, and how its model and tokenizer load. MarianMT is
its first row; M16 adds others as rows, not code paths.
"""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

VRAM_ESTIMATE_MB = 2700.0
"""Rule 22: S-17's 2,486 MiB allocated at batch 16 and 128 tokens, plus the CUDA context."""
STEP_SECONDS = 0.094
"""S-17: the median step at batch 16 and 128 tokens on this card (SCR-09's estimate)."""
VALIDATION_PAIRS = 500
"""Rule 20: validation loss on at most this many validation pairs."""


@dataclass(frozen=True)
class Family:
    name: str
    role: str
    """The allow-list role of the bases it adapts."""
    target_modules: tuple[str, ...]
    """The modules LoRA wraps: every attention's projections, self and cross."""
    display: str


FAMILIES: dict[str, Family] = {
    "marian": Family(
        "marian", "translator", ("q_proj", "k_proj", "v_proj", "out_proj"), "MarianMT"
    ),
}
"""Rule 17: one row per family; MarianMT first (K1: M16 extends it)."""


def family_of(role: str) -> Family | None:
    return next((f for f in FAMILIES.values() if f.role == role), None)


class Seq2SeqConfig(BaseModel):
    """Settings for a seq2seq run (rule 18). Every field is stored with the run (NFR-4).
    Fixed, not fields: LoRA on every attention projection, fp32, AdamW without weight decay,
    gradient clipping at 1.0, a constant rate after the warm-up."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["lora"] = Field(
        default="lora",
        description="lora: an adapter on the pulled MarianMT base. (A model from scratch, "
        "EVAL-1.4, comes with part 3.)",
    )
    rank: Literal[4, 8, 16, 32] = Field(default=16, description="LoRA rank (S-17: 16).")
    alpha: int = Field(default=16, ge=1, le=128, description="LoRA's scale is alpha / rank.")
    dropout: float = Field(default=0.0, ge=0.0, le=0.5, description="LoRA dropout.")
    learning_rate: float = Field(
        default=5e-4, ge=1e-6, le=1e-2, description="AdamW's rate after the warm-up."
    )
    warmup_steps: int = Field(
        default=100, ge=0, le=10_000, description="Steps of linear warm-up from zero."
    )
    batch_size: int = Field(
        default=16,
        ge=1,
        le=16,
        description="Pairs per step; at most 16 (S-17: 32 at 128 tokens spilled past 6 GB).",
    )
    max_tokens: int = Field(
        default=128,
        ge=32,
        le=256,
        description="Tokens per side; longer pairs are cut, and the run counts them.",
    )
    epochs: int = Field(default=1, ge=1, le=10, description="Passes over the train pairs.")
    validate_every_steps: int = Field(
        default=500, ge=50, le=10_000, description="Validation loss on up to 500 pairs."
    )
    checkpoint_every_steps: int = Field(
        default=1000, ge=100, le=100_000, description="A checkpoint every this many steps."
    )
    checkpoint_every_s: int = Field(
        default=300, ge=60, le=3600, description="And whenever this many seconds pass."
    )
    seed: int | None = Field(
        default=None, ge=0, le=2**31 - 1, description="Drawn and stored when left out."
    )


class Seq2SeqStageConfig(Seq2SeqConfig):
    """What the ``seq2seq`` stage runs: the request resolved."""

    seed: int = Field(ge=0, le=2**31 - 1)  # type: ignore[assignment]
    split_version_id: str
    family: str = "marian"
    base: str
    """The allow-list name of the base, e.g. ``opus-mt-en-hi``."""
    source_lang: str
    target_lang: str
    prefix: str = ""
    """A multi-target base's target tag, prepended to every source (``>>kan<< ``)."""


def steps_for(train_rows: int, batch_size: int, epochs: int) -> int:
    """Rule 19: an epoch is ``train_rows // batch_size`` steps; leftovers are not used in it."""
    return (train_rows // batch_size) * epochs


def lr_at(step: int, *, learning_rate: float, warmup_steps: int) -> float:
    """Rule 18: linear warm-up from zero over ``warmup_steps``, then constant."""
    if warmup_steps <= 0:
        return learning_rate
    return learning_rate * min(1.0, (step + 1) / warmup_steps)
