"""A seq2seq run's settings and the model families it adapts (TRANS-1.2, EVAL-1.4; ADR-0028
rules 15 to 18, 22 and 25 to 29).

``Seq2SeqConfig`` is the request's ``seq2seq`` field and SCR-09's form; ``Seq2SeqStageConfig``
is what the ``seq2seq`` stage runs, with the seed drawn, the split version, and the base and
direction fixed from the version's language pair, so the run's record trains the same way
again (NFR-4, OC-27).

The family table (rule 17) is the generic part: a family names the bases it adapts (by the
allow-list's role), the modules LoRA wraps, and how its model and tokenizer load. MarianMT is
its first row; M16 adds others as rows, not code paths.

``method: scratch`` (EVAL-1.4) trains :class:`~stratal.translate.tiny.TinySeq2Seq` from
random weights with the base's tokenizer instead; its defaults differ (rule 29) and are
filled in when the request leaves them out.
"""

import math
from dataclasses import dataclass
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

VRAM_ESTIMATE_MB = 2700.0
"""Rule 22: S-17's 2,486 MiB allocated at batch 16 and 128 tokens, plus the CUDA context."""
STEP_SECONDS = 0.094
"""S-17: the median step at batch 16 and 128 tokens on this card (SCR-09's estimate)."""
VALIDATION_PAIRS = 500
"""Rule 20: validation loss on at most this many validation pairs."""
SCRATCH_VRAM_ESTIMATE_MB = 2800.0
"""Rule 29: S-17b's scratch run at batch 16 and 128 tokens, with the CUDA context."""
SCRATCH_STEP_SECONDS = 0.066
"""S-17b: the scratch model's median step at batch 16 and 128 tokens on this card."""
SCRATCH_DEFAULTS: dict[str, Any] = {
    "learning_rate": 7e-4,
    "warmup_steps": 400,
    "epochs": 5,
    "dropout": 0.1,
}
"""Rule 29's settings where they differ from the LoRA's; used when the request leaves them out."""
LORA_MAX_EPOCHS = 10
SCRATCH_ARCHITECTURE = "TinySeq2Seq"
SCRATCH_NAME = "Seq2seq from scratch"
"""Rule 25: the scratch lineage's name; the dataset follows it on SCR-11."""
MAX_POSITIONS = 512
"""``tiny.MAX_POSITIONS``, here without PyTorch."""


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

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        # SCR-09's form reads these: a field's schema has one default and one maximum.
        json_schema_extra={
            "scratch_defaults": SCRATCH_DEFAULTS,
            "lora_max_epochs": LORA_MAX_EPOCHS,
        },
    )

    method: Literal["lora", "scratch"] = Field(
        default="lora",
        description="lora: an adapter on the pulled MarianMT base. scratch: a small "
        "Transformer from random weights with the base's tokenizer (EVAL-1.4).",
    )
    rank: Literal[4, 8, 16, 32] = Field(
        default=16, description="LoRA rank (S-17: 16). Not used from scratch."
    )
    alpha: int = Field(
        default=16, ge=1, le=128, description="LoRA's scale is alpha / rank. Not used from scratch."
    )
    layers: int = Field(
        default=4, ge=1, le=8, description="From scratch: layers each side · default 4."
    )
    width: Literal[128, 256, 512] = Field(default=256, description="From scratch: 128, 256 or 512.")
    heads: int = Field(default=4, ge=1, le=16, description="From scratch: must divide the width.")
    label_smoothing: float = Field(
        default=0.1, ge=0.0, le=0.3, description="From scratch: the training loss's smoothing."
    )
    dropout: float = Field(
        default=0.0,
        ge=0.0,
        le=0.5,
        description="LoRA dropout; the model's own from scratch (default 0.1).",
    )
    learning_rate: float = Field(
        default=5e-4,
        ge=1e-6,
        le=1e-2,
        description="AdamW's rate after the warm-up (from scratch: 7e-4, then cosine).",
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
    epochs: int = Field(
        default=1, ge=1, le=50, description="Passes over the train pairs (LoRA: at most 10)."
    )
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

    @model_validator(mode="before")
    @classmethod
    def _scratch_defaults(cls, data: Any) -> Any:
        """Rule 29: a scratch run's own defaults for the fields the request leaves out."""
        if isinstance(data, dict):
            fields = cast(dict[str, Any], data)
            if fields.get("method") == "scratch":
                return {**SCRATCH_DEFAULTS, **fields}
        return cast(Any, data)

    @field_validator("heads")
    @classmethod
    def _heads_divide_the_width(cls, heads: int, info: ValidationInfo) -> int:
        width = info.data.get("width")
        if info.data.get("method") == "scratch" and width is not None and width % heads:
            raise ValueError(f"{heads} heads do not divide the width, {width}.")
        return heads

    @field_validator("epochs")
    @classmethod
    def _lora_epochs(cls, epochs: int, info: ValidationInfo) -> int:
        if info.data.get("method") == "lora" and epochs > LORA_MAX_EPOCHS:
            raise ValueError(f"A LoRA run has at most {LORA_MAX_EPOCHS} epochs.")
        return epochs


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


def lr_at(
    step: int, *, learning_rate: float, warmup_steps: int, cosine_total: int | None = None
) -> float:
    """Rule 18: linear warm-up from zero over ``warmup_steps``, then constant. With
    ``cosine_total`` (rule 29, from scratch): after the warm-up the rate falls along a half
    cosine to zero at step ``cosine_total``."""
    if step < warmup_steps:
        return learning_rate * (step + 1) / warmup_steps
    if cosine_total is None or cosine_total <= warmup_steps:
        return learning_rate
    done = min(1.0, (step - warmup_steps) / (cosine_total - warmup_steps))
    return learning_rate * 0.5 * (1.0 + math.cos(math.pi * done))


@dataclass(frozen=True)
class ScratchSize:
    parameters: int
    embedding: int
    """The tied embedding's share: most of the model at this size (rule 25)."""


def scratch_size(vocab: int, layers: int, width: int) -> ScratchSize:
    """The scratch model's parameters, counted as ``tiny.TinySeq2Seq`` builds them: a tied
    embedding, learned positions, per encoder layer self-attention, feed-forward (4 × width)
    and two layer norms; per decoder layer also cross-attention and a third norm; two final
    norms. Attention is ``in_proj`` (3E × E + 3E) and ``out_proj`` (E × E + E)."""
    attention = 4 * width * width + 4 * width
    feed_forward = 8 * width * width + 5 * width
    norm = 2 * width
    encoder = attention + feed_forward + 2 * norm
    decoder = 2 * attention + feed_forward + 3 * norm
    embedding = vocab * width
    total = embedding + MAX_POSITIONS * width + layers * (encoder + decoder) + 2 * norm
    return ScratchSize(total, embedding)


def lineage_spec(
    method: str, family: str, base: str, revision: str, source_lang: str, target_lang: str
) -> dict[str, Any]:
    """The lineage's key (rules 21 and 25): the stage's, and ``POST /jobs/validate``'s before
    the run. A scratch model is keyed by its tokenizer, not a base it adapts."""
    direction = f"{source_lang}>{target_lang}"
    if method == "scratch":
        return {
            "name": "seq2seq-scratch",
            "architecture": SCRATCH_ARCHITECTURE,
            "tokenizer": base,
            "revision": revision,
            "direction": direction,
        }
    return {
        "name": "seq2seq-lora",
        "family": family,
        "base": base,
        "revision": revision,
        "direction": direction,
    }
