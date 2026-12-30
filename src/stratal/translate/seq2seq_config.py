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
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

VRAM_ESTIMATE_MB = 3260.0
"""Rule 22 as measured (Addendum C9, ``job_0329``): the LoRA's reserved peak at batch 16 and
128 tokens with the defaults, 3,169 MiB, plus 90 MiB of CUDA context, as NFR-1 counts it.
S-17's 2,700 counted the allocated peak (2,486 MiB), which is 17 % below the reserved one."""
VRAM_PER_TRAINABLE_BYTES = 47
"""C9 (``job_0330``): rank 64 with feed-forward targets, 7.47 M more trainable parameters,
reserved 334 MiB more: about 47 bytes each (weights, gradients, AdamW and LoRA activations)."""
DEFAULT_TRAINABLE = 1_179_648
"""Rank 16 on every attention of opus-mt's 6 + 6 layers: the default the estimate starts from."""


def lora_vram_mb(trainable: int, family: str = "marian") -> float:
    """C8, C9, D3: a translation LoRA's peak on the card at its family's default batch and
    128 tokens, plus each trainable parameter beyond the measured default's."""
    row = FAMILIES[family]
    extra = max(0, trainable - row.default_trainable) * VRAM_PER_TRAINABLE_BYTES / 2**20
    return round(row.vram_mb + extra, 1)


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
    "label_smoothing": 0.1,
    "schedule": "cosine",
    "weight_decay": 0.01,
}
"""Rule 29's settings where they differ from the LoRA's; used when the request leaves them out.
``weight_decay`` 0.01 is PyTorch's AdamW default, which the scratch run had before it was a
field (ADR-0028 As built)."""
LORA_MAX_EPOCHS = 10
SCRATCH_ARCHITECTURE = "TinySeq2Seq"
SCRATCH_NAME = "Seq2seq from scratch"
"""Rule 25: the scratch lineage's name; the dataset follows it on SCR-11."""
MAX_POSITIONS = 512
"""``tiny.MAX_POSITIONS``, here without PyTorch."""


TargetGroup = Literal["self_attn", "cross_attn", "feed_forward"]
DEFAULT_TARGETS: tuple[TargetGroup, ...] = ("self_attn", "cross_attn")
"""Addendum C10: every attention, self and cross, as before it was a field."""


@dataclass(frozen=True)
class Family:
    name: str
    role: str
    """The allow-list role of the bases it adapts."""
    target_modules: tuple[str, ...]
    """The modules LoRA wraps by default: every attention's projections, self and cross."""
    display: str
    groups: dict[str, tuple[str, ...]]
    """Addendum C11: each target group's module names, as PEFT matches them (a name, or the
    end of one after a dot)."""
    base: str = ""
    """Addendum D1: the one allow-listed base, when the family has one; MarianMT's base
    follows from the direction instead (rule 1)."""
    weights: str = "fp32"
    """The frozen base's precision on the card."""
    max_batch: int = 16
    default_batch: int = 16
    vram_mb: float = 0.0
    """The run's peak at ``default_batch`` and 128 tokens with the default targets, NFR-1
    counting: measured (C9), or S-17b's allocated peak plus a margin until measured (D3)."""
    default_trainable: int = 0
    """Trainable parameters at rank 16 on every attention: where ``vram_mb`` was measured."""
    step_seconds: float = 0.094
    """A step at ``default_batch`` and 128 tokens on this card."""


_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "out_proj")
_GROUPS = {
    "self_attn": tuple(f"self_attn.{m}" for m in _PROJECTIONS),
    "cross_attn": tuple(f"encoder_attn.{m}" for m in _PROJECTIONS),
    "feed_forward": ("fc1", "fc2"),
}
"""MarianMT and NLLB (M2M-100) name their layers alike (Addendum D1)."""
_T5_PROJECTIONS = ("q", "k", "v", "o")
_T5_GROUPS = {
    "self_attn": ("SelfAttention.q", "SelfAttention.k", "SelfAttention.v", "SelfAttention.o"),
    "cross_attn": (
        "EncDecAttention.q",
        "EncDecAttention.k",
        "EncDecAttention.v",
        "EncDecAttention.o",
    ),
    "feed_forward": ("wi", "wi_0", "wi_1", "wo"),
}
FAMILIES: dict[str, Family] = {
    "marian": Family(
        "marian",
        "translator",
        _PROJECTIONS,
        "MarianMT",
        _GROUPS,
        vram_mb=3260.0,  # C9, job_0329
        default_trainable=1_179_648,
        step_seconds=0.094,
    ),
    "nllb": Family(
        "nllb",
        "translator",
        _PROJECTIONS,
        "NLLB-200",
        _GROUPS,
        base="nllb-200-distilled-600m",
        weights="bf16",
        max_batch=4,
        default_batch=4,
        vram_mb=4490.0,  # C9, D3: job_0336, 4,401 MiB reserved + 90 context (S-17b: 3,032 alloc.)
        default_trainable=4_718_592,
        step_seconds=0.163,  # job_0336's mean (S-17b: 0.105)
    ),
    "t5": Family(
        "t5",
        "seq2seq_base",
        _T5_PROJECTIONS,
        "T5 / Flan-T5",
        _T5_GROUPS,
        weights="bf16",
        max_batch=8,
        default_batch=8,
        vram_mb=2800.0,
        default_trainable=1_769_472,
        step_seconds=0.12,
    ),
    "bart": Family(
        "bart",
        "seq2seq_base",
        _PROJECTIONS,
        "BART",
        _GROUPS,
        weights="bf16",
        max_batch=8,
        default_batch=8,
        vram_mb=3100.0,
        default_trainable=2_359_296,
        step_seconds=0.13,
    ),
}
"""Rule 17: one row per family; MarianMT first (K1), NLLB second (Addendum D1)."""
NLLB_DEFAULTS: dict[str, Any] = {"batch_size": 4}
"""Addendum D3: NLLB's own defaults, used when the request leaves them out."""


def modules_for(family: Family, groups: Sequence[str]) -> list[str]:
    """The module names LoRA wraps for the chosen target groups (Addendum C10, C11)."""
    return [name for group in groups for name in family.groups[group]]


def lora_parameters(
    groups: Sequence[str],
    *,
    rank: int,
    width: int,
    feed_forward: int,
    encoder_layers: int,
    decoder_layers: int,
) -> int:
    """A Marian LoRA's trainable parameters: rank × (in + out) for each wrapped matrix.
    Self-attention is in both stacks, cross-attention in the decoder, ``fc1`` and ``fc2``
    in both."""
    per = {
        "self_attn": 4 * 2 * width * (encoder_layers + decoder_layers),
        "cross_attn": 4 * 2 * width * decoder_layers,
        "feed_forward": 2 * (width + feed_forward) * (encoder_layers + decoder_layers),
    }
    return rank * sum(per[g] for g in groups)


def family_of(role: str) -> Family | None:
    """The family a base of this role is adapted by, when its direction picks the base:
    MarianMT's (rule 17). NLLB is chosen by name (Addendum D1)."""
    return next((f for f in FAMILIES.values() if f.role == role and not f.base), None)


class Seq2SeqConfig(BaseModel):
    """Settings for a seq2seq run (rule 18; Addendum C10). Every field is stored with the run
    (NFR-4). Fixed, not fields: fp32 weights, AdamW (betas 0.9 and 0.98 from scratch).
    Each field added by Addendum C defaults to what the run did before, so a run with
    defaults trains as it did."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        # SCR-09's form reads these: a field's schema has one default and one maximum.
        json_schema_extra={
            "scratch_defaults": SCRATCH_DEFAULTS,
            "nllb_defaults": NLLB_DEFAULTS,
            "lora_max_epochs": LORA_MAX_EPOCHS,
        },
    )

    method: Literal["lora", "scratch"] = Field(
        default="lora",
        description="lora: an adapter on the pulled MarianMT base. scratch: a small "
        "Transformer from random weights with the base's tokenizer (EVAL-1.4).",
    )
    family: Literal["marian", "nllb", "t5", "bart"] = Field(
        default="marian",
        description="The base a LoRA adapts: MarianMT for the split's direction, NLLB-200 "
        "for any pair of its languages, or an approved external T5/BART seq2seq_base.",
    )
    base: str | None = Field(
        default=None,
        description="Optional external seq2seq_base name (for t5/bart families, RUN-1.12).",
    )
    rank: int = Field(default=16, ge=1, le=64, description="LoRA rank (S-17: 16).")
    alpha: int = Field(default=16, ge=1, le=256, description="LoRA's scale is alpha / rank.")
    target_modules: list[TargetGroup] = Field(
        default=list(DEFAULT_TARGETS),  # a value, not a factory: the schema shows it (UI-2.3)
        min_length=1,
        description="Where LoRA goes: self-attention, cross-attention, the feed-forward layers.",
    )
    layers: int = Field(default=4, ge=1, le=8, description="Layers each side (from scratch).")
    width: Literal[128, 256, 512] = Field(default=256, description="Model width (from scratch).")
    heads: int = Field(default=4, ge=1, le=16, description="Must divide the width (from scratch).")
    label_smoothing: float = Field(
        default=0.0, ge=0.0, le=0.3, description="The training loss's smoothing; 0 is none."
    )
    dropout: float = Field(
        default=0.0,
        ge=0.0,
        le=0.5,
        description="LoRA dropout, or the model's own from scratch.",
    )
    learning_rate: float = Field(
        default=5e-4,
        ge=1e-6,
        le=1e-2,
        description="AdamW's rate after the warm-up.",
    )
    warmup_steps: int = Field(
        default=100, ge=0, le=10_000, description="Steps of linear warm-up from zero."
    )
    schedule: Literal["constant", "linear", "cosine"] = Field(
        default="constant", description="After the warm-up: constant, or down to zero."
    )
    weight_decay: float = Field(default=0.0, ge=0.0, le=0.1, description="AdamW's weight decay.")
    accumulate: int = Field(default=1, ge=1, le=64, description="Batches per optimizer update.")
    grad_clip: float = Field(
        default=1.0, ge=0.0, le=10.0, description="Gradient norm clip; 0 turns it off."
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
    epochs: int = Field(default=1, ge=1, le=50, description="Passes over the train pairs.")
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
    init_from: str | None = Field(
        default=None,
        description="An adapter version trained here to continue (RUN-1.10.AC4); none starts "
        "from the downloaded base.",
    )

    @model_validator(mode="before")
    @classmethod
    def _scratch_defaults(cls, data: Any) -> Any:
        """Rule 29: a scratch run's own defaults for the fields the request leaves out."""
        if isinstance(data, dict):
            fields = cast(dict[str, Any], data)
            if fields.get("method") == "scratch":
                return {**SCRATCH_DEFAULTS, **fields}
            if fields.get("family") == "nllb":
                return {**NLLB_DEFAULTS, **fields}
        return cast(Any, data)

    @field_validator("heads")
    @classmethod
    def _heads_divide_the_width(cls, heads: int, info: ValidationInfo) -> int:
        width = info.data.get("width")
        if info.data.get("method") == "scratch" and width is not None and width % heads:
            raise ValueError(f"{heads} heads do not divide the width, {width}.")
        return heads

    @field_validator("target_modules")
    @classmethod
    def _targets_once(cls, groups: list[str]) -> list[str]:
        if len(set(groups)) != len(groups):
            raise ValueError("Each target group once.")
        return groups

    @field_validator("batch_size")
    @classmethod
    def _family_batch(cls, batch: int, info: ValidationInfo) -> int:
        family = FAMILIES.get(str(info.data.get("family", "marian")))
        if family is not None and info.data.get("method") == "lora" and batch > family.max_batch:
            raise ValueError(
                f"{family.display} takes at most {family.max_batch} pairs a step on this card."
            )
        return batch

    @model_validator(mode="after")
    def _scratch_is_marian_tokenized(self) -> "Seq2SeqConfig":
        if self.method == "scratch" and self.family != "marian":
            raise ValueError("A model from scratch uses MarianMT's tokenizer (rule 25).")
        return self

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
    base: str  # type: ignore[assignment]
    """The allow-list name of the base, e.g. ``opus-mt-en-hi``."""
    source_lang: str
    target_lang: str
    prefix: str = ""
    """A multi-target base's target tag, prepended to every source (``>>kan<< ``)."""


def steps_for(train_rows: int, batch_size: int, epochs: int) -> int:
    """Rule 19: an epoch is ``train_rows // batch_size`` steps; leftovers are not used in it."""
    return (train_rows // batch_size) * epochs


def lr_at(
    step: int,
    *,
    learning_rate: float,
    warmup_steps: int,
    cosine_total: int | None = None,
    schedule: str = "constant",
    total: int | None = None,
) -> float:
    """Rule 18: linear warm-up from zero over ``warmup_steps``, then constant. ``schedule``
    ``cosine`` (rule 29) or ``linear`` (Addendum C10) then falls to zero at step ``total``;
    ``cosine_total`` is the cosine's ``total``, as rule 29 first wrote it."""
    if cosine_total is not None:
        schedule, total = "cosine", cosine_total
    if step < warmup_steps:
        return learning_rate * (step + 1) / warmup_steps
    if schedule == "constant" or total is None or total <= warmup_steps:
        return learning_rate
    done = min(1.0, (step - warmup_steps) / (total - warmup_steps))
    if schedule == "linear":
        return learning_rate * (1.0 - done)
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
