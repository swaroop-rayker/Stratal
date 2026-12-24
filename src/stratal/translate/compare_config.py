"""The translation report's settings (TRANS-1.2, EVAL-1.4; ADR-0028 rules 30 to 32), apart
from its stage so the stage registry can name them without importing PyTorch."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_SYSTEMS = 4
"""Rule 30: the base and up to three adapters or scratch models."""
MAX_PAIRS = 3000
ESTIMATE_MB = 1200.0
"""MarianMT in fp16 at beam 4 (S-17: 352 MiB of VRAM), with room for long batches; the
scratch model in fp32 greedily is smaller."""
SCRATCH_BATCH = 32
"""Sentences per greedy batch for a scratch model (rule 28)."""


class TranslateCompareConfig(BaseModel):
    """What a ``translate_compare`` stage runs; every field is stored with the report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["translate_compare"] = "translate_compare"
    split_version_id: str
    base: str = Field(description="The MarianMT base, e.g. opus-mt-en-hi.")
    source_lang: str
    target_lang: str
    prefix: str = ""
    systems: list[str] = Field(
        min_length=1,
        max_length=MAX_SYSTEMS - 1,
        description="Adapter versions on the base, or models from scratch with its tokenizer "
        "(EVAL-1.4), compared with it in this order; the last is the report's own.",
    )
    max_pairs: int = Field(default=MAX_PAIRS, ge=2, le=MAX_PAIRS)
    beams: Literal[4] = Field(
        default=4,
        description="Rule 3: MarianMT's own beams, no sampling. A scratch model decodes "
        "greedily (rule 28).",
    )
