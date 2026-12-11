"""What an NLLB translation job runs (TRANS-1.1, ADR-0028 rules 3 to 5 and Addendum A).

``TranslateStageConfig`` is the ``translate`` stage's config with every value resolved (the
source detected when the request gave none), so the job's record translates the same text
the same way again (NFR-4).
"""

import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from stratal.translate.pairs import MAX_CHARS, NLLB

Language = Literal["en", "hi", "kn"]
Engine = Literal["fast", "better"]
"""*Fast* is MarianMT in ``inference``; *Better* is this job (Addendum A1)."""

VRAM_ESTIMATE_MB = 2400.0
"""Addendum A2: the lease estimate (S-17b: 2,059 MiB allocated at beam 4)."""


class TranslateStageConfig(BaseModel):
    """The ``translate`` stage's config."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1, max_length=MAX_CHARS)
    source: Language
    target: Language
    detected: bool = Field(description="True when the source was found from the script.")
    session_id: str | None = Field(
        default=None, description="The conversation it answers, for the job page's link."
    )
    model: str = NLLB


def translated_path(data_dir: Path, job_id: str) -> Path:
    """Where the ``translate`` stage leaves its result for ``api`` (removed once read)."""
    return data_dir / "translated" / f"{job_id}.json"


def write_translated(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.part")
    staging.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    os.replace(staging, path)


def read_translated(data_dir: Path, job_id: str) -> dict[str, Any] | None:
    try:
        return json.loads(translated_path(data_dir, job_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
