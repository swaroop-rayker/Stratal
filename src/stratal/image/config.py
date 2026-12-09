"""What a generation request may ask for (IMG-1.1, ADR-0026 rule 2).

``GenerateRequest`` is the API's body; ``GenerateStageConfig`` is what the ``generate``
stage runs, with every value resolved (the seed drawn), so the job's record makes the
same images again (NFR-4, OC-22).
"""

import secrets

from pydantic import BaseModel, ConfigDict, Field

from stratal.image.generate import MAX_IMAGES

BASE = "sd-1.5"
"""The only ``image_gen`` model on the allow-list (K1)."""
SCHEDULER = "dpm_solver_pp"
"""DPM-Solver++ (diffusers' ``DPMSolverMultistepScheduler``), not a field (rule 2)."""
SEED_MAX = 2**31 - 1


class GenerateRequest(BaseModel):
    """``POST /generations``."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=1000)
    negative_prompt: str = Field(default="", max_length=1000)
    seed: int | None = Field(
        default=None, ge=0, le=SEED_MAX, description="Drawn and stored when left out."
    )
    images: int = Field(default=1, ge=1, le=MAX_IMAGES)
    steps: int = Field(default=25, ge=10, le=50)
    guidance: float = Field(default=7.5, ge=1.0, le=15.0)
    size: int = Field(default=512, ge=512, le=512, description="512 only in M14.")
    adapter_version_id: str | None = Field(
        default=None, description="A trained adapter version on SD 1.5 (rule 6)."
    )
    session_id: str | None = Field(
        default=None, description="The chat session it belongs to, if any (rule 27)."
    )


class GenerateStageConfig(BaseModel):
    """The ``generate`` stage's config: the request resolved, and its ``generations`` row."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    generation_id: str
    prompt: str
    negative_prompt: str
    seed: int
    images: int
    steps: int
    guidance: float
    size: int
    scheduler: str = SCHEDULER
    base: str = BASE
    adapter_version_id: str | None = None


def draw_seed() -> int:
    return secrets.randbelow(SEED_MAX + 1)


def new_generation_id() -> str:
    return f"gen_{secrets.token_hex(6)}"


def vram_estimate_mb(images: int) -> float:
    """S-14: 3,326 MiB at one image, 4,252 MiB at four (NFR-1 counting), rounded up."""
    return 3400.0 + (images - 1) * 300.0
