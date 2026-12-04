"""The before/after report's settings (IMG-1.3, ADR-0026 rule 23), apart from its stage so the
stage registry can name them without importing the stage."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ImgCompareConfig(BaseModel):
    """The report's settings (K7, rule 23); every field is stored with the report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["img_compare"] = "img_compare"
    adapter_version_id: str
    prompts: int = Field(default=100, ge=1, le=100, description="Test captions, by row key.")
    seeds: int = Field(default=2, ge=1, le=4, description="Seeds per caption.")
    seed: int = Field(default=0, ge=0, le=2**31 - 4, description="The first seed.")
    steps: int = Field(default=25, ge=10, le=50)
    guidance: float = Field(default=7.5, ge=1.0, le=15.0)
    size: Literal[512] = 512
