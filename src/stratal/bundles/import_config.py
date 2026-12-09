"""The import job's stage config (IMG-1.4, ADR-0027 rule 11 and Addendum A)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

ImportSource = Literal["upload", "drop_folder"]


class ImportStageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    remote_run_id: str
    upload: str
    """The uploaded zip, relative to the data folder: ``bundles/<id>-import.zip``."""
    source: ImportSource = "upload"
    """How it arrived: ``POST /bundles/{id}/import``, or the drop folder (Addendum A3)."""
    dropped: str | None = None
    """The dropped file's name, when it came from the drop folder."""
