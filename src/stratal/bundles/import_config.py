"""The import job's stage config (IMG-1.4, ADR-0027 rule 11)."""

from pydantic import BaseModel, ConfigDict


class ImportStageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    remote_run_id: str
    upload: str
    """The uploaded zip, relative to the data folder: ``bundles/<id>-import.zip``."""
