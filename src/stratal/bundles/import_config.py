"""The import job's stage config (IMG-1.4, REG-1.8, ADR-0027 Addendum A, ADR-0035)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

ImportSource = Literal["upload", "drop_folder", "remote_folder"]


class ImportStageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    remote_run_id: str
    upload: str
    """Relative path under data_dir (upload/drop_folder zip), or folder name under remote_dir."""
    source: ImportSource = "upload"
    """How it arrived: HTTP upload, drop folder (.\\imports\\), or in-place folder (.\\remote\\)."""
    dropped: str | None = None
    """The dropped file's or folder's name, when it came from a folder ingress."""
