"""The drop folder for remote results (IMG-1.4.AC2, ADR-0027 Addendum A3).

``beat`` calls :meth:`DropFolder.scan` every ``imports_every_s``. A zip whose name starts with
a remote run's ID (``rr_`` + 12 hex, as the notebook names it) is taken once its size and
time have not changed between two scans (a browser still writing it is left alone). Taking
it is exactly ``POST /bundles/{id}/import``: copied to ``bundles/<id>-import.zip`` with the
200 MB cap, the same ``import`` job and the same eight checks, with ``source:
"drop_folder"``. Nothing in the file is read before the job's checks.

The dropped file is moved, never deleted: to ``processing/`` while its job runs, then to
``done/`` when the job imports it, or to ``refused/`` with ``<name>.txt`` holding the reason
and what to do. A name of an unknown or already imported run goes to ``refused/`` at once.
Any other file is left where it is.
"""

import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from stratal.db.models import Job, RemoteRun
from stratal.runtime.jobs import Enqueue

NAME = re.compile(r"(rr_[0-9a-f]{12})[^/\\]*\.zip", re.IGNORECASE)
LIMIT: int | None = None
"""ADR-0027 Addendum C2: drop-folder pickup is cap-free for local large remote results."""
PROCESSING, DONE, REFUSED = "processing", "done", "refused"
ACTIVE = frozenset({"queued", "running", "stalled", "paused"})


@dataclass
class Report:
    picked: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    """(file, import job) taken this scan."""
    moved: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    """(file, folder) moved this scan."""
    waiting: list[str] = field(default_factory=list[str])
    """Files seen but not taken yet: still changing, or their run is being imported."""


def _unique(target: Path) -> Path:
    if not target.exists():
        return target
    for n in range(1, 1000):
        candidate = target.with_name(f"{target.stem} ({n}){target.suffix}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(target)


class DropFolder:
    def __init__(
        self,
        root: Path,
        data_dir: Path,
        engine: Engine,
        enqueue: Callable[[Enqueue], None],
        notify: Callable[[str], None] = lambda job_id: None,
    ) -> None:
        self.root = root
        self.data_dir = data_dir
        self.engine = engine
        self.enqueue = enqueue
        self.notify = notify
        self._seen: dict[str, tuple[int, float]] = {}

    # ------------------------------------------------------------------ moves
    def _move(self, path: Path, folder: str, report: Report) -> Path:
        target = _unique(self.root / folder / path.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(target))
        report.moved.append((path.name, folder))
        return target

    def _refuse(self, path: Path, reason: str, detail: str, action: str, report: Report) -> None:
        target = self._move(path, REFUSED, report)
        target.with_name(target.name + ".txt").write_text(
            f"Refused: {reason}\n{detail}\nWhat to do: {action}\n", encoding="utf-8"
        )

    # ------------------------------------------------------------------ the scan
    def scan(self) -> Report:
        report = Report()
        if not self.root.is_dir():
            return report
        self._finish(report)
        for path in sorted(p for p in self.root.iterdir() if p.is_file()):
            match = NAME.fullmatch(path.name)
            if match is None:
                continue
            stat = path.stat()
            look = (stat.st_size, stat.st_mtime)
            if self._seen.get(path.name) != look:
                self._seen[path.name] = look
                report.waiting.append(path.name)
                continue
            del self._seen[path.name]
            self._take(path, match.group(1).lower(), stat.st_size, report)
        return report

    def _finish(self, report: Report) -> None:
        """Move what ``processing/`` holds once its import job has ended."""
        folder = self.root / PROCESSING
        if not folder.is_dir():
            return
        for path in sorted(p for p in folder.iterdir() if p.is_file()):
            match = NAME.fullmatch(path.name)
            remote_run_id = match.group(1).lower() if match else ""
            with Session(self.engine) as session:
                row = session.get(RemoteRun, remote_run_id)
                job = session.get(Job, row.import_job_id) if row and row.import_job_id else None
                if row is None or job is None:
                    self._refuse(
                        path, "unknown_bundle", "Its remote run or import job is gone.",
                        "Export a new bundle from Train a model.", report,
                    )  # fmt: skip
                    continue
                if job.state in ACTIVE:
                    continue
                if job.state == "completed" and row.state == "imported":
                    self._move(path, DONE, report)
                    continue
                said = {**(job.error or {}), **(row.refusal or {})}
                self._refuse(
                    path,
                    str(said.get("reason") or said.get("code") or job.state),
                    str(said.get("detail") or f"The import job {job.id} {job.state}."),
                    str(said.get("suggested_action") or "Open the import job on Jobs."),
                    report,
                )

    def _take(self, path: Path, remote_run_id: str, size: int, report: Report) -> None:
        from stratal.bundles.import_stage import upload_path
        from stratal.runtime import jobs as job_service

        with Session(self.engine) as session:
            row = session.get(RemoteRun, remote_run_id)
            if row is None:
                self._refuse(
                    path, "unknown_bundle", f"No bundle {remote_run_id} was exported here.",
                    "Save the result of a bundle exported from this Stratal.", report,
                )  # fmt: skip
                return
            if row.state == "imported":
                self._refuse(
                    path, "unknown_bundle",
                    f"{remote_run_id} is already imported as {row.version_id}.",
                    "Open its version on Models.", report,
                )  # fmt: skip
                return
            if row.dataset_version_id is None:
                self._refuse(
                    path, "unknown_bundle",
                    f"{remote_run_id}'s split version was deleted, so its result cannot be "
                    "checked.",
                    "Export a new bundle from a split that exists.", report,
                )  # fmt: skip
                return
            job = session.get(Job, row.import_job_id) if row.import_job_id else None
            if job is not None and job.state in ACTIVE:
                report.waiting.append(path.name)  # one import at a time per bundle
                return
        if LIMIT is not None and size > LIMIT:
            self._refuse(
                path, "unsafe_zip", f"The file is over {LIMIT // 2**20} MB.",
                "Use the .\\remote\\ folder import for very large results.", report,
            )  # fmt: skip
            return
        target = upload_path(self.data_dir, remote_run_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f".{target.name}.part")
        shutil.copyfile(path, partial)
        partial.replace(target)
        relative = target.relative_to(self.data_dir).as_posix()
        try:
            with Session(self.engine) as session, session.begin():
                job, first = job_service.create_import_job(
                    session, remote_run_id, relative, source="drop_folder", dropped=path.name
                )
                job_id = job.id
        except Exception:
            target.unlink(missing_ok=True)  # the dropped file stays; the next scan tries again
            raise
        self.enqueue(first)
        self.notify(job_id)
        self._move(path, PROCESSING, report)
        report.picked.append((path.name, job_id))
