"""The purge run: rows, then files, then the blob sweep (ADR-0024 rules 4 to 6).

The plan is computed again and must carry the token the owner confirmed. Downloaded
models are released by ``inference`` first (a model it is answering with is refused).
Then every row goes in one transaction, in foreign-key order: jobs, then models, then
versions and datasets; references from kept rows are set to null. Then the files:
manifests, job folders, registry folders (each lineage under its lock, INV-16), model
folders. Then, if versions went, the sweep. A crash after the commit leaves only files
nothing refers to, which the next sweep removes.
"""

import contextlib
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from stratal.core.errors import ModelBusy, PlanChanged
from stratal.db.models import (
    Checkpoint,
    DataPack,
    Dataset,
    DatasetVersion,
    EvalReport,
    Event,
    ExternalModel,
    Generation,
    Job,
    JobStage,
    JobTransition,
    ModelLineage,
    ModelVersion,
    Pin,
    ProcessSample,
    ProcessSample1m,
    RemoteRun,
    ResourceSample,
    ResourceSample1m,
    RetentionSetting,
    ReviewSession,
    Study,
    StudyTrial,
)
from stratal.mon.events import MetricValue, utc_now
from stratal.pretrained.catalog import (
    CATALOG,
    all_models,
    external_config_summary,
    load_external_models,
    model_dir,
    save_external_registry,
)
from stratal.pretrained.status import models_dir, tree_bytes
from stratal.purge.plan import Plan, PurgeRequest, build_plan
from stratal.purge.sweep import sweep
from stratal.registry import store
from stratal.registry.retention import InUse

Emit = Callable[..., None]
"""``emit(substage=, message=, level=, metrics=, reason=, suggested_action=)``."""
Release = Callable[[Sequence[str], Sequence[str]], dict[str, Any]]
"""Ask ``inference`` to release downloaded models and forget versions: ``(models, versions)``
→ ``{"busy": [...]}``. Unreachable means nothing is loaded there."""
MB = 2**20


@dataclass
class Removed:
    """What one purge removed, and the files it freed."""

    datasets: int = 0
    versions: int = 0
    jobs: int = 0
    lineages: int = 0
    model_versions: int = 0
    pretrained: int = 0
    generations: int = 0
    encode_caches: int = 0
    bundles: int = 0
    packs: int = 0
    bytes_freed: int = 0

    def metrics(self) -> dict[str, MetricValue]:
        return {
            "datasets_deleted": self.datasets,
            "versions_deleted": self.versions,
            "jobs_deleted": self.jobs,
            "lineages_deleted": self.lineages,
            "model_versions_deleted": self.model_versions,
            "pretrained_removed": self.pretrained,
            "generations_deleted": self.generations,
            "encode_caches_deleted": self.encode_caches,
            "bundles_deleted": self.bundles,
            "packs_deleted": self.packs,
            "bytes_freed": self.bytes_freed,
        }


def _names(ids: Sequence[str], limit: int = 5) -> str:
    shown = ", ".join(ids[:limit])
    return shown + (f" and {len(ids) - limit} more" if len(ids) > limit else "")


# ---------------------------------------------------------------------------- rows


def _delete_job_rows(session: Session, jobs: Sequence[str]) -> None:
    if not jobs:
        return
    studies = list(session.scalars(select(Study.id).where(Study.job_id.in_(jobs))))
    if studies:
        session.execute(
            update(ModelVersion).where(ModelVersion.study_id.in_(studies)).values(study_id=None)
        )
        session.execute(delete(StudyTrial).where(StudyTrial.study_id.in_(studies)))
        session.execute(delete(Study).where(Study.id.in_(studies)))
    session.execute(update(StudyTrial).where(StudyTrial.job_id.in_(jobs)).values(job_id=None))
    # A partial version's weights are its run's checkpoint, which goes with the job folder.
    session.execute(
        update(ModelVersion)
        .where(
            ModelVersion.job_id.in_(jobs),
            ModelVersion.state == "partial",
            ModelVersion.weights_status == "present",
        )
        .values(weights_status="weights_deleted", weights_deleted_at=utc_now())
    )
    session.execute(update(ModelVersion).where(ModelVersion.job_id.in_(jobs)).values(job_id=None))
    session.execute(
        update(ModelVersion)
        .where(ModelVersion.weights_deleted_by_job_id.in_(jobs))
        .values(weights_deleted_by_job_id=None)
    )
    session.execute(
        update(DatasetVersion)
        .where(DatasetVersion.created_by_job_id.in_(jobs))
        .values(created_by_job_id=None)
    )
    session.execute(update(EvalReport).where(EvalReport.job_id.in_(jobs)).values(job_id=None))
    session.execute(delete(Checkpoint).where(Checkpoint.job_id.in_(jobs)))
    session.execute(delete(Event).where(Event.job_id.in_(jobs)))
    session.execute(delete(ProcessSample).where(ProcessSample.job_id.in_(jobs)))
    session.execute(delete(ProcessSample1m).where(ProcessSample1m.job_id.in_(jobs)))
    for table in (ResourceSample, ResourceSample1m):
        session.execute(update(table).where(table.job_id.in_(jobs)).values(job_id=None, stage=None))
    session.execute(delete(JobTransition).where(JobTransition.job_id.in_(jobs)))
    session.execute(delete(JobStage).where(JobStage.job_id.in_(jobs)))
    session.execute(delete(Job).where(Job.id.in_(jobs)))


def _delete_model_rows(session: Session, lineages: Sequence[str], versions: Sequence[str]) -> None:
    if not versions and not lineages:
        return
    gone = set(versions)
    # Successors of a deleted version are re-linked to its nearest kept ancestor (REG-3.1).
    parents = dict(
        session.execute(
            select(ModelVersion.id, ModelVersion.parent_version_id).where(
                ModelVersion.id.in_(sorted(gone))
            )
        ).all()
    )
    for child_id, parent_id in session.execute(
        select(ModelVersion.id, ModelVersion.parent_version_id).where(
            ModelVersion.parent_version_id.in_(sorted(gone)), ModelVersion.id.not_in(sorted(gone))
        )
    ).all():
        ancestor = parent_id
        while ancestor in gone:
            ancestor = parents.get(ancestor)
        session.execute(
            update(ModelVersion)
            .where(ModelVersion.id == child_id)
            .values(parent_version_id=ancestor)
        )
    session.execute(
        update(Study).where(Study.best_version_id.in_(sorted(gone))).values(best_version_id=None)
    )
    session.execute(delete(Pin).where(Pin.version_id.in_(sorted(gone))))
    if lineages:
        session.execute(
            update(Checkpoint).where(Checkpoint.lineage_id.in_(lineages)).values(lineage_id=None)
        )
        session.execute(delete(RetentionSetting).where(RetentionSetting.lineage_id.in_(lineages)))
    session.execute(delete(ModelVersion).where(ModelVersion.id.in_(sorted(gone))))
    if lineages:
        session.execute(delete(ModelLineage).where(ModelLineage.id.in_(lineages)))


def _delete_version_rows(
    session: Session, versions: Sequence[str], datasets: Sequence[int]
) -> None:
    if versions:
        sessions = list(
            session.scalars(select(ReviewSession.id).where(ReviewSession.version_id.in_(versions)))
        )
        session.execute(
            delete(EvalReport).where(
                EvalReport.version_id.in_(versions) | EvalReport.review_session_id.in_(sessions)
            )
        )
        session.execute(delete(ReviewSession).where(ReviewSession.id.in_(sessions)))
        for column in (Job.input_version_id, Job.output_version_id):
            session.execute(update(Job).where(column.in_(versions)).values({column.key: None}))
        for column in (JobStage.input_version_id, JobStage.output_version_id):
            session.execute(update(JobStage).where(column.in_(versions)).values({column.key: None}))
        session.execute(delete(DatasetVersion).where(DatasetVersion.version_id.in_(versions)))
    if datasets:
        session.execute(update(Job).where(Job.dataset_id.in_(datasets)).values(dataset_id=None))
        session.execute(delete(Dataset).where(Dataset.id.in_(datasets)))


# ---------------------------------------------------------------------------- files


def _remove(path: Path) -> int:
    size = tree_bytes(path)
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink(missing_ok=True)
    return size


# ---------------------------------------------------------------------------- the run


def run(
    engine: Engine,
    data_dir: Path,
    emit: Emit,
    *,
    request: PurgeRequest,
    token: str,
    use: Callable[[Session], InUse],
    release: Release,
    started: datetime,
) -> dict[str, MetricValue]:
    """One purge (ADR-0024). Raises ``Conflict`` (``plan_changed``) when the plan is not
    the one confirmed, before anything is deleted."""
    with Session(engine) as session:
        plan = build_plan(session, request, data_dir=data_dir, use=use(session))
        manifests = {
            v.version_id: v.manifest_path
            for v in session.scalars(
                select(DatasetVersion).where(
                    DatasetVersion.version_id.in_(sorted(plan.version_ids))
                )
            )
        }
        folders = {
            v.id: (v.lineage_id, v.weights_path)
            for v in session.scalars(
                select(ModelVersion).where(ModelVersion.id.in_(sorted(plan.model_version_ids)))
            )
        }
    if plan.token != token:
        raise PlanChanged(
            "What this purge would delete has changed since it was confirmed.",
            suggested_action="Open the warning again: it shows the new plan to confirm.",
        )
    if plan.empty:
        emit(message="Nothing to delete: every target was refused or is already gone")
        return Removed().metrics()
    removed = Removed()
    # Downloaded models: inference lets go of them first, or the purge stops here.
    answer = release(plan.pretrained, sorted(plan.version_ids))
    named: list[Any] = list(answer.get("busy") or [])
    busy = [str(n) for n in named]
    if answer.get("unreachable") and plan.pretrained:
        emit(
            level="WARN",
            message="The inference service did not answer: if it held one of these models, "
            "the LLM's copy inside Ollama stays until it is asked again",
            reason="inference was unreachable when the purge asked it to release the models.",
            suggested_action="Start inference (docker compose --profile gpu up -d inference); "
            "nothing else is needed.",
        )
    if busy:
        raise ModelBusy(
            f"inference is answering with {_names(busy)}.",
            suggested_action="Wait for the answer to finish, then delete again.",
        )
    lineages = sorted(plan.lineage_ids)
    touched = sorted({lineage for lineage, _ in folders.values()})
    with store.holding_lineages(engine, touched):  # INV-16
        with Session(engine) as session, session.begin():
            _delete_job_rows(session, sorted(plan.job_ids))
            _delete_model_rows(session, lineages, sorted(plan.model_version_ids))
            _delete_version_rows(session, sorted(plan.version_ids), sorted(plan.dataset_ids))
            # M14: generated images go as rows; a bundle's zip goes and its row stays.
            session.execute(
                delete(Generation).where(Generation.id.in_(sorted(plan.generation_ids)))
            )
            session.execute(
                update(RemoteRun)
                .where(RemoteRun.id.in_(sorted(plan.bundle_ids)))
                .values(bundle_path=None)
            )
            if plan.pack_ids:
                session.execute(
                    update(DataPack)
                    .where(DataPack.id.in_(sorted(plan.pack_ids)))
                    .values(pack_path=None)
                )
        # Files only after the rows are gone (rule 5).
        for lineage_id in lineages:
            removed.bytes_freed += _remove(data_dir / store.REGISTRY_DIR / lineage_id)
        for version_id, (lineage_id, weights_path) in folders.items():
            if lineage_id not in plan.lineage_ids:
                removed.bytes_freed += _remove(
                    data_dir / (weights_path or store.version_folder(lineage_id, version_id))
                )
    for job_id in sorted(plan.job_ids):
        removed.bytes_freed += _remove(data_dir / "jobs" / job_id)
    for path in manifests.values():
        removed.bytes_freed += _remove(data_dir / path)
    available_models = all_models(models_dir(data_dir))
    removed_external: list[str] = []
    for name in plan.pretrained:
        entry = available_models.get(name)
        if entry is None:
            continue
        folder = model_dir(models_dir(data_dir), entry)
        removed.bytes_freed += _remove(folder)
        with contextlib.suppress(OSError):
            folder.parent.rmdir()  # the model's own folder, if no other revision is there
        if name not in CATALOG:
            removed_external.append(name)
    if removed_external:
        with Session(engine) as session, session.begin():
            session.execute(
                delete(ExternalModel).where(ExternalModel.name.in_(sorted(removed_external)))
            )
        remaining = {
            k: v
            for k, v in load_external_models(models_dir(data_dir)).items()
            if k not in removed_external
        }
        save_external_registry(
            models_dir(data_dir),
            [
                (m, external_config_summary(models_dir(data_dir), m.name))
                for m in remaining.values()
            ],
        )
    for generation_id in sorted(plan.generation_ids):
        removed.bytes_freed += _remove(data_dir / "generated" / generation_id)
    for relative in sorted(plan.cache_files):
        removed.bytes_freed += _remove(data_dir / relative)
    for remote_run_id in sorted(plan.bundle_ids):
        removed.bytes_freed += _remove(data_dir / "bundles" / f"{remote_run_id}.zip")
        removed.bytes_freed += _remove(data_dir / "bundles" / f"{remote_run_id}-import.zip")
    for pack_id in sorted(plan.pack_ids):
        removed.bytes_freed += _remove(data_dir / "packs" / f"{pack_id}.zip")
    removed.generations = len(plan.generation_ids)
    removed.encode_caches = len(plan.cache_files)
    removed.bundles = len(plan.bundle_ids)
    removed.packs = len(plan.pack_ids)
    removed.datasets = len(plan.dataset_ids)
    removed.versions = len(plan.version_ids)
    removed.jobs = len(plan.job_ids)
    removed.lineages = len(plan.lineage_ids)
    removed.model_versions = len(plan.model_version_ids)
    removed.pretrained = len(plan.pretrained)
    _report(plan, emit)
    if plan.version_ids:
        totals = sweep(engine, data_dir, emit, started=started)
        removed.bytes_freed += totals.bytes_freed
    for item in plan.blocked:
        emit(
            level="WARN",
            message=f"Kept {item.label}: {item.reason}",
            reason=item.reason,
            suggested_action="Delete what it names first, or wait for the job to finish."
            if item.by
            else "Nothing to do.",
            metrics={"kept": item.id},
        )
    emit(
        substage="done",
        message=f"Freed {removed.bytes_freed / MB:,.1f} MB",
        metrics=removed.metrics(),
    )
    return removed.metrics()


def _report(plan: Plan, emit: Emit) -> None:
    """One event per kind, naming what went (ADR-0024 rule 1, MON's activity log)."""
    lines = [
        ("datasets", sorted(plan.dataset_ids.values())),
        ("dataset versions", sorted(plan.version_ids)),
        ("jobs", sorted(plan.job_ids)),
        ("models", sorted(str(item["name"]) for item in plan.items["lineages"])),
        ("model versions", sorted(str(item["id"]) for item in plan.items["model_versions"])),
        ("downloaded models", list(plan.pretrained)),
        ("generated images", sorted(plan.generation_ids)),
        ("encode caches", sorted(p.rsplit("/", 1)[-1] for p in plan.cache_files)),
        ("bundles", sorted(plan.bundle_ids)),
        ("packs", sorted(plan.pack_ids)),
    ]
    for kind, ids in lines:
        if ids:
            emit(
                substage="delete",
                message=f"Deleted {len(ids)} {kind if len(ids) > 1 else kind[:-1]}: {_names(ids)}",
                metrics={"kind": kind, "count": len(ids)},
            )
