"""The purge plan: what a deletion takes, what it refuses and why (ADR-0024 rules 1 to 4).

A dry run, changing nothing. The API shows it before anything is deleted, and the
``purge`` job computes it again and refuses to run if its token differs, so what goes is
exactly what was shown.

- **Closure** (rule 2): a dataset version brings its later versions, recursively, so
  every remaining version still reaches an ingest version (INV-03); a dataset brings all
  its versions; a lineage brings every version, its base included.
- **Refusals** (rule 3), each with the IDs that cause it: a dataset version a model or a
  study used, or an active job reads or writes; and every selected version above a
  refused one, so what is deleted is always a set of whole subtrees. A dataset goes
  whole or not at all. Unfinished jobs, models in use (REG-2.8), a base on its own, a
  fine-tune's parent in another lineage, a downloaded model a running job loads.
"""

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from stratal.db.models import (
    DataPack,
    Dataset,
    DatasetVersion,
    Generation,
    Job,
    JobStage,
    ModelLineage,
    ModelVersion,
    RemoteRun,
    Study,
    StudyTrial,
)
from stratal.pretrained.catalog import CATALOG, all_models
from stratal.pretrained.status import ROLE_STAGES, STOPS, models_dir, state_of, tree_bytes
from stratal.registry import store
from stratal.registry.retention import ACTIVE_JOB_STATES, InUse

FINISHED_JOB_STATES = ("completed", "failed", "cancelled")


def _ids(description: str) -> Any:
    return Field(default_factory=lambda: list[str](), max_length=10_000, description=description)


class JobRange(BaseModel):
    """Every job created in ``[created_from, created_to)``: one time period's group."""

    model_config = ConfigDict(extra="forbid")

    created_from: datetime
    created_to: datetime

    @model_validator(mode="after")
    def _ordered(self) -> "JobRange":
        if self.created_to <= self.created_from:
            raise ValueError("created_to must be after created_from")
        return self


class GenerationsTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    before: datetime | None = Field(
        default=None, description="Only those made before this time; null for all."
    )


class PurgeRequest(BaseModel):
    """What to delete (ADR-0024 rule 1). Any mix; at least one target."""

    model_config = ConfigDict(extra="forbid")

    datasets: list[str] = _ids("Dataset slugs: each with every version, or not at all.")
    versions: list[str] = _ids("Dataset version IDs: each with its later versions.")
    jobs: list[str] = _ids("Job IDs: finished jobs only.")
    job_range: JobRange | None = Field(
        default=None, description="Every finished job created in this range: a period's group."
    )
    lineages: list[str] = _ids("Model lineage IDs: each with every version, its base included.")
    model_versions: list[str] = _ids("Model version IDs: not a base on its own.")
    pretrained: list[str] = _ids("Catalog names of downloaded models: their files only.")
    generations: GenerationsTarget | None = Field(
        default=None,
        description="Generated images (M14, ADR-0026 rule 27): all, or those made before a date. "
        "Rows and folders; a running generation is kept.",
    )
    encode_caches: Literal["all", "orphaned"] | None = Field(
        default=None,
        description="Image LoRA encode caches (M14): all, or those whose split version is gone. "
        "A purged split's caches go with it anyway.",
    )
    bundles: Literal["all", "imported"] | None = Field(
        default=None,
        description="Remote-offload bundle zips (M14, ADR-0027 rule 10): all, or those already "
        "imported. Their remote runs stay; a purged split's bundles go with it anyway.",
    )
    packs: Literal["all"] | None = Field(
        default=None,
        description="Data & Weights Pack zips (M21, DATA-1.6, ADR-0015 Addendum D): all. "
        "Their metadata rows stay; a purged version's packs go with it anyway.",
    )

    @model_validator(mode="after")
    def _not_empty(self) -> "PurgeRequest":
        if not (
            self.generations
            or self.encode_caches
            or self.bundles
            or self.packs
            or self.datasets
            or self.versions
            or self.jobs
            or self.job_range
            or self.lineages
            or self.model_versions
            or self.pretrained
        ):
            raise ValueError("name at least one thing to delete")
        return self


Json = dict[str, Any]


@dataclass
class Blocked:
    kind: str
    id: str
    label: str
    reason: str
    by: list[str] = field(default_factory=lambda: list[str]())

    def view(self) -> Json:
        return {
            "kind": self.kind,
            "id": self.id,
            "label": self.label,
            "reason": self.reason,
            "by": self.by,
        }


@dataclass
class Plan:
    """What a purge deletes. The ``*_ids`` sets drive the run; ``view`` is the API's body."""

    dataset_ids: dict[int, str] = field(default_factory=lambda: dict[int, str]())
    """Dataset row ID → slug, for datasets deleted whole."""
    version_ids: set[str] = field(default_factory=lambda: set[str]())
    job_ids: set[str] = field(default_factory=lambda: set[str]())
    lineage_ids: set[str] = field(default_factory=lambda: set[str]())
    model_version_ids: set[str] = field(default_factory=lambda: set[str]())
    """Every model version deleted, those of whole lineages included."""
    pretrained: list[str] = field(default_factory=lambda: list[str]())
    generation_ids: set[str] = field(default_factory=lambda: set[str]())
    cache_files: set[str] = field(default_factory=lambda: set[str]())
    """Encode caches, relative to the data folder."""
    bundle_ids: set[str] = field(default_factory=lambda: set[str]())
    """Remote runs whose zip (and any waiting upload) goes; the row stays."""
    pack_ids: set[str] = field(default_factory=lambda: set[str]())
    """Data/Weights packs whose zip goes; the row stays (ADR-0015 Addendum D)."""
    blocked: list[Blocked] = field(default_factory=lambda: list[Blocked]())
    items: dict[str, list[Json]] = field(default_factory=lambda: defaultdict(list))
    bytes_to_free: int = 0
    blob_bytes_estimate: int = 0

    @property
    def token(self) -> str:
        """Names exactly what this plan deletes (ADR-0024 rule 1)."""
        body = json.dumps(
            {
                "datasets": sorted(self.dataset_ids.values()),
                "versions": sorted(self.version_ids),
                "jobs": sorted(self.job_ids),
                "lineages": sorted(self.lineage_ids),
                "model_versions": sorted(self.model_version_ids),
                "pretrained": sorted(self.pretrained),
                "generations": sorted(self.generation_ids),
                "encode_caches": sorted(self.cache_files),
                "bundles": sorted(self.bundle_ids),
                **(({"packs": sorted(self.pack_ids)}) if self.pack_ids else {}),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(body.encode()).hexdigest()[:24]

    @property
    def empty(self) -> bool:
        return not (
            self.dataset_ids
            or self.version_ids
            or self.job_ids
            or self.lineage_ids
            or self.model_version_ids
            or self.pretrained
            or self.generation_ids
            or self.cache_files
            or self.bundle_ids
            or self.pack_ids
        )

    def view(self) -> Json:
        counts = {
            "datasets": len(self.dataset_ids),
            "versions": len(self.version_ids),
            "jobs": len(self.job_ids),
            "lineages": len(self.lineage_ids),
            "model_versions": len(self.model_version_ids),
            "pretrained": len(self.pretrained),
            "generations": len(self.generation_ids),
            "encode_caches": len(self.cache_files),
            "bundles": len(self.bundle_ids),
            "packs": len(self.pack_ids),
            "blocked": len(self.blocked),
        }
        return {
            "datasets": self.items["datasets"],
            "versions": self.items["versions"],
            "jobs": self.items["jobs"],
            "lineages": self.items["lineages"],
            "model_versions": self.items["model_versions"],
            "pretrained": self.items["pretrained"],
            "generations": self.items["generations"],
            "encode_caches": self.items["encode_caches"],
            "bundles": self.items["bundles"],
            "packs": self.items["packs"],
            "blocked": [b.view() for b in self.blocked],
            "counts": counts,
            "bytes_to_free": self.bytes_to_free,
            "blob_bytes_estimate": self.blob_bytes_estimate,
            "sweep": bool(self.version_ids),
            "token": self.token,
        }


# ---------------------------------------------------------------------------- versions


def _descendants(session: Session, roots: Iterable[str]) -> dict[str, str]:
    """Every version below ``roots`` → its parent, found a generation at a time."""
    found: dict[str, str] = {}
    frontier: set[str] = set(roots)
    while frontier:
        rows = session.execute(
            select(DatasetVersion.version_id, DatasetVersion.parent_version_id).where(
                DatasetVersion.parent_version_id.in_(sorted(frontier))
            )
        ).all()
        frontier = set[str]()
        for child, parent in rows:
            if child not in found:
                found[str(child)] = str(parent)
                frontier.add(str(child))
    return found


def _version_users(
    session: Session, ids: Sequence[str], plan: Plan
) -> dict[str, tuple[str, list[str]]]:
    """Versions something still depends on → ``(reason, the IDs that depend)``. Models and
    studies this same purge deletes do not count: they go first, in the same transaction."""
    users: dict[str, tuple[str, list[str]]] = {}
    if not ids:
        return users
    models: dict[str, list[str]] = defaultdict(list)
    for version_id, model_id in session.execute(
        select(ModelVersion.dataset_version_id, ModelVersion.id).where(
            ModelVersion.dataset_version_id.in_(ids)
        )
    ):
        if str(model_id) not in plan.model_version_ids:
            models[str(version_id)].append(str(model_id))
    studies: dict[str, list[str]] = defaultdict(list)
    for version_id, study_id, job_id in session.execute(
        select(Study.dataset_version_id, Study.id, Study.job_id).where(
            Study.dataset_version_id.in_(ids)
        )
    ):
        if str(job_id) not in plan.job_ids:
            studies[str(version_id)].append(str(study_id))
    active: dict[str, set[str]] = defaultdict(set)
    for job_id, inp, out in session.execute(
        select(Job.id, Job.input_version_id, Job.output_version_id).where(
            Job.state.in_(ACTIVE_JOB_STATES),
            or_(Job.input_version_id.in_(ids), Job.output_version_id.in_(ids)),
        )
    ):
        for version_id in (inp, out):
            if version_id in ids:
                active[str(version_id)].add(str(job_id))
    for job_id, inp, out in session.execute(
        select(JobStage.job_id, JobStage.input_version_id, JobStage.output_version_id)
        .join(Job, Job.id == JobStage.job_id)
        .where(
            Job.state.in_(ACTIVE_JOB_STATES),
            or_(JobStage.input_version_id.in_(ids), JobStage.output_version_id.in_(ids)),
        )
    ):
        for version_id in (inp, out):
            if version_id in ids:
                active[str(version_id)].add(str(job_id))
    for version_id in ids:
        if active.get(version_id):
            users[version_id] = ("an unfinished job uses it", sorted(active[version_id]))
        elif models.get(version_id):
            users[version_id] = (
                "models were trained on it: delete them first",
                sorted(models[version_id]),
            )
        elif studies.get(version_id):
            users[version_id] = (
                "studies were tuned on it: delete their jobs first",
                sorted(studies[version_id]),
            )
    return users


def _plan_versions(session: Session, request: PurgeRequest, plan: Plan, data_dir: Path) -> None:
    slugs = sorted(set(request.datasets))
    datasets = {d.slug: d for d in session.scalars(select(Dataset).where(Dataset.slug.in_(slugs)))}
    for slug in slugs:
        if slug not in datasets:
            plan.blocked.append(Blocked("dataset", slug, slug, "no such dataset"))
    by_dataset: dict[int, list[str]] = defaultdict(list)
    for dataset_id, version_id in session.execute(
        select(DatasetVersion.dataset_id, DatasetVersion.version_id).where(
            DatasetVersion.dataset_id.in_([d.id for d in datasets.values()])
        )
    ):
        by_dataset[int(dataset_id)].append(str(version_id))
    explicit = sorted(set(request.versions))
    known = set(
        session.scalars(
            select(DatasetVersion.version_id).where(DatasetVersion.version_id.in_(explicit))
        )
    )
    for version_id in explicit:
        if version_id not in known:
            plan.blocked.append(Blocked("version", version_id, version_id, "no such version"))
    roots = {v for vs in by_dataset.values() for v in vs} | known
    below = _descendants(session, roots)
    closure = roots | set(below)
    rows = {
        v.version_id: v
        for v in session.scalars(
            select(DatasetVersion).where(DatasetVersion.version_id.in_(sorted(closure)))
        )
    }
    slug_of = {
        d.id: d.slug
        for d in session.scalars(
            select(Dataset).where(Dataset.id.in_({v.dataset_id for v in rows.values()}))
        )
    }
    users = _version_users(session, sorted(closure), plan)
    refused: dict[str, tuple[str, list[str]]] = dict(users)
    # A refusal climbs: deleting an ancestor would orphan the refused version (INV-03).
    for version_id in list(users):
        parent = rows[version_id].parent_version_id if version_id in rows else None
        while parent is not None and parent in closure:
            refused.setdefault(parent, (f"its later version {version_id} is kept", [version_id]))
            parent = rows[parent].parent_version_id if parent in rows else None
    lineages_on: dict[int, list[str]] = defaultdict(list)
    for dataset_id, lineage_id in session.execute(
        select(ModelLineage.dataset_id, ModelLineage.id).where(
            ModelLineage.dataset_id.in_([d.id for d in datasets.values()])
        )
    ):
        if str(lineage_id) not in plan.lineage_ids:
            lineages_on[int(dataset_id)].append(str(lineage_id))
    whole: set[int] = set()
    for dataset in datasets.values():
        versions = by_dataset.get(dataset.id, [])
        stuck = sorted(v for v in versions if v in refused)
        if lineages_on.get(dataset.id):
            plan.blocked.append(
                Blocked(
                    "dataset",
                    dataset.slug,
                    dataset.slug,
                    "models were trained on it: delete them first",
                    sorted(lineages_on[dataset.id]),
                )
            )
        elif stuck:
            plan.blocked.append(
                Blocked(
                    "dataset",
                    dataset.slug,
                    dataset.slug,
                    f"{len(stuck)} of its versions are kept: {refused[stuck[0]][0]}",
                    stuck,
                )
            )
        else:
            whole.add(dataset.id)
    # What is deleted: whole datasets, and explicit versions' subtrees that are not refused.
    explicit_trees: set[str] = set()
    for root in known:
        explicit_trees |= {root} | set(_descendants(session, [root]))
    deleted = {
        v
        for v in closure
        if v not in refused and (v in explicit_trees or rows[v].dataset_id in whole)
    }
    for version_id in sorted(refused):
        if version_id in explicit_trees:
            reason, by = refused[version_id]
            row = rows.get(version_id)
            label = f"{slug_of.get(row.dataset_id, '?')} · {row.stage}" if row else version_id
            plan.blocked.append(Blocked("version", version_id, label, reason, by))
    plan.dataset_ids = {d.id: d.slug for d in datasets.values() if d.id in whole}
    plan.version_ids = deleted
    for dataset_id, slug in sorted(plan.dataset_ids.items(), key=lambda kv: kv[1]):
        versions = [rows[v] for v in by_dataset.get(dataset_id, []) if v in rows]
        plan.items["datasets"].append(
            {
                "slug": slug,
                "versions": len(versions),
                "bytes": sum(v.manifest_bytes for v in versions),
            }
        )
    for version_id in sorted(
        deleted, key=lambda v: (slug_of.get(rows[v].dataset_id, ""), rows[v].created_at)
    ):
        row = rows[version_id]
        why = (
            "selected"
            if version_id in known
            else f"in {slug_of.get(row.dataset_id, '?')}"
            if row.dataset_id in whole and version_id not in explicit_trees
            else f"a later version of {below.get(version_id, '?')}"
        )
        plan.items["versions"].append(
            {
                "version_id": version_id,
                "dataset": slug_of.get(row.dataset_id, "?"),
                "stage": row.stage,
                "rows": row.row_count,
                "bytes": row.manifest_bytes,
                "created_at": row.created_at,
                "why": why,
            }
        )
        plan.bytes_to_free += _manifest_bytes(data_dir, row)
        plan.blob_bytes_estimate += row.new_blob_bytes


def _manifest_bytes(data_dir: Path, row: DatasetVersion) -> int:
    path = data_dir / row.manifest_path
    return path.stat().st_size if path.is_file() else row.manifest_bytes


# ---------------------------------------------------------------------------- jobs


def _plan_jobs(session: Session, request: PurgeRequest, plan: Plan, data_dir: Path) -> None:
    wanted: dict[str, Job] = {}
    if request.jobs:
        ids = sorted(set(request.jobs))
        found = {j.id: j for j in session.scalars(select(Job).where(Job.id.in_(ids)))}
        for job_id in ids:
            if job_id not in found:
                plan.blocked.append(Blocked("job", job_id, job_id, "no such job"))
        wanted |= found
    if request.job_range is not None:
        # A period's group never names an unfinished purge: the one running this plan.
        wanted |= {
            j.id: j
            for j in session.scalars(
                select(Job).where(
                    Job.created_at >= request.job_range.created_from,
                    Job.created_at < request.job_range.created_to,
                )
            )
            if j.id not in wanted and not (j.kind == "purge" and j.state not in FINISHED_JOB_STATES)
        }
    if not wanted:
        return
    # A finished trial of a study that is still running keeps its folder: the study may
    # copy the trial's weights at its next step (ADR-0018 rule 7).
    running_study: dict[str, str] = {}
    for job_id, study_id in session.execute(
        select(StudyTrial.job_id, StudyTrial.study_id)
        .join(Study, Study.id == StudyTrial.study_id)
        .where(StudyTrial.job_id.in_(sorted(wanted)), Study.state == "running")
    ):
        running_study[str(job_id)] = str(study_id)
    for job in sorted(wanted.values(), key=lambda j: j.created_at):
        label = f"{job.id} · {job.kind}"
        if job.state not in FINISHED_JOB_STATES:
            plan.blocked.append(Blocked("job", job.id, label, f"it is {job.state}", [job.id]))
            continue
        if job.id in running_study:
            plan.blocked.append(
                Blocked(
                    "job",
                    job.id,
                    label,
                    "its study is still running",
                    [running_study[job.id]],
                )
            )
            continue
        size = tree_bytes(data_dir / "jobs" / job.id)
        plan.job_ids.add(job.id)
        plan.bytes_to_free += size
        plan.items["jobs"].append(
            {
                "id": job.id,
                "kind": job.kind,
                "state": job.state,
                "created_at": job.created_at,
                "bytes": size,
            }
        )


# ---------------------------------------------------------------------------- models


def _plan_models(
    session: Session, request: PurgeRequest, plan: Plan, data_dir: Path, use: InUse
) -> None:
    lineage_ids = sorted(set(request.lineages))
    lineages = {
        lin.id: lin
        for lin in session.scalars(select(ModelLineage).where(ModelLineage.id.in_(lineage_ids)))
    }
    for lineage_id in lineage_ids:
        if lineage_id not in lineages:
            plan.blocked.append(Blocked("lineage", lineage_id, lineage_id, "no such lineage"))
    explicit = sorted(set(request.model_versions))
    versions: dict[str, ModelVersion] = {
        v.id: v
        for v in session.scalars(
            select(ModelVersion).where(
                or_(ModelVersion.lineage_id.in_(list(lineages)), ModelVersion.id.in_(explicit))
            )
        )
    }
    for version_id in explicit:
        if version_id not in versions:
            plan.blocked.append(
                Blocked("model_version", version_id, version_id, "no such model version")
            )
    names = {
        lin.id: lin.name
        for lin in session.scalars(
            select(ModelLineage).where(
                ModelLineage.id.in_({v.lineage_id for v in versions.values()})
            )
        )
    }
    candidates = {v for v in versions if versions[v].lineage_id in lineages or v in explicit}
    # Fine-tunes in other lineages that started from a candidate (RUN-1.10).
    children: dict[str, list[str]] = defaultdict(list)
    for child_id, parent_id, lineage_id in session.execute(
        select(ModelVersion.id, ModelVersion.parent_version_id, ModelVersion.lineage_id).where(
            ModelVersion.parent_version_id.in_(sorted(candidates))
        )
    ):
        parent = versions.get(str(parent_id))
        if parent is not None and str(lineage_id) != parent.lineage_id:
            children[str(parent_id)].append(str(child_id))
    # Lineages an unfinished run is training into.
    training: dict[str, list[str]] = defaultdict(list)
    for lineage_id, job_id in session.execute(
        select(ModelVersion.lineage_id, Job.id)
        .join(Job, Job.id == ModelVersion.job_id)
        .where(Job.state.in_(ACTIVE_JOB_STATES), ModelVersion.lineage_id.in_(list(names)))
    ):
        training[str(lineage_id)].append(str(job_id))

    def refusal(version: ModelVersion) -> tuple[str, list[str]] | None:
        if version.id in use.reasons:
            return use.reasons[version.id], [version.id]
        if use.unknown is not None:
            return use.unknown, []
        outside = [c for c in children.get(version.id, []) if c not in candidates]
        if outside:
            return "fine-tunes in other models started from it: delete them first", outside
        if version.lineage_id in training:
            return "a run is training into this model", training[version.lineage_id]
        return None

    for lineage in sorted(lineages.values(), key=lambda lin: lin.name):
        members = [v for v in versions.values() if v.lineage_id == lineage.id]
        reasons = [(v, r) for v in members if (r := refusal(v)) is not None]
        if reasons:
            version, (reason, by) = reasons[0]
            plan.blocked.append(
                Blocked("lineage", lineage.id, lineage.name, f"{version.id}: {reason}", by)
            )
            continue
        size = tree_bytes(data_dir / store.REGISTRY_DIR / lineage.id)
        plan.lineage_ids.add(lineage.id)
        plan.model_version_ids |= {v.id for v in members}
        plan.bytes_to_free += size
        plan.items["lineages"].append(
            {"id": lineage.id, "name": lineage.name, "versions": len(members), "bytes": size}
        )
    for version_id in explicit:
        version = versions.get(version_id)
        if version is None or version.lineage_id in plan.lineage_ids:
            continue
        label = f"{names.get(version.lineage_id, version.lineage_id)} · {version.id}"
        if version.state == "base":
            plan.blocked.append(
                Blocked(
                    "model_version",
                    version.id,
                    label,
                    "a base goes only with its whole model (INV-13)",
                    [version.lineage_id],
                )
            )
            continue
        found = refusal(version)
        if found is not None:
            plan.blocked.append(Blocked("model_version", version.id, label, found[0], found[1]))
            continue
        folder = data_dir / (
            version.weights_path or store.version_folder(version.lineage_id, version.id)
        )
        size = tree_bytes(folder)
        plan.model_version_ids.add(version.id)
        plan.bytes_to_free += size
        plan.items["model_versions"].append(
            {
                "id": version.id,
                "lineage_id": version.lineage_id,
                "lineage": names.get(version.lineage_id, version.lineage_id),
                "state": version.state,
                "weights_status": version.weights_status,
                "bytes": size,
            }
        )


# ---------------------------------------------------------------------------- downloads


def _adapters_on(session: Session, model: Any) -> list[str]:
    """Adapter versions of ``model`` that still hold weights: present, being deleted, or a
    paused run's checkpoint (REG-2.8b with the pulled model as parent)."""
    rows = session.scalars(
        select(ModelVersion.id).where(
            ModelVersion.weights_kind == "adapter",
            ModelVersion.base_model == f"{model.name}@{model.revision}",
            or_(
                ModelVersion.weights_status.in_(("present", "deleting")),
                ModelVersion.state == "partial",
            ),
            ModelVersion.weights_status != "weights_deleted",
        )
    )
    return sorted(str(r) for r in rows)


def adapters_on(session: Session, model: Any) -> list[dict[str, str]]:
    """``_adapters_on`` with each version's lineage, for the Downloaded table's "used by"
    (SCR-11, REG-1.3)."""
    ids = _adapters_on(session, model)
    if not ids:
        return []
    rows = session.execute(
        select(ModelVersion.id, ModelLineage.id, ModelLineage.name)
        .join(ModelLineage, ModelLineage.id == ModelVersion.lineage_id)
        .where(ModelVersion.id.in_(ids))
        .order_by(ModelLineage.name, ModelVersion.id)
    ).all()
    return [{"version_id": v, "lineage_id": lid, "lineage_name": name} for v, lid, name in rows]


def _plan_pretrained(session: Session, request: PurgeRequest, plan: Plan, data_dir: Path) -> None:
    names = sorted(set(request.pretrained))
    if not names:
        return
    stages: dict[str, set[str]] = defaultdict(set)
    for name, job_id in session.execute(
        select(JobStage.name, Job.id)
        .join(Job, Job.id == JobStage.job_id)
        .where(Job.state.in_(ACTIVE_JOB_STATES))
    ):
        stages[str(name)].add(str(job_id))
    available = all_models(models_dir(data_dir))
    for name in names:
        model = available.get(name)
        if model is None:
            plan.blocked.append(Blocked("pretrained", name, name, "not on the allow-list"))
            continue
        state = state_of(data_dir, model)
        if not state.pulled and state.disk_bytes == 0:
            plan.blocked.append(
                Blocked("pretrained", name, model.display, "not pulled: nothing to remove")
            )
            continue
        adapters = _adapters_on(session, model)
        if adapters:
            plan.blocked.append(
                Blocked(
                    "pretrained",
                    name,
                    model.display,
                    "adapters trained on it still have weights (REG-2.8b, ADR-0014 Addendum B "
                    "rule 13)",
                    adapters,
                )
            )
            continue
        users = sorted({j for s in ROLE_STAGES[model.role] for j in stages.get(s, set())})
        if users:
            plan.blocked.append(
                Blocked(
                    "pretrained",
                    name,
                    model.display,
                    "an unfinished job runs a stage that loads it "
                    f"({', '.join(ROLE_STAGES[model.role])})",
                    users,
                )
            )
            continue
        plan.pretrained.append(name)
        plan.bytes_to_free += state.disk_bytes
        plan.items["pretrained"].append(
            {
                "name": name,
                "display": model.display,
                "role": model.role,
                "bytes": state.disk_bytes,
                "stops": STOPS[model.role],
            }
        )


# ---------------------------------------------------------------------------- the plan


# ---------------------------------------------------------------------------- M14's files


def _plan_generations(session: Session, request: PurgeRequest, plan: Plan, data_dir: Path) -> None:
    """ADR-0026 rule 27: generated images, all or before a date; a running one is kept."""
    if request.generations is None:
        return
    query = select(Generation.id, Generation.job_id, Generation.created_at)
    if request.generations.before is not None:
        query = query.where(Generation.created_at < request.generations.before)
    rows = session.execute(query.order_by(Generation.created_at)).all()
    jobs = [str(j) for _, j, _ in rows if j]
    active = set(
        session.scalars(select(Job.id).where(Job.id.in_(jobs), Job.state.in_(ACTIVE_JOB_STATES)))
    )
    size = 0
    for generation_id, job_id, _ in rows:
        if job_id in active:
            plan.blocked.append(
                Blocked("generations", generation_id, generation_id, f"{job_id} is making it")
            )
            continue
        plan.generation_ids.add(generation_id)
        size += tree_bytes(data_dir / "generated" / generation_id)
    if plan.generation_ids:
        first = min(c for g, _, c in rows if g in plan.generation_ids)
        last = max(c for g, _, c in rows if g in plan.generation_ids)
        plan.items["generations"].append(
            {"count": len(plan.generation_ids), "bytes": size, "first": first, "last": last}
        )
        plan.bytes_to_free += size


def _cache_keys(session: Session, version_ids: Iterable[str]) -> dict[str, str]:
    """Encode cache key → split version, for SD 1.5 at 512 px (the only base and size)."""
    from stratal.image.encode_stage import cache_key

    base = CATALOG["sd-1.5"]
    return {cache_key(v, base.name, base.revision, 512): v for v in version_ids}


def _plan_caches(session: Session, request: PurgeRequest, plan: Plan, data_dir: Path) -> None:
    """Encode caches: asked for (all, or orphaned), and those of purged splits."""
    folder = data_dir / "cache" / "lora-encode"
    files = sorted(folder.glob("*.safetensors")) if folder.is_dir() else []
    if not files:
        return
    live = set(session.scalars(select(DatasetVersion.version_id)))
    owners = _cache_keys(session, live)
    for path in files:
        version = owners.get(path.stem)
        if version is not None and version in plan.version_ids:
            why = f"its split {version} goes"
        elif request.encode_caches == "all":
            why = "all encode caches" if version is None else f"split {version} (kept)"
        elif request.encode_caches == "orphaned" and version is None:
            why = "its split was deleted"
        else:
            continue
        relative = path.relative_to(data_dir).as_posix()
        plan.cache_files.add(relative)
        size = path.stat().st_size
        plan.items["encode_caches"].append(
            {"path": relative, "split_version_id": version, "bytes": size, "why": why}
        )
        plan.bytes_to_free += size


def _plan_bundles(session: Session, request: PurgeRequest, plan: Plan, data_dir: Path) -> None:
    """ADR-0027 rule 10: bundle zips, asked for (all, or imported), and those of purged
    splits. The remote run's row stays; an import in progress keeps its run's files."""
    rows = session.scalars(select(RemoteRun).where(RemoteRun.bundle_path.is_not(None))).all()
    busy = set(
        session.scalars(
            select(Job.id).where(
                Job.id.in_([r.import_job_id for r in rows if r.import_job_id]),
                Job.state.in_(ACTIVE_JOB_STATES),
            )
        )
    )
    for row in rows:
        if row.dataset_version_id is not None and row.dataset_version_id in plan.version_ids:
            why = f"its split {row.dataset_version_id} goes"
        elif request.bundles == "all":
            why = "all bundles"
        elif request.bundles == "imported" and row.state == "imported":
            why = "already imported"
        else:
            continue
        if row.import_job_id in busy:
            plan.blocked.append(
                Blocked("bundles", row.id, f"{row.id}.zip", f"{row.import_job_id} is importing it")
            )
            continue
        zip_path = data_dir / str(row.bundle_path)
        if not zip_path.is_file():
            continue
        plan.bundle_ids.add(row.id)
        size = zip_path.stat().st_size
        plan.items["bundles"].append(
            {"id": row.id, "state": row.state, "bytes": size, "created_at": row.created_at,
             "why": why}
        )  # fmt: skip
        plan.bytes_to_free += size


def _plan_packs(session: Session, request: PurgeRequest, plan: Plan, data_dir: Path) -> None:
    """ADR-0015 Addendum D: pack zips, asked for (all), or belonging to purged versions."""
    rows = session.scalars(select(DataPack).where(DataPack.pack_path.is_not(None))).all()
    busy = set(
        session.scalars(
            select(Job.id).where(
                Job.id.in_([r.export_job_id for r in rows if r.export_job_id]),
                Job.state.in_(ACTIVE_JOB_STATES),
            )
        )
    )
    for row in rows:
        if row.dataset_version_id is not None and row.dataset_version_id in plan.version_ids:
            why = f"its dataset version {row.dataset_version_id} goes"
        elif row.model_version_id is not None and row.model_version_id in plan.model_version_ids:
            why = f"its model version {row.model_version_id} goes"
        elif row.external_model_name is not None and row.external_model_name in plan.pretrained:
            why = f"its external model {row.external_model_name} goes"
        elif request.packs == "all":
            why = "all packs"
        else:
            continue
        if row.export_job_id in busy:
            plan.blocked.append(
                Blocked("packs", row.id, f"{row.id}.zip", f"{row.export_job_id} is building it")
            )
            continue
        zip_path = data_dir / str(row.pack_path)
        if not zip_path.is_file():
            continue
        plan.pack_ids.add(row.id)
        size = zip_path.stat().st_size
        plan.items["packs"].append(
            {
                "id": row.id,
                "kind": row.kind,
                "bytes": size,
                "created_at": row.created_at,
                "why": why,
            }
        )
        plan.bytes_to_free += size


def build_plan(session: Session, request: PurgeRequest, *, data_dir: Path, use: InUse) -> Plan:
    """What ``request`` deletes and refuses (ADR-0024 rules 1 to 3). Changes nothing."""
    plan = Plan()
    _plan_jobs(session, request, plan, data_dir)
    _plan_models(session, request, plan, data_dir, use)
    _plan_versions(session, request, plan, data_dir)
    _plan_pretrained(session, request, plan, data_dir)
    _plan_generations(session, request, plan, data_dir)
    _plan_caches(session, request, plan, data_dir)
    _plan_bundles(session, request, plan, data_dir)
    _plan_packs(session, request, plan, data_dir)
    return plan


def request_of(value: Mapping[str, Any]) -> PurgeRequest:
    return PurgeRequest.model_validate(dict(value))
