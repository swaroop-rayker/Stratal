"""Deleting data permanently, and the downloaded models (docs/API.md §3.15; ADR-0024).

- ``POST /purge/plan``: the dry run. What a deletion takes (a version's later versions,
  a dataset's versions, a lineage's versions), what it refuses and why, the bytes freed.
- ``POST /purge/run``: queue the ``purge`` job for a plan, by its token. A plan that
  changed in between is refused with the new plan, to confirm again.
- ``GET /pretrained-models``: the allow-list's models, pulled or not (REG-1.5); removing
  one is a purge target.
"""

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Query
from pydantic import BaseModel, ConfigDict, Field

from stratal.api import schemas
from stratal.api.jobs import Db, Queue, Redis
from stratal.core.bus import Bus
from stratal.core.errors import PlanChanged, ValidationFailed
from stratal.core.settings import get_settings
from stratal.pretrained.status import states
from stratal.purge.plan import Plan, PurgeRequest, build_plan
from stratal.registry import retention
from stratal.runtime import jobs as job_service

router = APIRouter(tags=["purge"])
Json = dict[str, Any]


class PlanDataset(BaseModel):
    slug: str
    versions: int
    bytes: int


class PlanVersion(BaseModel):
    version_id: str
    dataset: str
    stage: str
    rows: int
    bytes: int
    created_at: datetime
    why: str
    """``selected``, ``in <dataset>`` or ``a later version of <id>``."""


class PlanJob(BaseModel):
    id: str
    kind: str
    state: str
    created_at: datetime
    bytes: int


class PlanLineage(BaseModel):
    id: str
    name: str
    versions: int
    bytes: int


class PlanModelVersion(BaseModel):
    id: str
    lineage_id: str
    lineage: str
    state: str
    weights_status: str
    bytes: int


class PlanPretrained(BaseModel):
    name: str
    display: str
    role: str
    bytes: int
    stops: str
    """What stops working until it is pulled again."""


class PlanBlocked(BaseModel):
    kind: str
    id: str
    label: str
    reason: str
    by: list[str]
    """What causes the refusal: models, studies, jobs, a later version."""


class PlanCounts(BaseModel):
    datasets: int
    versions: int
    jobs: int
    lineages: int
    model_versions: int
    pretrained: int
    generations: int = 0
    encode_caches: int = 0
    bundles: int = 0
    packs: int = 0
    blocked: int


class PlanGenerations(BaseModel):
    """Generated images going, summed (M14, ADR-0026 rule 27)."""

    count: int
    bytes: int
    first: datetime
    last: datetime


class PlanEncodeCache(BaseModel):
    """An image LoRA's encode cache going (M14)."""

    path: str
    split_version_id: str | None
    bytes: int
    why: str


class PlanBundle(BaseModel):
    """A remote-offload bundle's zip going; its remote run stays (M14, ADR-0027 rule 10)."""

    id: str
    state: str
    bytes: int
    created_at: datetime
    why: str


class PlanPack(BaseModel):
    """A Data or Weights Pack zip going; its metadata row stays (M21, ADR-0015 Addendum D)."""

    id: str
    kind: str
    bytes: int
    created_at: datetime
    why: str


class PurgePlan(BaseModel):
    datasets: list[PlanDataset]
    versions: list[PlanVersion]
    jobs: list[PlanJob]
    lineages: list[PlanLineage]
    model_versions: list[PlanModelVersion]
    pretrained: list[PlanPretrained]
    generations: list[PlanGenerations] = []
    encode_caches: list[PlanEncodeCache] = []
    bundles: list[PlanBundle] = []
    packs: list[PlanPack] = []
    blocked: list[PlanBlocked]
    counts: PlanCounts
    bytes_to_free: int
    """Manifests, job folders, registry folders and model folders, measured on disk."""
    blob_bytes_estimate: int
    """At most this much more, in files no remaining version uses: counted by the sweep."""
    sweep: bool
    token: str
    """Names this exact plan; ``POST /purge/run`` is confirmed with it."""


def _plan(session: Db, bus: Bus, request: PurgeRequest) -> Plan:
    loaded, ok = retention.loaded_from(bus.get_inference_loaded)
    use = retention.in_use(session, loaded, redis_ok=ok)
    return build_plan(session, request, data_dir=get_settings().data_dir, use=use)


@router.post("/purge/plan", response_model=PurgePlan)
def purge_plan(body: PurgeRequest, session: Db, bus: Redis) -> Json:
    """The dry run (DATA-3.6, RUN-1.11, REG-3.1, REG-1.5): changes nothing."""
    return _plan(session, bus, body).view()


class RunBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request: PurgeRequest
    token: str = Field(min_length=8, max_length=64)


@router.post(
    "/purge/run",
    status_code=202,
    response_model=schemas.Job,
    responses={409: {"description": "plan_changed: confirm the new plan, in `plan`"}},
)
def purge_run(body: RunBody, session: Db, enqueue: Queue, bus: Redis) -> Json:
    """Queue the purge for a confirmed plan. Refused with ``plan_changed`` (and the new
    plan) if what it would delete changed since the plan was shown."""
    with session.begin():
        plan = _plan(session, bus, body.request)
        if plan.token != body.token:
            raise PlanChanged(
                "What this would delete changed since it was shown.",
                suggested_action="Read the new plan in `plan` and confirm it.",
                extensions={"plan": PurgePlan.model_validate(plan.view()).model_dump(mode="json")},
            )
        if plan.empty:
            raise ValidationFailed(
                "Nothing to delete: every target was refused or is already gone.",
                suggested_action="Read `blocked` in POST /purge/plan for why.",
            )
        view = plan.view()
        job, first = job_service.create_purge_job(
            session,
            request=body.request.model_dump(mode="json"),
            token=body.token,
            counts={k: int(v) for k, v in view["counts"].items()},
        )
        out = job_service.job_view(session, job)
    enqueue(first)
    job_service.after_commit(bus, job.id)
    return out


class AdapterOn(BaseModel):
    version_id: str
    lineage_id: str
    lineage_name: str


class PretrainedModel(BaseModel):
    name: str
    display: str
    role: str
    uses: str
    stops: str
    repo_id: str
    revision: str
    licence: str
    purpose: str
    catalog_bytes: int
    weights_bytes: int
    files: int
    pulled: bool
    pulled_at: datetime | None
    disk_bytes: int
    folder: str
    pull_command: str
    source_kind: str = "catalog"
    family: str = ""
    external: bool = False
    adapters: list[AdapterOn] = []
    """Adapter versions trained on it that still hold weights; its files cannot be removed
    while there are any (REG-1.3, ADR-0015 Addendum B)."""


class PretrainedList(BaseModel):
    items: list[PretrainedModel]
    disk_bytes: int


@router.get("/pretrained-models", response_model=PretrainedList, tags=["models"])
def pretrained_models(session: Db) -> Json:
    """The downloaded models (REG-1.5): every allow-list entry, pulled or not, with what
    uses it, the adapters trained on it (REG-1.3) and the bytes it holds."""
    from stratal.purge.plan import adapters_on

    data_dir = get_settings().data_dir
    items: list[dict[str, Any]] = []
    for state in states(data_dir):
        rows = adapters_on(session, state.model)
        items.append({**state.view(data_dir), "adapters": rows})
    return {"items": items, "disk_bytes": sum(int(i["disk_bytes"]) for i in items)}


@router.get("/pretrained-models/{name}/inspect", tags=["models"])
def inspect_pretrained(
    name: str,
    component: str | None = Query(default=None),
) -> Json:
    """Header-only inspection of a pulled allow-list model (REG-1.9, REG-1.10, ADR-0030)."""
    from stratal.pretrained.inspect import inspect_pretrained_model

    report = inspect_pretrained_model(get_settings().data_dir, name, component=component)
    return report.model_dump(mode="json")


@router.get("/inspect-files", tags=["models"])
def inspect_files() -> Json:
    """List files and folders in ``.\\inspect\\`` with safety pre-checks (REG-1.9, Frame E3)."""
    from stratal.pretrained.inspect import list_inspect_files

    settings = get_settings()
    items = list_inspect_files(settings.inspect_dir)
    return {
        "folder_shown": settings.inspect_dir_shown,
        "items": [i.model_dump(mode="json") for i in items],
    }


@router.get("/inspect-files/{rel_path:path}/inspect", tags=["models"])
def inspect_dropped_file(
    rel_path: str,
    component: str | None = Query(default=None),
) -> Json:
    """Header-only inspection of a file or folder under ``.\\inspect\\`` (REG-1.9, ADR-0030)."""
    from stratal.pretrained.inspect import inspect_path, resolve_contained

    root = get_settings().inspect_dir
    target = resolve_contained(root, rel_path)
    report = inspect_path(
        target,
        source_kind="inspect_file",
        source_id=rel_path,
        display_name=target.name,
        component=component,
    )
    return report.model_dump(mode="json")
