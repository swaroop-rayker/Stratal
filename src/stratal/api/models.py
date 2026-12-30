"""The model registry and retention (docs/API.md §3.9; REG-1.1, REG-1.2, REG-2; ADR-0015).

Lineages and versions; pins; disk use measured on disk; re-train; the retention
dry run and run; ``/predict``, forwarded to the inference service (REG-1.4).
"""

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from stratal.api import schemas
from stratal.api.jobs import Db, Limit, Queue, Redis
from stratal.api.problem import PROBLEM_JSON
from stratal.core.bus import Bus
from stratal.core.errors import AdapterNotServable, DependencyUnavailable
from stratal.core.settings import get_settings
from stratal.image.sample_gen_stage import SampleGenRequest
from stratal.registry import retention, store
from stratal.runtime import jobs as job_service

router = APIRouter(tags=["models"])
Json = dict[str, Any]

VersionState = Literal["base", "partial", "trained"]


def _page(items: list[Json], cursor: str | None, limit: int) -> Json:
    start = int(cursor) if cursor and cursor.isdigit() else 0
    end = start + limit
    return {"items": items[start:end], "next_cursor": str(end) if end < len(items) else None}


def _use(session: Db, bus: Bus) -> retention.InUse:
    loaded, ok = retention.loaded_from(bus.get_inference_loaded)
    return retention.in_use(session, loaded, redis_ok=ok)


def _with_decisions(rows: list[Json], found: dict[str, tuple[str, str]]) -> list[Json]:
    for row in rows:
        action, reason = found.get(row["id"], ("none", "weights already deleted"))
        row["retention_action"] = action
        row["retention_reason"] = reason
    return rows


def _retention_info(session: Db, lineage_id: str) -> Json:
    keep, source = retention.effective_keep(retention.read_values(session), lineage_id)
    return {
        "keep_intermediate": "all" if keep is None else keep,
        "source": source,
        "last_run": retention.last_run(session, lineage_id),
    }


@router.get("/models", response_model=schemas.ModelLineageList)
def list_models(
    session: Db,
    state: Annotated[
        VersionState | None, Query(description="Lineages with a version in this state.")
    ] = None,
    task: Annotated[str | None, Query(max_length=40)] = None,
    q: Annotated[str | None, Query(max_length=200, description="Name substring.")] = None,
    limit: Limit = 50,
    cursor: str | None = None,
) -> Json:
    """Model lineages, most recently updated first (REG-1.2)."""
    return _page(store.list_lineages(session, state=state, task=task, q=q), cursor, limit)


# Before /models/{lineage_id}, which would otherwise take "compare" for a lineage ID.
@router.get("/models/compare/candidates", response_model=schemas.CompareCandidates)
def compare_candidates(
    session: Db,
    split: Annotated[str, Query(description="The split version the versions were tested on.")],
) -> Json:
    """Every trained version on a split, newest first, with its main test metric, or why it
    has none and whether it can be scored on test once (EVAL-1.3, SCR-11 v2 frame B)."""
    from stratal.db.engine import get_engine
    from stratal.registry import compare

    return compare.candidates(session, get_engine(), get_settings().data_dir, split)


@router.get("/models/compare", response_model=schemas.Comparison)
def compare_versions(
    session: Db,
    split: Annotated[str, Query(description="The split version every version was tested on.")],
    v: Annotated[list[str], Query(description="2 to 6 version IDs, in column order.")],
) -> Json:
    """Two to six versions on one test split, side by side (EVAL-1.3): the task's test
    metrics, accuracy's Wilson 95 % interval, the best per metric, and per-class F1."""
    from stratal.db.engine import get_engine
    from stratal.registry import compare

    return compare.compare(session, get_engine(), get_settings().data_dir, split, v)


@router.get("/models/{lineage_id}", response_model=schemas.ModelLineageDetail)
def get_model(
    lineage_id: str,
    session: Db,
    bus: Redis,
    state: VersionState | None = None,
    weights: Annotated[
        Literal["present", "deleted"] | None,
        Query(description="'deleted' lists versions whose weights retention removed."),
    ] = None,
) -> Json:
    """One lineage and its versions, newest first, each with what retention does to it."""
    detail = store.lineage_detail(session, lineage_id, state=state, weights=weights)
    _with_decisions(
        detail["versions"], retention.decisions(session, lineage_id, _use(session, bus))
    )
    detail["retention"] = _retention_info(session, lineage_id)
    return detail


@router.get("/models/{lineage_id}/disk", response_model=schemas.DiskReport)
def lineage_disk(lineage_id: str, session: Db) -> Json:
    """Disk use measured on disk, by part, against the registry's records (REG-2.11)."""
    return retention.disk_report(session, get_settings().data_dir, lineage_id)


def _version(session: Db, bus: Bus, version_id: str) -> Json:
    detail = store.version_detail(session, version_id)
    found = retention.decisions(session, detail["lineage_id"], _use(session, bus))
    return _with_decisions([detail], found)[0]


@router.get("/model-versions/{version_id}", response_model=schemas.ModelVersionDetail)
def get_model_version(version_id: str, session: Db, bus: Redis) -> Json:
    """Everything that made a version: config, dataset version, job, parent, metrics and
    the per-epoch history (REG-1.1); and what retention does to it."""
    return _version(session, bus, version_id)


@router.post("/model-versions/{version_id}/pin", response_model=schemas.ModelVersionDetail)
def pin_version(version_id: str, session: Db, bus: Redis) -> Json:
    """Exempt a version from retention (REG-2.5). ``409`` unless it is trained with its
    weights on disk."""
    with session.begin():
        store.pin(session, version_id)
    return _version(session, bus, version_id)


@router.delete("/model-versions/{version_id}/pin", response_model=schemas.ModelVersionDetail)
def unpin_version(version_id: str, session: Db, bus: Redis) -> Json:
    """Unpin. Nothing is deleted now: ``retention_action`` says whether the next cleanup
    will delete it."""
    with session.begin():
        store.unpin(session, version_id)
    return _version(session, bus, version_id)


@router.post("/model-versions/{version_id}/score-test", status_code=202, response_model=schemas.Job)
def score_version(version_id: str, session: Db, enqueue: Queue, bus: Redis) -> Json:
    """Score on test, once, a trained network version that has no test metrics (EVAL-1.3;
    the owner's exception to K8). ``409`` if it has them, is being scored, is classical,
    or its weights were deleted (``weights_deleted``)."""
    with session.begin():
        job, first = job_service.create_score_job(session, version_id)
        view = job_service.job_view(session, job)
    enqueue(first)
    job_service.after_commit(bus, job.id)
    return view


@router.post("/model-versions/{version_id}/retrain", status_code=202, response_model=schemas.Job)
def retrain_version(version_id: str, session: Db, enqueue: Queue, bus: Redis) -> Json:
    """Start a run with the version's exact config and dataset version (REG-2.7). Its
    metrics match within NFR-4's tolerance, not exactly."""
    with session.begin():
        job, first = job_service.create_retrain_job(session, version_id)
        view = job_service.job_view(session, job)
    enqueue(first)
    job_service.after_commit(bus, job.id)
    return view


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lineage_id: str | None = Field(default=None, description="One lineage; null for all.")
    values: retention.RetentionValues | None = Field(
        default=None, description="Settings to plan with instead of the saved ones."
    )


@router.post("/retention/plan", tags=["retention"], response_model=schemas.RetentionPlan)
def retention_plan(body: PlanRequest, session: Db, bus: Redis) -> Json:
    """The dry run (REG-2.9): what retention would delete, keep and refuse. Changes nothing."""
    if body.lineage_id is not None:
        store.get_lineage(session, body.lineage_id)
    return retention.build_plan(
        session,
        use=_use(session, bus),
        lineage_ids=[body.lineage_id] if body.lineage_id else None,
        values=body.values,
    )


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lineage_id: str | None = Field(default=None, description="One lineage; null for all.")
    dry_run: bool = Field(default=False, description="Log what would go; change nothing.")


@router.post("/retention/run", tags=["retention"], status_code=202, response_model=schemas.Job)
def retention_run(body: RunRequest, session: Db, enqueue: Queue, bus: Redis) -> Json:
    """Queue a retention job (REG-2.9). It applies the saved settings, as after a run."""
    with session.begin():
        if body.lineage_id is not None:
            store.get_lineage(session, body.lineage_id)
        job, first = job_service.create_retention_job(
            session,
            lineage_ids=[body.lineage_id] if body.lineage_id else None,
            dry_run=body.dry_run,
            reason="requested",
        )
        view = job_service.job_view(session, job)
    enqueue(first)
    job_service.after_commit(bus, job.id)
    return view


# -- /predict (REG-1.4, ADR-0016 rule 1) --------------------------------------------

Forward = Callable[[dict[str, Any]], tuple[int, dict[str, Any]]]
"""Send a body to the inference service's ``/predict``: ``(status, JSON body)``."""


def _forward_http(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """POST to the inference service with the standard library: the API image keeps no
    HTTP client dependency, and no ML library (ADR-0016)."""
    settings = get_settings()
    request = urllib.request.Request(
        f"{settings.inference_url}/predict",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=settings.inference_timeout_s) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read())
        except ValueError:
            return exc.code, {"code": "internal_error", "detail": f"HTTP {exc.code}"}
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise DependencyUnavailable(
            f"The inference service at {settings.inference_url} did not answer ({exc}).",
            suggested_action="Start it with the GPU profile: docker compose --profile gpu "
            "up -d inference",
        ) from None


def get_forward() -> Forward:
    """Dependency, so tests can call the inference app in process."""
    return _forward_http


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_b64: str | None = Field(default=None, description="An image file, base64-encoded.")
    blob: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="An image already in the data folder, by its SHA-256 (a dataset row's "
        "sha256 or derived_sha256).",
    )
    record: dict[str, Any] | None = Field(
        default=None,
        description="A table model's input (M10): one value per feature column, by name, "
        "null to impute; the target left out (ADR-0019 rule 21).",
    )
    text: str | None = Field(default=None, description="A text model's input (M10).")


@router.post(
    "/models/{version_id}/predict",
    response_model=schemas.Prediction,
    responses={
        409: {
            "description": "gpu_busy, weights_deleted, weights_unreadable, not_servable or a "
            "partial version"
        },
        422: {
            "description": "wrong_input: an input the version does not take; "
            "adapter_not_servable: an LLM adapter or its pulled base (LLM-5.1)"
        },
    },
)
def predict(
    version_id: str,
    body: PredictRequest,
    session: Db,
    forward: Annotated[Forward, Depends(get_forward)],
) -> Any:
    """A prediction from a registered version (REG-1.4). Runs on the GPU when it is free;
    while a job holds it, a small model runs on the CPU and the result says so; a large
    one is refused with ``gpu_busy`` (decision 2). Send the input the version takes: an
    image (``image_b64`` or ``blob``), a table ``record`` or a ``text``; another is
    ``wrong_input``. Classical models run on the CPU (ADR-0019 rules 20 and 21)."""
    version = store.get_version(session, version_id)  # 404 here, before the service
    if version.weights_kind == "pulled":
        raise AdapterNotServable(
            f"{version_id} is a pulled base ({version.base_model}); /predict serves trained "
            "models and fine-tuned adapters.",
            suggested_action="Fine-tune an adapter on this base or use Chat for the base LLM.",
        )
    if version.weights_kind == "adapter":
        base_ref = str(version.base_model or "")
        if not base_ref.startswith("version:"):
            from stratal.core.errors import ModelNotAllowed
            from stratal.pretrained.catalog import get_model as get_pretrained
            from stratal.pretrained.status import models_dir

            base_name = base_ref.split("@")[0]
            try:
                base_entry = get_pretrained(
                    base_name, models_dir=models_dir(get_settings().data_dir)
                )
                role = base_entry.role
            except ModelNotAllowed:
                role = "llm_base"
            if role == "llm_base":
                raise AdapterNotServable(
                    f"{version_id} is an adapter of the LLM ({version.base_model}); /predict "
                    "serves models and encoder/vision/seq2seq/builder adapters, while the LLM "
                    "is served by Ollama from a GGUF file.",
                    suggested_action="Read the adapter's held-out loss and adapter_eval report on "
                    "its version page; chat uses the base LLM.",
                )
            if role == "image_gen":
                raise AdapterNotServable(
                    f"{version_id} is an image-generation LoRA ({version.base_model}); use Chat "
                    "or POST /generations instead of /predict.",
                    suggested_action="Generate images on the Chat or Images screen with this LoRA.",
                )
    status, payload = forward({"version_id": version_id, **body.model_dump(exclude_none=True)})
    if status >= 400:
        return JSONResponse(status_code=status, content=payload, media_type=PROBLEM_JSON)
    return payload


class GenerateRequest(BaseModel):
    """Autoregressive text generation request for a from-scratch LM/MoE version (LLM-6.1)."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=8_000)
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0, le=200)
    top_p: float = Field(default=0.95, ge=0.05, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=2.0)
    seed: int | None = Field(default=None, ge=0)


def _forward_generate_http(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    settings = get_settings()
    request = urllib.request.Request(
        f"{settings.inference_url}/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=settings.inference_timeout_s) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read())
        except ValueError:
            return exc.code, {"code": "internal_error", "detail": f"HTTP {exc.code}"}
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise DependencyUnavailable(
            f"The inference service at {settings.inference_url} did not answer ({exc}).",
            suggested_action="Start it with the GPU profile: docker compose --profile gpu "
            "up -d inference",
        ) from None


def get_forward_generate() -> Forward:
    return _forward_generate_http


@router.post("/models/{version_id}/generate")
def generate_text(
    version_id: str,
    body: GenerateRequest,
    session: Db,
    forward: Annotated[Forward, Depends(get_forward_generate)],
) -> Any:
    """Autoregressive completion from a registered from-scratch LM/MoE version (LLM-6.1)."""
    version = store.get_version(session, version_id)
    if version.weights_kind != "full":
        raise AdapterNotServable(
            f"{version_id} is not a full trained language model; /generate serves from-scratch "
            "LM/MoE models trained in Stratal.",
            suggested_action="Use a trained Decoder or MoE language model version.",
        )
    status, payload = forward({"version_id": version_id, **body.model_dump(exclude_none=True)})
    if status >= 400:
        return JSONResponse(status_code=status, content=payload, media_type=PROBLEM_JSON)
    return payload


@router.post("/models/{version_id}/sample", status_code=202)
def sample_generative_model(
    version_id: str,
    body: SampleGenRequest,
    session: Db,
    enqueue: Queue,
    bus: Redis,
) -> Json:
    """Queue reproducible image sampling from a trained GAN/DiT/UNet version (IMG-1.5)."""
    with session.begin():
        row, job, first = job_service.create_sample_gen_job(session, version_id, body)
        out: Json = {
            "generation_id": row.id,
            "job_id": job.id,
            "state": job.state,
            "seed": row.seed,
            "images": row.images,
            "sampler": row.sampler,
            "model_version_id": version_id,
        }
    enqueue(first)
    job_service.after_commit(bus, job.id)
    return out


class M19PredictRequest(BaseModel):
    """Interactive inference request for M19 dense/multimodal versions (REG-1.4, ADR-0033)."""

    model_config = ConfigDict(extra="forbid")

    image_b64: str | None = Field(default=None, max_length=16_000_000)
    blob: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    conf_threshold: float | None = Field(default=None, ge=0.001, le=0.99)
    nms_iou: float | None = Field(default=None, ge=0.05, le=0.95)
    mode: Literal["zero_shot", "retrieve"] | None = None
    candidate_labels: list[str] | None = Field(default=None, max_length=64)
    query: str | None = Field(default=None, max_length=1_000)
    prompt: str | None = Field(default=None, max_length=2_000)
    top_k: int | None = Field(default=None, ge=0, le=200)
    max_tokens: int | None = Field(default=None, ge=1, le=128)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.05, le=1.0)
    seed: int | None = Field(default=None, ge=0)


def _forward_m19_predict_http(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    settings = get_settings()
    request = urllib.request.Request(
        f"{settings.inference_url}/m19-predict",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=settings.inference_timeout_s) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read())
        except ValueError:
            return exc.code, {"code": "internal_error", "detail": f"HTTP {exc.code}"}
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise DependencyUnavailable(
            f"The inference service at {settings.inference_url} did not answer ({exc}).",
            suggested_action="Start it with the GPU profile: docker compose --profile gpu "
            "up -d inference",
        ) from None


def get_forward_m19_predict() -> Forward:
    return _forward_m19_predict_http


@router.post("/models/{version_id}/m19-predict")
def predict_m19(
    version_id: str,
    body: M19PredictRequest,
    session: Db,
    forward: Annotated[Forward, Depends(get_forward_m19_predict)],
) -> Any:
    """Interactive inference for trained detection, segmentation, CLIP, and captioner models
    (REG-1.4, EVAL-1.9, ADR-0033 §4)."""
    version = store.get_version(session, version_id)
    if version.weights_kind != "full":
        raise AdapterNotServable(
            f"{version_id} is not a full trained model; /m19-predict serves trained dense "
            "prediction and multimodal models.",
            suggested_action="Use a trained detection, segmentation, CLIP, or captioner version.",
        )
    status, payload = forward({"version_id": version_id, **body.model_dump(exclude_none=True)})
    if status >= 400:
        return JSONResponse(status_code=status, content=payload, media_type=PROBLEM_JSON)
    return payload
