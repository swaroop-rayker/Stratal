"""Creating, cancelling and retrying jobs, and the shape the API returns (API.md §3.3).

Functions here change rows inside the caller's transaction. Anything that must
happen after the commit (enqueueing a task, raising a control flag, notifying
live viewers) is returned to the caller or done through :func:`after_commit`.
"""

import contextlib
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from stratal.core.bus import LIVE_GLOBAL, Bus, live_channel
from stratal.core.errors import (
    Conflict,
    FieldProblem,
    InvalidStateTransition,
    NotFound,
    SourceNotFound,
    StratalError,
    ValidationFailed,
    VramExceedsNfr1,
)
from stratal.data import registry, transform, transform_stage
from stratal.db.models import Checkpoint, Dataset, DatasetVersion, Job, JobStage, ModelVersion
from stratal.hpo.config import StudyRequest
from stratal.ml.params import ClassicalConfig
from stratal.mon.events import utc_now
from stratal.registry import store as model_registry
from stratal.runtime import stages as stage_registry
from stratal.runtime.states import (
    TERMINAL,
    Actor,
    check_transition,
    record_creation,
    transition,
)
from stratal.train.config import (
    AdapterConfig,
    LoraConfig,
    LoraStageConfig,
    QloraConfig,
    TrainConfig,
    TrainRequest,
    adapter_estimate_for_model,
    qlora_estimate_for_model,
)

_SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]{1,62}$")


class FolderSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["folder"] = "folder"
    path: str = Field(description="Folder as the workers see it, e.g. /sources/coco10k.")


class PipelineRequest(BaseModel):
    """``POST /jobs`` with ``kind: pipeline``."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["pipeline"]
    dataset: str | None = Field(
        default=None,
        description="Dataset slug; created if it does not exist. Required with 'source'; "
        "with 'from_version' it defaults to that version's dataset and must match it.",
    )
    source: FolderSource | None = Field(
        default=None, description="Start from a folder: the pipeline begins with ingest."
    )
    from_version: str | None = Field(
        default=None,
        description="Start from an existing version: the pipeline runs the stages after "
        "the one that made it.",
    )
    stages: dict[str, dict[str, Any]] = Field(
        default_factory=lambda: dict[str, dict[str, Any]](),
        description="Per-stage overrides of the default config.",
    )
    until_stage: str | None = Field(default=None, description="Stop after this stage.")
    target: Literal["rag", "lm"] | None = Field(
        default=None,
        description="For text_corpus: 'rag' (chunk -> index, default) or 'lm' "
        "(split -> train_tokenizer, DATA-4.9, ADR-0031).",
    )
    dataset_type: (
        Literal[
            "image_caption",
            "labelled_images",
            "tabular",
            "labelled_text",
            "text_corpus",
            "instruction_pairs",
            "parallel_text",
        ]
        | None
    ) = Field(
        default=None,
        description="Decides the stages and their defaults (DATA-5.2). 'image_caption': ingest "
        "to evaluate. 'labelled_images': ingest, clean, preprocess, split, with labels from "
        "class folders or a CSV. 'tabular': ingest (one CSV or Parquet table, "
        "stages.ingest.table.target required), transform (only with "
        "stages.transform.operations, on the raw version), clean_table, split. "
        "'labelled_text': ingest "
        "(JSONL or TXT), clean_text, split, tokenize. 'parallel_text': ingest (sentence pairs, "
        "stages.ingest.pairs_text.source_lang and target_lang required), clean_text, split "
        "(DATA-5.4). Null: the type of 'from_version' if it "
        "has one, else image_caption.",
    )

    @model_validator(mode="after")
    def _one_start(self) -> "PipelineRequest":
        if (self.source is None) == (self.from_version is None):
            raise ValueError("give exactly one of 'source' and 'from_version'")
        if self.source is not None and self.dataset is None:
            raise ValueError("'dataset' is required when starting from 'source'")
        return self


@dataclass(frozen=True)
class Enqueue:
    """A task to send once the transaction that decided it has committed."""

    job_id: str
    idx: int
    queue: str


def config_hash(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def next_job_id(session: Session) -> str:
    number = session.execute(text("SELECT nextval('job_id_seq')")).scalar_one()
    return f"job_{int(number):04d}"


def create_job_from_plan(
    session: Session,
    *,
    kind: str,
    spec: dict[str, Any],
    plan: list[tuple[str, dict[str, Any]]],
    dataset_id: int | None = None,
    input_version_id: str | None = None,
    queues: dict[str, str] | None = None,
) -> tuple[Job, Enqueue]:
    """Insert a queued job with one stage per ``(name, config)`` in ``plan``.

    ``input_version_id`` is the version the first stage consumes, if any. ``queues``
    overrides a stage's queue by name (a training run on the CPU, ADR-0014 rule 8).
    """
    job = Job(
        id=next_job_id(session),
        kind=kind,
        state="queued",
        spec=spec,
        dataset_id=dataset_id,
        input_version_id=input_version_id,
        attempt=0,
        current_stage_idx=0,
    )
    session.add(job)
    session.flush()
    first_queue = "cpu"
    for idx, (name, config) in enumerate(plan):
        definition = stage_registry.get_stage(name)
        if definition is None:
            raise ValidationFailed(f"Unknown stage {name!r}.")
        queue = (queues or {}).get(name, definition.queue)
        if idx == 0:
            first_queue = queue
        session.add(
            JobStage(
                job_id=job.id,
                idx=idx,
                name=name,
                queue=queue,
                status="queued" if idx == 0 else "pending",
                config=config,
                config_hash=config_hash(config),
                input_version_id=input_version_id if idx == 0 else None,
                cache_hit=False,
            )
        )
    session.flush()
    record_creation(session, job)
    return job, Enqueue(job.id, 0, first_queue)


def field_problems(stage: str, exc: ValidationError) -> list[FieldProblem]:
    """A stage config's validation errors, each at ``["stages", stage, …]``."""
    return [
        FieldProblem(
            loc=["stages", stage, *error["loc"]],
            msg=error["msg"],
            code=error["type"],
        )
        for error in exc.errors()
    ]


def _start_from_version(
    session: Session, request: PipelineRequest
) -> tuple[str, str, str, str | None]:
    """For ``from_version``: the version ID, its dataset's slug, the stage that made it
    and its dataset type."""
    version_id = str(request.from_version)
    try:
        version = registry.get_version(session, version_id)
    except NotFound as exc:
        raise ValidationFailed(
            f"from_version {version_id!r} is not a known dataset version.",
            suggested_action="List versions with GET /datasets/{slug}/versions and use one.",
            errors=[FieldProblem(loc=["from_version"], msg="unknown version", code="not_found")],
        ) from exc
    dataset = session.get(Dataset, version.dataset_id)
    slug = dataset.slug if dataset is not None else ""
    if request.dataset is not None and request.dataset != slug:
        raise ValidationFailed(
            f"Version {version_id} belongs to dataset {slug!r}, not {request.dataset!r}.",
            suggested_action="Leave 'dataset' out, or name the version's own dataset.",
        )
    return version_id, slug, version.stage, version.dtype


def _dataset_type(request: PipelineRequest, version_dtype: str | None) -> str:
    """The pipeline's dataset type: as requested, else the input version's, else image_caption."""
    if request.dataset_type is None:
        return version_dtype or stage_registry.IMAGE_CAPTION
    # Versions of an image–caption pipeline have no type until the filter stage validates it.
    actual = version_dtype or stage_registry.IMAGE_CAPTION
    if request.from_version is not None and actual != request.dataset_type:
        raise ValidationFailed(
            f"Version {request.from_version} is {actual}, not {request.dataset_type}.",
            suggested_action="Leave 'dataset_type' out to use the version's own type.",
            errors=[FieldProblem(loc=["dataset_type"], msg="does not match", code="conflict")],
        )
    return request.dataset_type


def _stage_overrides(dtype: str, request: PipelineRequest, name: str) -> dict[str, Any]:
    """The type's defaults for stage ``name`` with the request's overrides on top."""
    return {
        **stage_registry.TYPE_DEFAULTS.get(dtype, {}).get(name, {}),
        **request.stages.get(name, {}),
    }


_INGEST_KIND: dict[str, str | None] = {
    "image_caption": None,
    "labelled_images": "label_from",
    "tabular": "table",
    "labelled_text": "text",
    "text_corpus": "corpus",
    "instruction_pairs": "pairs",
    "parallel_text": "pairs_text",
}
"""The ingest field each dataset type needs set (and every other type leaves unset)."""


def _label_problems(dtype: str, plan: list[tuple[str, dict[str, Any]]]) -> list[FieldProblem]:
    """Ingest's labels, table or text settings must match the dataset type (DATA-5.2)."""
    wanted = _INGEST_KIND.get(dtype)
    for name, config in plan:
        if name != "ingest":
            continue
        for field_name in ("label_from", "table", "text", "corpus", "pairs"):
            given = config.get(field_name) is not None
            if given == (field_name == wanted):
                continue
            msg = (
                f"{dtype} needs stages.ingest.{field_name}"
                if field_name == wanted
                else f"{field_name} is only for dataset_type "
                f"{next(t for t, f in _INGEST_KIND.items() if f == field_name)}"
            )
            return [FieldProblem(loc=["stages", "ingest", field_name], msg=msg, code="invalid")]
    return []


def _check_transform(session: Session, version_id: str, config: dict[str, Any]) -> None:
    """Rule 26: the operations are checked against the raw version's schema before the job is
    queued, so a refused operation is a 422 naming its column, not a failed job."""
    from stratal.core.settings import get_settings

    _, manifest = registry.manifest_for(session, get_settings().data_dir, version_id)
    schema = transform_stage.input_schema(manifest, version_id=version_id)
    transform.plan(schema, transform.TransformConfig.model_validate(config).operations)


def create_pipeline_job(session: Session, request: PipelineRequest) -> tuple[Job, Enqueue]:
    """Validate a pipeline request, resolve every stage's config and queue the job."""
    available = stage_registry.registered()
    input_version_id: str | None = None
    version_dtype: str | None = None
    made_by: str | None = None
    if request.from_version is not None:
        input_version_id, slug, made_by, version_dtype = _start_from_version(session, request)
    else:
        slug = str(request.dataset)
    dtype = _dataset_type(request, version_dtype)
    if dtype == "text_corpus" and (
        request.target == "lm"
        or made_by == "split"
        or request.until_stage in ("split", "train_tokenizer")
        or "train_tokenizer" in request.stages
        or "split" in request.stages
    ):
        order = stage_registry.TEXT_CORPUS_LM_ORDER
    else:
        order = stage_registry.PIPELINE_ORDERS[dtype]
    names = [name for name in order if name in available]
    all_names = list(names)
    if made_by is not None:
        if made_by not in order:
            raise ValidationFailed(
                f"Version {input_version_id} was made by {made_by!r}, which a {dtype} "
                "pipeline does not run.",
                suggested_action=f"A {dtype} pipeline runs: {', '.join(order)}.",
            )
        names = [n for n in names if order.index(n) > order.index(made_by)]
        if not names:
            raise ValidationFailed(
                f"Version {input_version_id} was made by {made_by!r}, the last stage available; "
                "there is nothing after it to run.",
                suggested_action=f"Stages available now: {', '.join(all_names)}.",
            )
    if "transform" in request.stages and made_by not in (None, "ingest"):
        raise ValidationFailed(
            f"Version {input_version_id} is a {made_by} version; a transform applies to a "
            "table's raw (ingest) version only (ADR-0019 Addendum B rule 25).",
            suggested_action="Start from the raw version, with the operations edited there.",
            errors=[
                FieldProblem(loc=["stages", "transform"], msg="needs a raw version", code="invalid")
            ],
        )
    # An optional stage runs only when the request configures it (rule 25).
    names = [n for n in names if n not in stage_registry.OPTIONAL_STAGES or n in request.stages]
    if not _SLUG.match(slug):
        raise ValidationFailed(
            f"Dataset name {slug!r} is not a valid slug.",
            suggested_action="Use 2 to 63 lowercase letters, digits, '-' or '_'.",
        )
    unknown = sorted(set(request.stages) - set(names))
    if unknown:
        raise ValidationFailed(
            f"Unknown, not yet available or not run here: stage(s) {', '.join(unknown)}.",
            suggested_action=f"Stages this request would run: {', '.join(names)}.",
        )
    if request.until_stage is not None:
        if request.until_stage not in names:
            raise ValidationFailed(
                f"until_stage {request.until_stage!r} is not one of the stages this request runs.",
                suggested_action=f"Stages this request would run: {', '.join(names)}.",
            )
        names = names[: names.index(request.until_stage) + 1]
    if request.source is not None and not Path(request.source.path).is_dir():
        raise SourceNotFound(
            f"Source folder {request.source.path} does not exist or is not a folder.",
            suggested_action="Put the folder under the mounted sources directory "
            "(/sources in the containers) and use that path.",
        )

    plan: list[tuple[str, dict[str, Any]]] = []
    problems: list[FieldProblem] = []
    for name in names:
        try:
            model = available[name].config_model.model_validate(
                _stage_overrides(dtype, request, name)
            )
        except ValidationError as exc:
            problems.extend(field_problems(name, exc))
            continue
        plan.append((name, model.model_dump(mode="json")))
    problems.extend(_label_problems(dtype, plan))
    if problems:
        raise ValidationFailed(
            "A stage config did not pass validation.",
            suggested_action="Fix the fields listed in 'errors'.",
            errors=problems,
        )
    if input_version_id is not None and any(name == "transform" for name, _ in plan):
        _check_transform(session, input_version_id, dict(plan)["transform"])

    dataset = registry.ensure_dataset(
        session,
        slug=slug,
        modality=stage_registry.modality_of(dtype),
        source_uri=request.source.path if request.source is not None else None,
    )
    spec = request.model_dump(mode="json")
    spec["dataset"] = slug
    spec["dataset_type"] = dtype
    spec["stages"] = dict(plan)
    return create_job_from_plan(
        session,
        kind="pipeline",
        spec=spec,
        plan=plan,
        dataset_id=dataset.id,
        input_version_id=input_version_id,
    )


def create_train_job(session: Session, request: TrainRequest) -> tuple[Job, Enqueue]:
    """Validate a training request and queue a one-stage ``train`` job (RUN-1.1, ADR-0014).

    The dataset version must be a split of a labelled-images dataset. A run on
    ``device: cpu`` goes to the CPU queue; ``gpu`` and ``auto`` to the GPU queue.
    """
    version_id = request.dataset_version
    loc: list[str | int] = ["dataset_version"]
    try:
        version = registry.get_version(session, version_id)
    except NotFound as exc:
        raise ValidationFailed(
            f"dataset_version {version_id!r} is not a known dataset version.",
            suggested_action="List versions with GET /datasets/{slug}/versions and use one.",
            errors=[FieldProblem(loc=loc, msg="unknown version", code="not_found")],
        ) from exc
    if request.classical is not None:
        return _create_classical_job(session, request.classical, version)
    if request.qlora is not None:
        return _create_qlora_job(session, request.qlora, version)
    if request.lora is not None:
        return _create_lora_job(session, request.lora, version)
    if request.seq2seq is not None:
        return _create_seq2seq_job(session, request.seq2seq, version)
    if request.adapter is not None:
        return _create_adapter_job(session, request.adapter, version)
    assert request.config is not None
    resolved = check_network(session, version, request.config)
    return _create_network_job(session, version, resolved, kind="train", spec={"kind": "train"})


def check_network(session: Session, version: DatasetVersion, config: TrainConfig) -> TrainConfig:
    """A network's run checked against its dataset version, as ``POST /jobs`` does
    (RUN-1.1, ADR-0017 rule 4), with the checkpoint interval fixed into it. Raises
    :class:`ValidationFailed` naming the field."""
    from stratal.build.io import TRAINS_ON
    from stratal.build.spec_v2 import GraphSpecV2

    version_id = version.version_id
    loc: list[str | int] = ["dataset_version"]
    is_hybrid_run = (
        (config.secondary_dataset_version is not None or config.hybrid_mode is not None)
        and version.dtype == stage_registry.IMAGE_CAPTION
        and version.stage == "split"
    )
    is_v2_multi = (
        isinstance(config.model.graph, GraphSpecV2)
        and version.dtype in (stage_registry.IMAGE_CAPTION, "parallel_text")
        and version.stage == "split"
    )
    trains_on = TRAINS_ON.get(version.dtype or "")
    if not is_v2_multi and not is_hybrid_run and (trains_on is None or version.stage != trains_on):
        made = f"a {version.stage} version of type {version.dtype or 'none'}"
        raise ValidationFailed(
            f"Version {version_id} is {made}; a network trains on a split of labelled images "
            "or of a table, or on a tokenize version of labelled text (ADR-0019 rule 12).",
            suggested_action="Run the dataset's pipeline to the end and train on its output.",
            errors=[FieldProblem(loc=loc, msg="not a trainable version", code="invalid")],
        )
    if config.secondary_dataset_version is not None:
        try:
            sec_ver = registry.get_version(session, config.secondary_dataset_version)
        except NotFound as exc:
            raise ValidationFailed(
                f"secondary_dataset_version {config.secondary_dataset_version!r} was not found.",
                errors=[
                    FieldProblem(
                        loc=["config", "secondary_dataset_version"],
                        msg="unknown version",
                        code="not_found",
                    )
                ],
            ) from exc
        valid_sec = (
            sec_ver.dtype == stage_registry.TEXT_CORPUS
            and sec_ver.stage in ("train_tokenizer", "split")
        ) or (sec_ver.dtype == stage_registry.INSTRUCTION_PAIRS and sec_ver.stage == "split")
        if not valid_sec:
            raise ValidationFailed(
                f"secondary_dataset_version {sec_ver.version_id} is {sec_ver.stage} "
                f"({sec_ver.dtype}); Hybrid VLM expects a text_corpus train_tokenizer/split or "
                "instruction_pairs split.",
                errors=[
                    FieldProblem(
                        loc=["config", "secondary_dataset_version"],
                        msg="must be a text_corpus or instruction_pairs split",
                        code="invalid",
                    )
                ],
            )
    if config.hybrid_mode == "pretrained":
        from stratal.core.errors import ModelNotPulled
        from stratal.core.settings import get_settings
        from stratal.pretrained.catalog import local_path
        from stratal.pretrained.status import models_dir

        mdir = models_dir(get_settings().data_dir)
        for req_model in ("qwen3-1.7b", "clip-vit-b-32-laion2b"):
            try:
                local_path(mdir, req_model)
            except ModelNotPulled as exc:
                raise ValidationFailed(
                    exc.detail,
                    suggested_action=exc.suggested_action,
                    errors=[
                        FieldProblem(
                            loc=["config", "hybrid_mode"],
                            msg=f"{req_model} not pulled",
                            code="not_pulled",
                        )
                    ],
                ) from exc
    if (
        config.model.graph is None
        and not is_hybrid_run
        and version.dtype != stage_registry.LABELLED_IMAGES
    ):
        raise ValidationFailed(
            f"The reference model {config.model.name} takes images; {version_id} is "
            f"{version.dtype}.",
            suggested_action="Build a model for this dataset on SCR-08, or start from one of "
            "its templates.",
            errors=[
                FieldProblem(loc=["config", "model", "name"], msg="images only", code="invalid")
            ],
        )
    resolved = config
    if resolved.model.graph is not None:  # a builder spec: checked against the version's ends
        from stratal.build.blocks_store import make_block_resolver, resolve_and_snapshot_blocks
        from stratal.build.io import check_train_graph
        from stratal.build.spec_v2 import GraphSpecV2
        from stratal.core.settings import get_settings
        from stratal.db.engine import get_engine

        graph = resolved.model.graph
        if isinstance(graph, GraphSpecV2):
            graph = resolve_and_snapshot_blocks(graph, make_block_resolver(session))
            resolved = resolved.model_copy(
                update={"model": resolved.model.model_copy(update={"graph": graph})}
            )

        optimizer = (
            "adam"
            if resolved.optimizer == "adam"
            else "sgd_momentum"
            if resolved.momentum > 0
            else "sgd"
        )
        check_train_graph(get_engine(), get_settings().data_dir, graph, version_id, optimizer)
    if resolved.init_from is not None:
        check_fine_tune(session, version, resolved)
    if "checkpoint_every_s" not in resolved.model_fields_set:
        # The default comes from the settings saved on SCR-14 (OC-9), fixed into the
        # run's config now, so a later change never alters a running job (NFR-4).
        from stratal.core.settings import get_settings
        from stratal.runtime import limits

        minutes = limits.read(session, get_settings()).checkpoint_interval_min
        resolved = resolved.model_copy(update={"checkpoint_every_s": 60 * minutes})
    return resolved


def check_fine_tune(session: Session, version: DatasetVersion, config: TrainConfig) -> Any:
    """A fine-tune's checks (RUN-1.10, ADR-0014 Addendum A rules 2 to 4 and 7): the parent,
    its fit with the split, and the freeze list. Raises :class:`ValidationFailed` (or
    ``WeightsDeleted``) naming each problem; returns the checked ``FineTune``."""
    from stratal.build.io import graph_report
    from stratal.build.spec import GraphSpec
    from stratal.core.settings import get_settings
    from stratal.db.engine import get_engine
    from stratal.train import finetune

    engine, data_dir = get_engine(), get_settings().data_dir
    fine = finetune.check(session, engine, data_dir, config=config, version=version)
    finetune.refuse(fine)
    report = (
        graph_report(engine, data_dir, config.model.graph, version.version_id, "adam")
        if isinstance(config.model.graph, GraphSpec)
        else None
    )
    problems = finetune.freeze_problems(config, report)
    if problems:
        raise ValidationFailed(
            "The freeze list has problems: " + "; ".join(p["msg"] for p in problems) + ".",
            suggested_action="Freeze only layers with weights, and leave something to train.",
            errors=problems,
        )
    if config.lora is not None:
        if config.model.graph is None:
            raise ValidationFailed(
                "Builder LoRA applies only to GraphSpec builder models, not reference models.",
                suggested_action="Use full fine-tuning (RUN-1.10) for reference models.",
                errors=[
                    FieldProblem(
                        loc=["config", "lora"],
                        msg="builder graphs only",
                        code="builder_lora_graph_only",
                    )
                ],
            )
        if fine.parent.version.weights_kind != "full":
            raise ValidationFailed(
                f"{fine.parent.version.id} is not a full trained builder version.",
                suggested_action="Select a full trained builder version to adapt with LoRA.",
                errors=[
                    FieldProblem(
                        loc=["config", "init_from"],
                        msg="must be a full trained version",
                        code="invalid",
                    )
                ],
            )
        parent_params = int(fine.parent.lineage.parameters or 0)
        if parent_params <= 1_000_000:
            raise ValidationFailed(
                f"Builder LoRA requires a model above 1,000,000 parameters (1 M); "
                f"{fine.parent.version.id} has {parent_params:,}. Use full fine-tuning "
                "(RUN-1.10) instead.",
                suggested_action="Leave lora unset to run full fine-tuning on small models.",
                errors=[
                    FieldProblem(
                        loc=["config", "lora"],
                        msg=f"model has {parent_params:,} parameters (must be > 1,000,000)",
                        code="builder_lora_too_small",
                    )
                ],
            )
    return fine


def _create_network_job(
    session: Session,
    version: DatasetVersion,
    resolved: TrainConfig,
    *,
    kind: str,
    spec: dict[str, Any],
) -> tuple[Job, Enqueue]:
    from stratal.build.spec_v2 import GraphSpecV2
    from stratal.train.config import GenEncodeConfig

    dataset = session.get(Dataset, version.dataset_id)
    config = resolved.model_dump(mode="json")
    stages_map: dict[str, dict[str, Any]] = {"train": config}
    plan: list[tuple[str, dict[str, Any]]] = [("train", config)]

    graph = resolved.model.graph
    if (
        isinstance(graph, GraphSpecV2)
        and graph.template is not None
        and graph.template.id in ("dit", "unet")
    ):
        params = dict(graph.template.params or {})
        space = str(params.get("space", "latent"))
        cond = str(params.get("cond", "none"))
        if space == "latent" or cond == "text":
            enc_cfg = GenEncodeConfig(
                split_version_id=version.version_id,
                image_size=int(params.get("image", 256)),
                space="latent" if space == "latent" else "pixel",
                cond=cond if cond in ("none", "class", "text") else "none",  # type: ignore[arg-type]
                xdim=int(params.get("xdim", 512)),
            ).model_dump(mode="json")
            stages_map = {"gen_encode": enc_cfg, "train": config}
            plan = [("gen_encode", enc_cfg), ("train", config)]

    full: dict[str, Any] = {
        **spec,
        "dataset": dataset.slug if dataset is not None else None,
        "dataset_version": version.version_id,
        "stages": stages_map,
    }
    return create_job_from_plan(
        session,
        kind=kind,
        spec=full,
        plan=plan,
        dataset_id=version.dataset_id,
        input_version_id=version.version_id,
        queues={"train": "cpu" if resolved.device == "cpu" else "gpu"},
    )


def create_trial_job(
    session: Session,
    *,
    study_job_id: str,
    study_id: str,
    number: int,
    version: DatasetVersion,
    config: TrainConfig,
) -> tuple[Job, Enqueue]:
    """A deep-learning study's trial: a ``train`` run of kind ``hpo_trial`` that knows its
    study and number (ADR-0018 rule 5). ``config`` was checked by :func:`check_network`."""
    return _create_network_job(
        session,
        version,
        config,
        kind="hpo_trial",
        spec={
            "kind": "hpo_trial",
            "study_id": study_id,
            "study_job": study_job_id,
            "trial": number,
        },
    )


def network_task(session: Session, version: DatasetVersion) -> str:
    """What a network on this version learns: a table's target decides; images and texts
    are classified (ADR-0019 rule 12)."""
    if version.dtype == stage_registry.TABULAR:
        return str(_tabular_data(session, version).task)
    return "classification"


def _tabular_data(session: Session, version: DatasetVersion) -> Any:
    """A tabular split's summary (its task and :class:`DataFacts`, never its rows: NFR-2,
    E-026), or ``validation_error`` at ``dataset_version``."""
    from stratal.core.settings import get_settings
    from stratal.ml.data import summarise_tabular

    version_id = version.version_id
    if version.dtype != stage_registry.TABULAR or version.stage != "split":
        made = f"a {version.stage} version of type {version.dtype or 'none'}"
        raise ValidationFailed(
            f"Version {version_id} is {made}; a classical model needs a split of a tabular "
            "dataset.",
            suggested_action="Run a tabular pipeline through the split stage and train on it.",
            errors=[
                FieldProblem(loc=["dataset_version"], msg="not a tabular split", code="invalid")
            ],
        )
    _, manifest = registry.manifest_for(session, get_settings().data_dir, version_id)
    return summarise_tabular(manifest)


def _classical_problems(config: ClassicalConfig, data: Any) -> list[FieldProblem]:
    """What makes a classical model unfit for a table (ML-1.4), each at its field."""
    from stratal.ml.params import check_data, check_task

    spec = config.model.resolved()
    problems: list[FieldProblem] = []
    wrong_task = check_task(spec.estimator, data.task)
    if wrong_task is not None:
        problems.append(
            FieldProblem(loc=["classical", "model", "estimator"], msg=wrong_task, code="invalid")
        )
    for field_name, reason in check_data(spec, data.facts()):
        problems.append(
            FieldProblem(
                loc=["classical", "model", "params", field_name], msg=reason, code="invalid"
            )
        )
    return problems


def check_classical_continuation(
    session: Session, config: ClassicalConfig, version: DatasetVersion, data: Any
) -> tuple[str, str, dict[str, Any]]:
    """Validate ``classical.init_from`` (ML-1.6): parent exists, trained, sklearn, weights
    present, same estimator and task. Returns ``(mode, reason, parent_params)``."""
    from stratal.core.errors import WeightsDeleted
    from stratal.db.models import ModelLineage
    from stratal.ml.params import SklearnSpec, continuation_capability, task_for

    assert config.init_from is not None
    parent = session.get(ModelVersion, config.init_from)
    if parent is None:
        raise ValidationFailed(
            f"init_from {config.init_from!r} is not a registered model version.",
            suggested_action="Choose a trained classical version from SCR-11.",
            errors=[
                FieldProblem(
                    loc=["classical", "init_from"], msg="unknown version", code="not_found"
                )
            ],
        )
    if parent.state != "trained":
        raise ValidationFailed(
            f"{config.init_from} is {parent.state}, not trained.",
            suggested_action="Choose a trained classical version to continue.",
            errors=[
                FieldProblem(loc=["classical", "init_from"], msg="not trained", code="invalid")
            ],
        )
    if parent.weights_status != "present" or parent.weights_path is None:
        raise WeightsDeleted(
            f"Weights of {config.init_from} were deleted by retention.",
            suggested_action="Re-train the parent version before continuing from it.",
        )
    lineage = session.get(ModelLineage, parent.lineage_id)
    if lineage is None or lineage.model_spec.get("kind") != "sklearn":
        raise ValidationFailed(
            f"{config.init_from} is not a classical (sklearn) model version.",
            suggested_action="Pick a classical model version with the same estimator.",
            errors=[
                FieldProblem(loc=["classical", "init_from"], msg="not classical", code="invalid")
            ],
        )
    parent_est = str(lineage.model_spec.get("estimator") or "")
    spec = config.model.resolved()
    if parent_est != spec.estimator:
        raise ValidationFailed(
            f"{config.init_from} is a {parent_est} model, not {spec.estimator}.",
            suggested_action=f"Select {parent_est} or clear init_from.",
            errors=[
                FieldProblem(
                    loc=["classical", "init_from"],
                    msg=f"estimator mismatch ({parent_est} != {spec.estimator})",
                    code="invalid",
                )
            ],
        )
    here_task = task_for(spec.estimator, data.task)
    if lineage.task != here_task:
        raise ValidationFailed(
            f"{config.init_from} was trained for {lineage.task}, not {here_task}.",
            suggested_action="Continue on a split with the same task.",
            errors=[
                FieldProblem(loc=["classical", "init_from"], msg="task mismatch", code="invalid")
            ],
        )
    parent_cfg: dict[str, Any] = dict(parent.config or {})
    parent_spec = SklearnSpec.model_validate(parent_cfg.get("model") or {"estimator": parent_est})
    mode, reason = continuation_capability(spec, parent_spec)
    return mode, reason, dict(parent_spec.resolved().params)


def _create_classical_job(
    session: Session, config: ClassicalConfig, version: DatasetVersion
) -> tuple[Job, Enqueue]:
    """A classical model's run on a tabular split, on the CPU queue (ML-1.1, ML-1.4, ML-1.6)."""
    version_id = version.version_id
    data = _tabular_data(session, version)
    problems = _classical_problems(config, data)
    if problems:
        raise ValidationFailed(
            "The classical model does not fit this dataset (ML-1.4).",
            suggested_action="Fix the fields listed in 'errors'.",
            errors=problems,
        )
    if config.init_from is not None:
        check_classical_continuation(session, config, version, data)
    spec = config.model.resolved()
    resolved = config.model_copy(update={"model": spec}).model_dump(mode="json")
    dataset = session.get(Dataset, version.dataset_id)
    spec_json: dict[str, Any] = {
        "kind": "train",
        "dataset": dataset.slug if dataset is not None else None,
        "dataset_version": version_id,
        "stages": {"train_classical": resolved},
    }
    return create_job_from_plan(
        session,
        kind="train",
        spec=spec_json,
        plan=[("train_classical", resolved)],
        dataset_id=version.dataset_id,
        input_version_id=version_id,
        queues={"train_classical": "cpu"},
    )


def check_qlora(config: QloraConfig, version: DatasetVersion) -> None:
    """Refuse QLoRA on anything but a split of instruction pairs, on a base that is not
    an allow-listed/external ``llm_base``, or on a base that is not pulled (NFR-7). Also
    checks pre-run NFR-1 VRAM cap for external bases (RUN-1.12.AC2)."""
    from stratal.core.errors import ModelNotAllowed, ModelNotPulled
    from stratal.core.settings import get_settings
    from stratal.pretrained.catalog import get_model, local_path
    from stratal.pretrained.status import models_dir

    version_id = version.version_id
    if version.dtype != stage_registry.INSTRUCTION_PAIRS or version.stage != "split":
        made = f"a {version.stage} version of type {version.dtype or 'none'}"
        raise ValidationFailed(
            f"Version {version_id} is {made}; QLoRA needs a split of instruction pairs.",
            suggested_action="Run an instruction-pairs pipeline through the split stage and "
            "train on it.",
            errors=[
                FieldProblem(
                    loc=["dataset_version"], msg="not an instruction-pairs split", code="invalid"
                )
            ],
        )
    mdir = models_dir(get_settings().data_dir)
    try:
        model = get_model(config.base, models_dir=mdir)
    except ModelNotAllowed as exc:
        raise ValidationFailed(
            exc.detail,
            suggested_action=exc.suggested_action,
            errors=[FieldProblem(loc=["qlora", "base"], msg="not allowed", code="not_allowed")],
        ) from exc
    if model.role != "llm_base":
        raise ValidationFailed(
            f"{config.base!r} has role {model.role!r}; QLoRA requires an llm_base model.",
            suggested_action="Choose an llm_base model or use the 'adapter' train config.",
            errors=[FieldProblem(loc=["qlora", "base"], msg="wrong role", code="invalid")],
        )
    try:
        local_path(mdir, config.base)
    except ModelNotPulled as exc:
        raise ValidationFailed(
            exc.detail,
            suggested_action=exc.suggested_action,
            errors=[FieldProblem(loc=["qlora", "base"], msg="not pulled", code="not_pulled")],
        ) from exc
    if config.base != "qwen3-1.7b":
        est = qlora_estimate_for_model(config, mdir)
        if not est.fits_nfr1:
            raise VramExceedsNfr1(
                f"Estimated peak VRAM {est.vram_mb:.0f} MiB exceeds the {est.cap_mb:.0f} MiB "
                f"NFR-1 cap for {config.base}.",
                suggested_action="; ".join(est.suggestions)
                or "Lower token_budget or rank, or choose a smaller base.",
                extensions={
                    "vram_mb": est.vram_mb,
                    "cap_mb": est.cap_mb,
                    "suggestions": list(est.suggestions),
                },
            )


def _create_qlora_job(
    session: Session, config: QloraConfig, version: DatasetVersion
) -> tuple[Job, Enqueue]:
    """QLoRA of an allow-listed LLM on a split of instruction pairs, on the GPU queue (LLM-5.1,
    RUN-1.12). The base must be pulled: a run never downloads (NFR-7)."""
    check_qlora(config, version)
    version_id = version.version_id
    resolved = config.model_dump(mode="json")
    if config.init_from is not None:  # Addendum C3, ADR-0014 Q4, RUN-1.10.AC4
        from stratal.core.settings import get_settings
        from stratal.pretrained.catalog import get_model
        from stratal.pretrained.status import models_dir

        base = get_model(config.base, models_dir=models_dir(get_settings().data_dir))
        resolved = QloraConfig.model_validate(
            continue_adapter(session, "qlora", config, base_model=f"{base.name}@{base.revision}")
        ).model_dump(mode="json")
    dataset = session.get(Dataset, version.dataset_id)
    spec_json: dict[str, Any] = {
        "kind": "train",
        "dataset": dataset.slug if dataset is not None else None,
        "dataset_version": version_id,
        "stages": {"qlora": resolved},
    }
    return create_job_from_plan(
        session,
        kind="train",
        spec=spec_json,
        plan=[("qlora", resolved)],
        dataset_id=version.dataset_id,
        input_version_id=version_id,
        queues={"qlora": "gpu"},
    )


def check_adapter(
    session: Session, config: AdapterConfig, version: DatasetVersion, *, check_vram: bool = True
) -> tuple[Any, Any, int]:
    """Validate an ``adapter`` request (RUN-1.12): base pulled & right role, dataset version
    compatible (including tabular ``text_column``), and pre-run NFR-1 VRAM cap (AC2).

    Returns ``(PretrainedModel, MemoryEstimate, num_labels)``.
    """
    from stratal.core.errors import ModelNotAllowed, ModelNotPulled
    from stratal.core.settings import get_settings
    from stratal.data.records import table_schema_of, table_task
    from stratal.pretrained.catalog import get_model, local_path
    from stratal.pretrained.status import models_dir

    data_dir = get_settings().data_dir
    mdir = models_dir(data_dir)
    try:
        model = get_model(config.base, models_dir=mdir)
    except ModelNotAllowed as exc:
        raise ValidationFailed(
            exc.detail,
            suggested_action=exc.suggested_action,
            errors=[FieldProblem(loc=["adapter", "base"], msg="not allowed", code="not_allowed")],
        ) from exc
    if model.role not in ("encoder_base", "vision_base", "seq2seq_base"):
        raise ValidationFailed(
            f"{config.base!r} has role {model.role!r}; the adapter stage supports encoder_base, "
            "vision_base, and seq2seq_base models.",
            suggested_action="Use qlora for llm_base, lora for image_gen, or seq2seq for "
            "translator models.",
            errors=[FieldProblem(loc=["adapter", "base"], msg="unsupported role", code="invalid")],
        )
    try:
        local_path(mdir, config.base)
    except ModelNotPulled as exc:
        raise ValidationFailed(
            exc.detail,
            suggested_action=exc.suggested_action,
            errors=[FieldProblem(loc=["adapter", "base"], msg="not pulled", code="not_pulled")],
        ) from exc

    version_id = version.version_id
    num_labels = 2
    if model.role == "encoder_base":
        if version.dtype == stage_registry.LABELLED_TEXT and version.stage in ("split", "tokenize"):
            counts: dict[str, Any] = dict(version.counts or {})
            classes: Any = counts.get("classes") or counts.get("labels")
            if isinstance(classes, list | dict):
                num_labels = max(2, len(classes))  # pyright: ignore[reportUnknownArgumentType]
        elif version.dtype == stage_registry.TABULAR and version.stage == "split":
            _, manifest = registry.manifest_for(session, data_dir, version_id)
            schema = table_schema_of(manifest)
            if schema is None:
                raise ValidationFailed(
                    f"Tabular split {version_id} is missing schema metadata.",
                    suggested_action="Re-run the tabular pipeline from ingest.",
                    errors=[
                        FieldProblem(loc=["dataset_version"], msg="missing schema", code="invalid")
                    ],
                )
            feature_cols = [c for c in schema.columns if c.role == "feature"]
            str_cols = [c.name for c in feature_cols if c.kind in ("text", "string", "categorical")]
            if not config.text_column:
                cols_hint = ", ".join(str_cols) or "(none)"
                raise ValidationFailed(
                    f"Tabular split {version_id} requires adapter.text_column to pick which "
                    "text column the encoder reads.",
                    suggested_action=f"Set text_column to one of: {cols_hint}.",
                    errors=[
                        FieldProblem(
                            loc=["adapter", "text_column"],
                            msg="required for tabular split",
                            code="required",
                        )
                    ],
                )
            all_feature_names = {c.name for c in feature_cols}
            if config.text_column not in all_feature_names:
                raise ValidationFailed(
                    f"Column {config.text_column!r} is not a feature column of {version_id}.",
                    suggested_action=f"Choose one of: {', '.join(sorted(all_feature_names))}.",
                    errors=[
                        FieldProblem(
                            loc=["adapter", "text_column"],
                            msg="unknown column",
                            code="invalid",
                        )
                    ],
                )
            num_labels = 1 if table_task(schema) == "regression" else 2
        else:
            raise ValidationFailed(
                f"Version {version_id} is {version.stage} ({version.dtype or 'none'}); "
                "encoder_base requires a labelled_text split/tokenize version or a tabular split.",
                suggested_action="Choose a labelled_text or tabular split version.",
                errors=[
                    FieldProblem(
                        loc=["dataset_version"],
                        msg="not compatible with encoder_base",
                        code="invalid",
                    )
                ],
            )
    elif model.role == "vision_base":
        if version.dtype != stage_registry.LABELLED_IMAGES or version.stage != "split":
            raise ValidationFailed(
                f"Version {version_id} is {version.stage} ({version.dtype or 'none'}); "
                "vision_base requires a split of labelled_images.",
                suggested_action="Run a labelled_images pipeline through split and train on it.",
                errors=[
                    FieldProblem(
                        loc=["dataset_version"],
                        msg="not a labelled_images split",
                        code="invalid",
                    )
                ],
            )
        counts2: dict[str, Any] = dict(version.counts or {})
        classes2: Any = counts2.get("classes") or counts2.get("labels")
        if isinstance(classes2, list | dict):
            num_labels = max(2, len(classes2))  # pyright: ignore[reportUnknownArgumentType]
    else:  # seq2seq_base
        if (
            version.dtype
            not in (
                stage_registry.PARALLEL_TEXT,
                stage_registry.INSTRUCTION_PAIRS,
            )
            or version.stage != "split"
        ):
            raise ValidationFailed(
                f"Version {version_id} is {version.stage} ({version.dtype or 'none'}); "
                "seq2seq_base requires a parallel_text or instruction_pairs split.",
                suggested_action="Train on a split of parallel_text or instruction_pairs.",
                errors=[
                    FieldProblem(
                        loc=["dataset_version"],
                        msg="not compatible with seq2seq_base",
                        code="invalid",
                    )
                ],
            )

    est = adapter_estimate_for_model(config, mdir, num_labels=num_labels)
    if check_vram and not est.fits_nfr1:
        raise VramExceedsNfr1(
            f"Estimated peak VRAM {est.vram_mb:.0f} MiB exceeds the {est.cap_mb:.0f} MiB "
            f"NFR-1 cap for {config.base}.",
            suggested_action="; ".join(est.suggestions)
            or "Lower batch_size, enable grad_checkpointing, or lower rank.",
            extensions={
                "vram_mb": est.vram_mb,
                "cap_mb": est.cap_mb,
                "suggestions": list(est.suggestions),
            },
        )
    return model, est, num_labels


def _create_adapter_job(
    session: Session, config: AdapterConfig, version: DatasetVersion
) -> tuple[Job, Enqueue]:
    """Queue a unified pretrained ``adapter`` stage on the GPU queue (RUN-1.12)."""
    from stratal.core.settings import get_settings
    from stratal.pretrained.catalog import local_path
    from stratal.pretrained.families import family_for_model_type
    from stratal.pretrained.status import models_dir

    model, _, _ = check_adapter(session, config, version, check_vram=True)
    mdir = models_dir(get_settings().data_dir)
    resolved_cfg = config
    if resolved_cfg.target_modules is None:
        cfg_path = local_path(mdir, model.name) / "config.json"
        raw: dict[str, Any] = (
            json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        )
        fam = family_for_model_type(str(raw.get("model_type") or model.family))
        if fam is not None and fam.default_targets:
            resolved_cfg = resolved_cfg.model_copy(
                update={"target_modules": list(fam.default_targets)}
            )
    resolved = resolved_cfg.model_dump(mode="json")
    if resolved_cfg.init_from is not None:
        resolved = AdapterConfig.model_validate(
            continue_adapter(
                session,
                "adapter",
                resolved_cfg,
                base_model=f"{model.name}@{model.revision}",
            )
        ).model_dump(mode="json")
    dataset = session.get(Dataset, version.dataset_id)
    spec_json: dict[str, Any] = {
        "kind": "train",
        "dataset": dataset.slug if dataset is not None else None,
        "dataset_version": version.version_id,
        "stages": {"adapter": resolved},
    }
    return create_job_from_plan(
        session,
        kind="train",
        spec=spec_json,
        plan=[("adapter", resolved)],
        dataset_id=version.dataset_id,
        input_version_id=version.version_id,
        queues={"adapter": "gpu"},
    )


def lora_request(session: Session, config: LoraConfig) -> dict[str, Any]:
    """An image LoRA's request, a continued adapter's locked settings filled in (A4)."""
    if config.init_from is None:
        return config.model_dump(mode="json")
    from stratal.pretrained.catalog import get_model

    base = get_model(config.base)
    return continue_adapter(session, "lora", config, base_model=f"{base.name}@{base.revision}")


def check_lora(config: LoraConfig, version: DatasetVersion) -> None:
    """Refuse an image LoRA on anything but a split of image-caption pairs, or on a base
    that is not pulled: a run never downloads (NFR-7). Shared by ``POST /jobs`` and
    ``POST /jobs/validate``."""
    from stratal.core.errors import ModelNotPulled
    from stratal.core.settings import get_settings
    from stratal.pretrained.catalog import local_path
    from stratal.pretrained.status import models_dir

    version_id = version.version_id
    if version.dtype != stage_registry.IMAGE_CAPTION or version.stage != "split":
        made = f"a {version.stage} version of type {version.dtype or 'none'}"
        raise ValidationFailed(
            f"Version {version_id} is {made}; an image LoRA needs a split of image-caption "
            "pairs (the label stage gives the captions).",
            suggested_action="Run an image-caption pipeline through label and split, and train "
            "on its split version.",
            errors=[
                FieldProblem(
                    loc=["lora", "dataset_version"],
                    msg="not an image-caption split",
                    code="invalid",
                )
            ],
        )
    try:
        local_path(models_dir(get_settings().data_dir), config.base)
    except ModelNotPulled as exc:
        raise ValidationFailed(
            exc.detail,
            suggested_action=exc.suggested_action,
            errors=[FieldProblem(loc=["lora", "base"], msg="not pulled", code="not_pulled")],
        ) from exc


@dataclass(frozen=True)
class Seq2SeqPlan:
    """What a seq2seq request resolves to on its split version (rules 16 and 17)."""

    base: str
    source_lang: str
    target_lang: str
    prefix: str
    family: str
    train_rows: int
    validation_rows: int
    test_rows: int


def check_seq2seq(session: Session, version: DatasetVersion, family: str = "marian") -> Seq2SeqPlan:
    """Rule 16: a split of parallel text whose language pair has a MarianMT base that is
    pulled, or, for ``family`` ``nllb`` (Addendum D2), whose two languages NLLB knows.
    Shared by ``POST /jobs`` and ``POST /jobs/validate``; raises
    :class:`ValidationFailed` at ``["seq2seq", "dataset_version"]`` naming the reason."""
    from stratal.core.errors import ModelNotPulled
    from stratal.core.settings import get_settings
    from stratal.data import parallel_view
    from stratal.pretrained.catalog import get_model, local_path
    from stratal.pretrained.status import models_dir
    from stratal.translate.languages import name as language_name
    from stratal.translate.pairs import DIRECTIONS, NLLB_CODES
    from stratal.translate.seq2seq_config import FAMILIES, family_of

    def refuse(detail: str, msg: str, action: str, code: str = "invalid") -> ValidationFailed:
        return ValidationFailed(
            detail,
            suggested_action=action,
            errors=[FieldProblem(loc=["seq2seq", "dataset_version"], msg=msg, code=code)],
        )

    version_id = version.version_id
    if version.dtype != stage_registry.PARALLEL_TEXT or version.stage != "split":
        made = f"a {version.stage} version of type {version.dtype or 'none'}"
        raise refuse(
            f"Version {version_id} is {made}; a translation fine-tune needs a split of "
            "parallel text (DATA-5.4).",
            "not a parallel-text split",
            "Run a parallel-text pipeline through split, and train on its split version.",
        )
    data_dir = get_settings().data_dir
    _, manifest = registry.manifest_for(session, data_dir, version_id)
    languages = parallel_view.languages(manifest)
    if languages is None:
        raise refuse(
            f"Version {version_id} has no language pair in its manifest.",
            "no language pair",
            "Ingest the source again as parallel text, naming its languages.",
        )
    source, target = languages["source"], languages["target"]
    way = DIRECTIONS.get((source, target)) if family == "marian" else None
    if family == "nllb":
        unknown = [c for c in (source, target) if c not in NLLB_CODES]
        if unknown:
            raise refuse(
                f"NLLB-200 does not know {', '.join(language_name(c) for c in unknown)}.",
                "a language NLLB does not know",
                "Fine-tune NLLB on a pair of its 202 languages.",
            )
    elif way is None:
        raise refuse(
            f"There is no MarianMT base for {language_name(source)} → "
            f"{language_name(target)}: Fast translates to and from English only (ADR-0028 "
            "Addendum A7).",
            "no MarianMT base for this direction",
            "Fine-tune on a dataset with English on one side.",
        )
    row = FAMILIES[family] if family == "nllb" else None
    base = get_model(row.base if row is not None else way.model if way is not None else "")
    found = row if row is not None else family_of(base.role)
    if found is None:
        raise refuse(
            f"{base.name} is not in a family the seq2seq stage adapts.",
            "no family",
            "Choose a dataset whose base is MarianMT.",
        )
    try:
        local_path(models_dir(data_dir), base.name)
    except ModelNotPulled as exc:
        raise refuse(
            f"Download {base.name} first: {exc.detail}",
            "base not pulled",
            exc.suggested_action or "Pull the allow-list's models.",
            code="not_pulled",
        ) from exc
    facts = parallel_view.pair_facts(manifest, version_id)
    by_split: dict[str, int] = dict(facts["by_split"] or {})
    train_rows = int(by_split.get("train", 0))
    if train_rows < 16:
        raise refuse(
            f"Version {version_id} has {train_rows} training pairs; a run needs at least 16.",
            "too few training pairs",
            "Train on a larger split.",
        )
    return Seq2SeqPlan(
        base=base.name,
        source_lang=source,
        target_lang=target,
        prefix=way.prefix if way is not None else "",
        family=found.name,
        train_rows=train_rows,
        validation_rows=int(by_split.get("val", 0)),
        test_rows=int(by_split.get("test", 0)),
    )


def _create_seq2seq_job(
    session: Session, config: Any, version: DatasetVersion
) -> tuple[Job, Enqueue]:
    """A translation fine-tune: one ``seq2seq`` stage on the GPU queue (TRANS-1.2, rule 15).
    The seed is drawn here when left out, and stored with the base and direction."""
    import secrets

    from stratal.pretrained.catalog import get_model
    from stratal.translate.seq2seq_config import Seq2SeqStageConfig

    plan = check_seq2seq(session, version, config.family)
    if config.batch_size > plan.train_rows:
        raise ValidationFailed(
            f"Batches of {config.batch_size} need at least as many training pairs; there are "
            f"{plan.train_rows}.",
            errors=[FieldProblem(loc=["seq2seq", "batch_size"], msg="too large", code="invalid")],
        )
    request = config.model_dump(mode="json")
    if config.init_from is not None:  # Addendum C3 and D7, RUN-1.10.AC4
        request = continue_adapter(
            session,
            "scratch" if config.method == "scratch" else "seq2seq",
            config,
            base_model=f"{plan.base}@{get_model(plan.base).revision}",
            direction=(plan.source_lang, plan.target_lang),
        )
    seed = config.seed if config.seed is not None else secrets.randbelow(2**31)
    resolved = Seq2SeqStageConfig.model_validate(
        {
            **request,
            "seed": seed,
            "split_version_id": version.version_id,
            "family": plan.family,
            "base": plan.base,
            "source_lang": plan.source_lang,
            "target_lang": plan.target_lang,
            "prefix": plan.prefix,
        }
    ).model_dump(mode="json")
    dataset = session.get(Dataset, version.dataset_id)
    spec_json: dict[str, Any] = {
        "kind": "train",
        "dataset": dataset.slug if dataset is not None else None,
        "dataset_version": version.version_id,
        "stages": {"seq2seq": resolved},
    }
    return create_job_from_plan(
        session,
        kind="train",
        spec=spec_json,
        plan=[("seq2seq", resolved)],
        dataset_id=version.dataset_id,
        input_version_id=version.version_id,
        queues={"seq2seq": "gpu"},
    )


def continue_adapter(
    session: Session,
    shape: str,
    config: Any,
    *,
    base_model: str,
    direction: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """A request continuing an adapter (Addendum C3): the adapter checked, and the settings
    locked to it filled in. ``422`` at ``[shape, field]`` naming why it cannot continue."""
    from stratal.train import adapter_parent

    try:
        defaults = type(config)().model_dump(mode="json")
    except ValidationError:
        defaults = type(config)(base=config.base).model_dump(mode="json")
    try:
        parent = adapter_parent.find_parent(
            session, config.init_from, shape=shape, base_model=base_model, direction=direction
        )
        return adapter_parent.lock(
            shape, config.model_dump(mode="json"), config.model_fields_set, parent, defaults
        )
    except adapter_parent.ParentRefused as exc:
        problem = exc.problem
        raise ValidationFailed(
            problem.message,
            suggested_action="Start from the base, or choose an adapter of this model."
            if problem.field == "init_from"
            else f"Leave {problem.field} as the adapter has it.",
            errors=[
                FieldProblem(
                    loc=["seq2seq" if shape == "scratch" else shape, problem.field],
                    msg=problem.message,
                    code=problem.code,
                )
            ],
        ) from exc


def _remote_model_meta_for_estimate(
    session: Session,
    *,
    family: str,
    base_name: str | None,
    model_version_id: str | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Gather lightweight model metadata for ``estimate_remote_vram`` (no PyTorch import)."""
    from stratal.db.models import ExternalModel, ModelLineage
    from stratal.pretrained.catalog import CATALOG

    meta: dict[str, Any] = {}
    if model_version_id:
        mv = session.get(ModelVersion, model_version_id)
        if mv is not None:
            lin = session.get(ModelLineage, mv.lineage_id)
            if lin is not None:
                meta["parameters"] = int(lin.parameters or 0)
                meta["input_shape"] = list(lin.input_shape or [])
                meta["task"] = lin.task
                meta["classes"] = list(lin.classes or [])
            if not base_name and mv.base_model and not mv.base_model.startswith("version:"):
                base_name = mv.base_model.split("@", 1)[0]
    if base_name:
        ext = session.get(ExternalModel, base_name)
        if ext is not None and ext.config_summary:
            meta.update(ext.config_summary)
        elif base_name in CATALOG:
            entry = CATALOG[base_name]
            # Rough parameter count from safetensors weights_bytes (fp16/bf16 ~2 B/param)
            if "params" not in meta and "parameters" not in meta and entry.weights_bytes:
                meta["params"] = int(entry.weights_bytes // 2)
    if (
        family == "builder"
        and "parameters" not in meta
        and isinstance(config.get("parameters"), int)
    ):
        meta["parameters"] = int(config["parameters"])
    return meta


def create_export_job(session: Session, request: Any) -> tuple[Job, Enqueue, str]:
    """An ``export`` job: format-1 ``bundle`` (M14 image_lora) or format-2 ``bundle_v2``
    (ADR-0035: multi-family ``train``/``eval``/``infer`` with pre-export remote GPU VRAM cap
    check ``RUN-1.14.AC2``)."""
    import secrets

    from stratal.bundles.config import BundleRequest, BundleStageConfig, BundleV2StageConfig
    from stratal.bundles.profiles import estimate_remote_vram_from_config, get_remote_profile
    from stratal.core.errors import VramExceedsRemoteBudget
    from stratal.db.models import DataPack, ModelLineage

    assert isinstance(request, BundleRequest)
    try:
        version = registry.get_version(session, request.dataset_version)
    except NotFound as exc:
        raise ValidationFailed(
            f"dataset_version {request.dataset_version!r} is not a known dataset version.",
            errors=[FieldProblem(loc=["dataset_version"], msg="unknown version", code="not_found")],
        ) from exc

    try:
        profile = get_remote_profile(request.target_profile)
    except ValueError as exc:
        raise ValidationFailed(
            f"Unknown remote GPU target profile {request.target_profile!r}.",
            suggested_action="Choose one of t4_16gb, p100_16gb, l4_24gb, a100_40gb.",
            errors=[FieldProblem(loc=["target_profile"], msg="unknown profile", code="invalid")],
        ) from exc

    is_legacy_v1 = (
        request.kind == "train"
        and (request.family is None or request.family == "image_lora")
        and not request.config
        and request.model_version_id is None
        and request.data_pack_id is None
        and request.weights_pack_id is None
        and request.base is None
    )

    if is_legacy_v1:
        if version.dtype != stage_registry.IMAGE_CAPTION or version.stage != "split":
            raise ValidationFailed(
                f"Version {version.version_id} is a {version.stage} version of type "
                f"{version.dtype or 'none'}; a bundle needs a split of image-caption pairs.",
                suggested_action="Export from the split version of an image-caption pipeline.",
                errors=[
                    FieldProblem(
                        loc=["dataset_version"], msg="not an image-caption split", code="invalid"
                    )
                ],
            )
        config = request.lora
        est = estimate_remote_vram_from_config(
            family="image_lora",
            kind="train",
            config=config.model_dump(mode="json"),
            profile_id=request.target_profile,
        )
        if not est.fits_remote:
            detail_msg = (
                est.incompatibility_reason
                if not est.compatible and est.incompatibility_reason
                else (
                    f"Estimated remote VRAM ({est.vram_mb:,.0f} MiB) exceeds "
                    f"{profile.display}'s safe cap ({est.safe_cap_mb:,.0f} MiB)."
                )
            )
            raise VramExceedsRemoteBudget(
                detail_msg,
                suggested_action=(
                    "; ".join(est.suggestions)
                    if est.suggestions
                    else "Lower batch_size or rank, or choose a larger remote GPU profile."
                ),
                extensions={"estimate": est.to_dict()},
            )
        seed = config.seed if config.seed is not None else secrets.randbelow(2**31)
        remote_run_id = f"rr_{secrets.token_hex(6)}"
        lora = lora_request(session, config)
        stage = BundleStageConfig(
            remote_run_id=remote_run_id,
            split_version_id=version.version_id,
            lora={**lora, "seed": seed},
        ).model_dump(mode="json")
        dataset = session.get(Dataset, version.dataset_id)
        job, enqueue = create_job_from_plan(
            session,
            kind="export",
            spec={
                "kind": "export",
                "dataset": dataset.slug if dataset is not None else None,
                "dataset_version": version.version_id,
                "remote_run_id": remote_run_id,
            },
            plan=[("bundle", stage)],
            dataset_id=version.dataset_id,
            input_version_id=version.version_id,
            queues={"bundle": "cpu"},
        )
        return job, enqueue, remote_run_id

    # ---- Format-2 multi-family bundle (ADR-0035) ----
    family = request.family or "builder"
    if request.kind in ("eval", "infer") and not request.model_version_id:
        raise ValidationFailed(
            f"Remote {request.kind} requires model_version_id.",
            suggested_action="Select a trained model version to evaluate or run inference with.",
            errors=[FieldProblem(loc=["model_version_id"], msg="required", code="missing")],
        )
    if request.model_version_id:
        mv = session.get(ModelVersion, request.model_version_id)
        if mv is None:
            raise ValidationFailed(
                f"Unknown model_version_id {request.model_version_id!r}.",
                errors=[
                    FieldProblem(loc=["model_version_id"], msg="unknown version", code="not_found")
                ],
            )
        lin = session.get(ModelLineage, mv.lineage_id)
        if lin is not None and (lin.model_spec or {}).get("kind") == "sklearn":
            raise ValidationFailed(
                f"{mv.id} is a classical scikit-learn model; classical ML runs locally on CPU.",
                suggested_action="Run classical models locally rather than exporting a GPU bundle.",
                errors=[
                    FieldProblem(loc=["model_version_id"], msg="classical model", code="invalid")
                ],
            )
    if request.data_pack_id:
        dp = session.get(DataPack, request.data_pack_id)
        if dp is None or dp.kind != "data":
            raise ValidationFailed(
                f"Unknown Data Pack {request.data_pack_id!r}.",
                errors=[FieldProblem(loc=["data_pack_id"], msg="unknown pack", code="not_found")],
            )
    if request.weights_pack_id:
        wp = session.get(DataPack, request.weights_pack_id)
        if wp is None or wp.kind != "weights":
            raise ValidationFailed(
                f"Unknown Weights Pack {request.weights_pack_id!r}.",
                errors=[
                    FieldProblem(loc=["weights_pack_id"], msg="unknown pack", code="not_found")
                ],
            )

    base_name = request.base or (
        str(request.config["base"]) if request.config.get("base") else None
    )
    meta = _remote_model_meta_for_estimate(
        session,
        family=family,
        base_name=base_name,
        model_version_id=request.model_version_id,
        config=request.config,
    )
    est = estimate_remote_vram_from_config(
        family=family,
        kind=request.kind,
        config=request.config,
        model_meta=meta,
        profile_id=request.target_profile,
    )
    if not est.fits_remote:
        detail_msg = (
            est.incompatibility_reason
            if not est.compatible and est.incompatibility_reason
            else (
                f"Estimated remote VRAM ({est.vram_mb:,.0f} MiB) exceeds "
                f"{profile.display}'s safe cap ({est.safe_cap_mb:,.0f} MiB)."
            )
        )
        raise VramExceedsRemoteBudget(
            detail_msg,
            suggested_action=(
                "; ".join(est.suggestions)
                if est.suggestions
                else "Lower batch_size, rank, or max_tokens, or choose a larger remote GPU profile."
            ),
            extensions={"estimate": est.to_dict()},
        )

    raw_seed = request.config.get("seed")
    seed = int(raw_seed) if raw_seed is not None else secrets.randbelow(2**31)
    remote_run_id = f"rr_{secrets.token_hex(6)}"
    stage_v2 = BundleV2StageConfig(
        remote_run_id=remote_run_id,
        kind=request.kind,
        family=family,
        target_profile=request.target_profile,
        split_version_id=version.version_id,
        config={**request.config, "seed": seed},
        seed=seed,
        model_version_id=request.model_version_id,
        data_pack_id=request.data_pack_id,
        weights_pack_id=request.weights_pack_id,
        base_name=base_name,
    ).model_dump(mode="json")
    dataset = session.get(Dataset, version.dataset_id)
    job, enqueue = create_job_from_plan(
        session,
        kind="export",
        spec={
            "kind": "export",
            "export_kind": "bundle_v2",
            "bundle_kind": request.kind,
            "family": family,
            "target_profile": request.target_profile,
            "dataset": dataset.slug if dataset is not None else None,
            "dataset_version": version.version_id,
            "remote_run_id": remote_run_id,
        },
        plan=[("bundle_v2", stage_v2)],
        dataset_id=version.dataset_id,
        input_version_id=version.version_id,
        queues={"bundle_v2": "cpu"},
    )
    return job, enqueue, remote_run_id


def create_import_job(
    session: Session,
    remote_run_id: str,
    upload: str,
    *,
    source: str = "upload",
    dropped: str | None = None,
) -> tuple[Job, Enqueue]:
    """An ``import`` job: ``lora_import`` (format 1) or ``remote_import`` (format 2) on GPU."""
    from stratal.bundles.import_config import ImportStageConfig
    from stratal.db.models import RemoteRun

    row = session.get(RemoteRun, remote_run_id)
    if row is None:
        raise NotFound(
            f"No remote run {remote_run_id!r}.", suggested_action="List them with GET /remote-runs."
        )
    stage_name = "remote_import" if row.format_version == 2 else "lora_import"
    stage = ImportStageConfig.model_validate(
        {"remote_run_id": remote_run_id, "upload": upload, "source": source, "dropped": dropped}
    ).model_dump(mode="json")
    version = session.get(DatasetVersion, row.dataset_version_id)
    dataset = session.get(Dataset, version.dataset_id) if version is not None else None
    job, enqueue = create_job_from_plan(
        session,
        kind="import",
        spec={
            "kind": "import",
            "bundle_kind": row.kind,
            "family": row.family,
            "dataset": dataset.slug if dataset is not None else None,
            "remote_run_id": remote_run_id,
            "dataset_version": row.dataset_version_id,
            "source": source,
            "dropped": dropped,
        },
        plan=[(stage_name, stage)],
        dataset_id=version.dataset_id if version is not None else None,
        input_version_id=row.dataset_version_id,
        queues={stage_name: "gpu"},
    )
    row.import_job_id = job.id
    return job, enqueue


def _create_lora_job(
    session: Session, config: LoraConfig, version: DatasetVersion
) -> tuple[Job, Enqueue]:
    """An image LoRA of SD 1.5 on a split of image-caption pairs: stages ``encode`` and
    ``lora`` on the GPU queue (IMG-1.2, ADR-0026 rules 9 and 10). The base must be pulled.
    The seed is drawn here when left out, and stored."""
    import secrets

    check_lora(config, version)
    lora = lora_request(session, config)
    version_id = version.version_id
    seed = config.seed if config.seed is not None else secrets.randbelow(2**31)
    resolved = LoraStageConfig.model_validate(
        {**lora, "seed": seed, "split_version_id": version_id}
    ).model_dump(mode="json")
    dataset = session.get(Dataset, version.dataset_id)
    spec_json: dict[str, Any] = {
        "kind": "train",
        "dataset": dataset.slug if dataset is not None else None,
        "dataset_version": version_id,
        "stages": {"encode": resolved, "lora": resolved},
    }
    return create_job_from_plan(
        session,
        kind="train",
        spec=spec_json,
        plan=[("encode", resolved), ("lora", resolved)],
        dataset_id=version.dataset_id,
        input_version_id=version_id,
        queues={"encode": "gpu", "lora": "gpu"},
    )


def create_study_job(session: Session, request: StudyRequest) -> tuple[Job, Enqueue]:
    """An HPO study: a one-stage ``hpo_study`` job and its ``studies`` row (HPO-1.1 to
    HPO-1.4, ADR-0018 rule 1). The base run is checked as a single run would be; the space
    against each field's own range and the fixed fields (ADR-0018 rule 2)."""
    from stratal.hpo import space as hpo_space
    from stratal.hpo.config import objectives
    from stratal.hpo.store import create_study

    version_id = request.dataset_version
    try:
        version = registry.get_version(session, version_id)
    except NotFound as exc:
        raise ValidationFailed(
            f"dataset_version {version_id!r} is not a known dataset version.",
            errors=[FieldProblem(loc=["dataset_version"], msg="unknown version", code="not_found")],
        ) from exc
    if request.config is not None:
        return _create_deep_study_job(session, request, version)
    assert request.classical is not None
    data = _tabular_data(session, version)
    problems = _classical_problems(request.classical, data)
    if problems:
        raise ValidationFailed(
            "The base run does not fit this dataset (ML-1.4).",
            suggested_action="Fix the fields listed in 'errors'.",
            errors=problems,
        )
    if data.task not in ("classification", "regression"):
        raise ValidationFailed("Studies tune supervised models.")
    from stratal.ml.params import check_task, task_for

    estimator = request.classical.model.estimator
    if task_for(estimator, data.task) not in ("classification", "regression"):
        raise ValidationFailed(
            f"{estimator} has no validation score to tune; studies tune classifiers and "
            "regressors (HPO-1.4).",
            errors=[
                FieldProblem(
                    loc=["classical", "model", "estimator"], msg="unsupervised", code="invalid"
                )
            ],
        )
    choices = objectives("classical", data.task)
    objective = request.objective or next(iter(choices))
    if objective not in choices:
        raise ValidationFailed(
            f"objective {objective!r} does not suit a classical {data.task}; choose one of "
            f"{', '.join(choices)}.",
            errors=[FieldProblem(loc=["objective"], msg="unknown objective", code="invalid")],
        )
    base = {
        "classical": request.classical.model_copy(
            update={"model": request.classical.model.resolved()}
        ).model_dump(mode="json")
    }

    def invalid(document: dict[str, Any]) -> str | None:
        try:
            config = ClassicalConfig.model_validate(document["classical"])
        except ValidationError as exc:
            return str(exc.errors()[0]["msg"])
        found = _classical_problems(config, data)
        wrong = check_task(config.model.estimator, data.task)
        return found[0]["msg"] if found else wrong

    space_problems = hpo_space.check_space(request.space, base, invalid)
    if space_problems:
        raise ValidationFailed(
            "The search space has problems (HPO-1.1).",
            suggested_action="Fix the markers listed in 'errors'.",
            errors=space_problems,
        )
    dataset = session.get(Dataset, version.dataset_id)
    spec: dict[str, Any] = {
        **request.model_dump(mode="json", exclude={"classical", "config"}),
        "base": base,
        "objective": objective,
        "direction": choices[objective],
        "study_kind": request.study_kind,
        "task": data.task,
        "dataset": dataset.slug if dataset is not None else None,
    }
    job, enqueue = create_job_from_plan(
        session,
        kind="hpo_study",
        spec=spec,
        plan=[("study", spec)],
        dataset_id=version.dataset_id,
        input_version_id=version_id,
        queues={"study": "cpu"},
    )
    study_id = create_study(session, job_id=job.id, spec=spec)
    job.spec = {**job.spec, "study_id": study_id}
    stage = session.get(JobStage, (job.id, 0))
    assert stage is not None
    stage.config = {**stage.config, "study_id": study_id}
    return job, enqueue


def _create_deep_study_job(
    session: Session, request: StudyRequest, version: DatasetVersion
) -> tuple[Job, Enqueue]:
    """A study of a network: a ``study`` stage advanced in short steps on the CPU queue,
    one ``hpo_trial`` job per trial, then ``test_eval`` (ADR-0018 rules 5 and 8)."""
    from stratal.hpo import space as hpo_space
    from stratal.hpo.config import objectives
    from stratal.hpo.store import create_study

    assert request.config is not None
    resolved = check_network(session, version, request.config)
    task = network_task(session, version)
    choices = objectives("deep", task)
    objective = request.objective or next(iter(choices))
    if objective not in choices:
        raise ValidationFailed(
            f"objective {objective!r} does not suit a network's {task}; choose one of "
            f"{', '.join(choices)}.",
            errors=[FieldProblem(loc=["objective"], msg="unknown objective", code="invalid")],
        )
    base = {"config": resolved.model_dump(mode="json")}

    def invalid(document: dict[str, Any]) -> str | None:
        try:
            check_network(session, version, TrainConfig.model_validate(document["config"]))
        except ValidationError as exc:
            return str(exc.errors()[0]["msg"])
        except ValidationFailed as exc:
            return str(exc.errors[0]["msg"]) if exc.errors else exc.detail
        return None

    space_problems = hpo_space.check_space(request.space, base, invalid)
    if space_problems:
        raise ValidationFailed(
            "The search space has problems (HPO-1.1).",
            suggested_action="Fix the markers listed in 'errors'.",
            errors=space_problems,
        )
    dataset = session.get(Dataset, version.dataset_id)
    spec: dict[str, Any] = {
        **request.model_dump(mode="json", exclude={"classical", "config"}),
        "base": base,
        "objective": objective,
        "direction": choices[objective],
        "study_kind": "deep",
        "task": task,
        "dataset": dataset.slug if dataset is not None else None,
    }
    job, enqueue = create_job_from_plan(
        session,
        kind="hpo_study",
        spec=spec,
        plan=[("study", spec), ("test_eval", {})],
        dataset_id=version.dataset_id,
        input_version_id=version.version_id,
        queues={"study": "cpu", "test_eval": "cpu" if resolved.device == "cpu" else "gpu"},
    )
    study_id = create_study(session, job_id=job.id, spec=spec)
    job.spec = {**job.spec, "study_id": study_id}
    for stage in stages_of(session, job.id):
        stage.config = {**stage.config, "study_id": study_id}
    return job, enqueue


def get_job(session: Session, job_id: str, *, lock: bool = False) -> Job:
    job = session.get(Job, job_id, with_for_update=lock)
    if job is None:
        raise NotFound(f"No job {job_id!r}.")
    return job


def stages_of(session: Session, job_id: str) -> list[JobStage]:
    query = select(JobStage).where(JobStage.job_id == job_id).order_by(JobStage.idx)
    return list(session.scalars(query))


def cancel_unfinished_stages(session: Session, job_id: str) -> None:
    for stage in stages_of(session, job_id):
        if stage.status in ("pending", "queued", "running", "paused", "waiting"):
            stage.status = "cancelled"
            stage.finished_at = stage.finished_at or utc_now()


def request_cancel(session: Session, job_id: str) -> tuple[Job, bool]:
    """Cancel a job. Returns the job and whether a running child must be told.

    A job that is not running is cancelled at once. A running one gets
    ``desired_state = cancelled`` and stops at its next safe point; the
    supervisor makes the transition (ARCHITECTURE.md §4.3).
    """
    job = get_job(session, job_id, lock=True)
    check_transition(job.id, job.state, "cancelled")
    waiting = any(s.status == "waiting" for s in stages_of(session, job_id))
    if job.state in ("running", "stalled") and not waiting:  # a child is at work: it stops
        job.desired_state = "cancelled"
        return job, True
    transition(session, job, "cancelled", reason="cancelled by the user", actor="user")
    cancel_unfinished_stages(session, job_id)
    return job, False


def request_pause(
    session: Session, job_id: str, *, reason: Literal["user", "thermal"] = "user"
) -> Job:
    """Ask a running job to pause (RUN-1.2, ADR-0014 rule 6).

    Sets ``desired_state = paused``. The stage stops at its next safe point (a
    training run writes a checkpoint first) and the supervisor makes the
    transition; a job between stages pauses before its next stage starts.
    """
    job = get_job(session, job_id, lock=True)
    check_transition(job.id, job.state, "paused")
    if job.desired_state == "cancelled":
        raise Conflict(
            f"Job {job_id} is being cancelled.",
            suggested_action="Wait for the cancellation to finish.",
        )
    job.desired_state = "paused"
    job.pause_reason = reason
    if job.kind == "hpo_study":  # a study waiting for its trial pauses through it
        from stratal.hpo.control import forward_pause

        forward_pause(session, job)
    return job


def signal_targets(session: Session, job: Job, *, running: bool) -> list[str]:
    """The jobs whose running process must hear a pause or cancel through Redis: the job,
    if a child runs it, and a study's current trial (ADR-0018 rule 5)."""
    from stratal.hpo.control import trial_to_signal

    return ([job.id] if running else []) + trial_to_signal(session, job)


def request_resume(
    session: Session, job_id: str, *, actor: Actor = "user", reason: str = "resumed by the user"
) -> tuple[Job, Enqueue]:
    """Requeue a paused job from the stage that was paused (RUN-1.2); the watchdog also
    resumes jobs it paused for heat (RUN-1.6)."""
    job = get_job(session, job_id, lock=True)
    if job.state != "paused":
        raise InvalidStateTransition(
            f"Job {job_id} is {job.state}, not paused.",
            suggested_action="Only a paused job can be resumed; a failed one is retried.",
        )
    stages = stages_of(session, job_id)
    resume = next((s for s in stages if s.status == "paused"), None) or next(
        (s for s in stages if s.status not in ("completed", "skipped")), None
    )
    if resume is None:
        raise ValidationFailed(f"Job {job_id} has no stage left to resume.")
    resume.status = "queued"
    resume.error = None
    resume.finished_at = None
    job.current_stage_idx = resume.idx
    job.desired_state = None
    job.pause_reason = None
    transition(session, job, "queued", reason=reason, actor=actor)
    return job, Enqueue(job.id, resume.idx, resume.queue)


def request_retry(session: Session, job_id: str) -> tuple[Job, Enqueue]:
    """Requeue a failed job from its first unfinished stage; finished stages are kept."""
    job = get_job(session, job_id, lock=True)
    check_transition(job.id, job.state, "queued")
    stages = stages_of(session, job_id)
    resume = next((s for s in stages if s.status not in ("completed", "skipped")), None)
    if resume is None:
        raise ValidationFailed(f"Job {job_id} has no unfinished stage to retry.")
    for stage in stages:
        if stage.idx == resume.idx:
            stage.status = "queued"
            stage.error = None
            stage.finished_at = None
        elif stage.idx > resume.idx:
            stage.status = "pending"
    job.error = None
    job.current_stage_idx = resume.idx
    transition(session, job, "queued", reason="retry requested by the user", actor="user")
    return job, Enqueue(job.id, resume.idx, resume.queue)


def after_commit(bus: Bus, job_id: str) -> None:
    """Tell live viewers that a job or its events changed. Never raises (NFR-13)."""
    with contextlib.suppress(Exception):
        for kind in ("event", "job"):
            message = {"kind": kind, "job_id": job_id}
            bus.publish(live_channel(job_id), message)
            bus.publish(LIVE_GLOBAL, message)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat().replace("+00:00", "Z") if value is not None else None


def stage_view(stage: JobStage) -> dict[str, Any]:
    return {
        "idx": stage.idx,
        "name": stage.name,
        "queue": stage.queue,
        "status": stage.status,
        "config": stage.config,
        "input_version_id": stage.input_version_id,
        "output_version_id": stage.output_version_id,
        "cache_hit": stage.cache_hit,
        "step": stage.step,
        "total": stage.total,
        "throughput": stage.throughput,
        "eta_seconds": stage.eta_seconds,
        "activity": stage.activity,
        "last_progress_at": _iso(stage.last_progress_at),
        "metrics": stage.metrics,
        "peaks": stage.peaks,
        "started_at": _iso(stage.started_at),
        "finished_at": _iso(stage.finished_at),
        "error": stage.error,
    }


def _study_link(job: Job) -> dict[str, Any] | None:
    """An HPO study's job, or one of its trials: which study, and the trial's number."""
    if job.kind not in ("hpo_study", "hpo_trial") or not job.spec.get("study_id"):
        return None
    return {
        "id": job.spec["study_id"],
        "trial": job.spec.get("trial"),
        "study_job": job.spec.get("study_job"),
    }


def job_view(session: Session, job: Job) -> dict[str, Any]:
    """A job with its stages, as the API returns it."""
    stages = stages_of(session, job.id)
    current = next((s.name for s in stages if s.idx == job.current_stage_idx), None)
    version = model_registry.run_version(session, job.id) if job.kind == "train" else None
    return {
        "id": job.id,
        "kind": job.kind,
        "state": job.state,
        "desired_state": job.desired_state,
        "pause_reason": job.pause_reason,
        "heartbeat_at": _iso(job.heartbeat_at),
        "attempt": job.attempt,
        "dataset": job.spec.get("dataset"),
        "current_stage": current if job.state not in TERMINAL else None,
        "stages": [stage_view(stage) for stage in stages],
        "output_version_id": job.output_version_id,
        "model_version_id": version.id if version is not None else None,
        "model_lineage_id": version.lineage_id if version is not None else None,
        "study": _study_link(job),
        "error": job.error,
        "summary": job.summary,
        "created_at": _iso(job.created_at),
        "started_at": _iso(job.started_at),
        "finished_at": _iso(job.finished_at),
    }


def create_report_job(
    session: Session, version_id: str, config: dict[str, Any]
) -> tuple[Job, Enqueue]:
    """Queue a one-stage job that reports on ``version_id`` (EVAL-1.1, API.md §3.6); a
    ``retrieval`` report scores an index version on the question set (LLM-2.2),
    a ``caption_compare`` one a refine version's two captions (LABEL-1.7)."""
    from stratal.eval.report import EvaluateConfig
    from stratal.label import review as reviews

    version = registry.get_version(session, version_id)
    if config.get("kind") == "retrieval":
        return _create_retrieval_report_job(session, version, config)
    if config.get("kind") == "caption_compare":
        return _create_caption_report_job(session, version, config)
    try:
        resolved = EvaluateConfig.model_validate(config)
    except ValidationError as exc:
        raise ValidationFailed(
            "The report request did not pass validation.",
            suggested_action="Fix the fields listed in 'errors'.",
            errors=field_problems("evaluate", exc),
        ) from None
    if resolved.review_id is not None:
        reviews.review_for_report(session, version_id, resolved.review_id)
    plan = [("evaluate", resolved.model_dump(mode="json"))]
    spec: dict[str, Any] = {"kind": "report", "version_id": version_id, "stages": dict(plan)}
    return create_job_from_plan(
        session,
        kind="report",
        spec=spec,
        plan=plan,
        dataset_id=version.dataset_id,
        input_version_id=version_id,
    )


def _create_retrieval_report_job(
    session: Session, version: Any, config: dict[str, Any]
) -> tuple[Job, Enqueue]:
    from stratal.eval.retrieval import RetrievalEvalConfig

    if version.stage != "index":
        raise ValidationFailed(
            f"Retrieval reports are built on an index version; {version.version_id} is a "
            f"{version.stage} version.",
            suggested_action="Open the corpus's index version and build the report there.",
            errors=[FieldProblem(loc=["kind"], msg="needs an index version", code="invalid")],
        )
    body = {k: v for k, v in config.items() if k != "review_id"}
    try:
        resolved = RetrievalEvalConfig.model_validate(body)
    except ValidationError as exc:
        raise ValidationFailed(
            "The report request did not pass validation.",
            suggested_action="Fix the fields listed in 'errors'.",
            errors=field_problems("retrieval_eval", exc),
        ) from None
    plan = [("retrieval_eval", resolved.model_dump(mode="json"))]
    spec: dict[str, Any] = {
        "kind": "report",
        "version_id": version.version_id,
        "stages": dict(plan),
    }
    return create_job_from_plan(
        session,
        kind="report",
        spec=spec,
        plan=plan,
        dataset_id=version.dataset_id,
        input_version_id=version.version_id,
    )


def _create_caption_report_job(
    session: Session, version: Any, config: dict[str, Any]
) -> tuple[Job, Enqueue]:
    from stratal.eval.caption_report import STAGE, STAGE_COMPARED, CaptionCompareConfig

    if version.stage != STAGE_COMPARED:
        raise ValidationFailed(
            f"Caption comparisons are built on a refine version; {version.version_id} is a "
            f"{version.stage} version.",
            suggested_action="Refine the captions, then build the comparison on that version.",
            errors=[FieldProblem(loc=["kind"], msg="needs a refine version", code="invalid")],
        )
    try:
        resolved = CaptionCompareConfig.model_validate(config)
    except ValidationError as exc:
        raise ValidationFailed(
            "The report request did not pass validation.",
            suggested_action="Fix the fields listed in 'errors'.",
            errors=field_problems(STAGE, exc),
        ) from None
    plan = [(STAGE, resolved.model_dump(mode="json"))]
    spec: dict[str, Any] = {
        "kind": "report",
        "version_id": version.version_id,
        "stages": dict(plan),
    }
    return create_job_from_plan(
        session,
        kind="report",
        spec=spec,
        plan=plan,
        dataset_id=version.dataset_id,
        input_version_id=version.version_id,
    )


# -- registry jobs (M8, REG-2.2 to REG-2.10, ADR-0015) -----------------------------


def create_retention_job(
    session: Session,
    *,
    lineage_ids: list[str] | None = None,
    dry_run: bool = False,
    confirmed: list[str] | None = None,
    reason: str = "requested",
) -> tuple[Job, Enqueue]:
    """Queue a one-stage ``retention`` job on the CPU queue (REG-2.9)."""
    config = stage_registry.RetentionConfig(
        lineage_ids=lineage_ids, dry_run=dry_run, confirmed=confirmed, reason=reason
    ).model_dump(mode="json")
    spec: dict[str, Any] = {
        "kind": "retention",
        "lineage_ids": lineage_ids,
        "dry_run": dry_run,
        "reason": reason,
        "stages": {"retention": config},
    }
    return create_job_from_plan(session, kind="retention", spec=spec, plan=[("retention", config)])


def create_purge_job(
    session: Session, *, request: dict[str, Any], token: str, counts: dict[str, int]
) -> tuple[Job, Enqueue]:
    """Queue a one-stage ``purge`` job on the CPU queue (ADR-0024 rule 1). ``counts`` is the
    confirmed plan's summary, kept in the spec for the jobs list."""
    config = stage_registry.PurgeConfig(request=request, token=token).model_dump(mode="json")
    spec: dict[str, Any] = {
        "kind": "purge",
        "counts": counts,
        "stages": {"purge": config},
    }
    return create_job_from_plan(session, kind="purge", spec=spec, plan=[("purge", config)])


def retention_after_run(session: Session, job: Job) -> Enqueue | None:
    """After a training run completes or is cancelled, clean its lineage (REG-2.2, REG-2.6).
    ``None`` when the run never reached a lineage."""
    if job.kind != "train" or job.state not in ("completed", "cancelled"):
        return None
    version = model_registry.run_version(session, job.id)
    lineage_id = version.lineage_id if version is not None else None
    if lineage_id is None:
        checkpoint = session.get(Checkpoint, job.id)
        lineage_id = checkpoint.lineage_id if checkpoint is not None else None
    if lineage_id is None:
        return None
    _, enqueue = create_retention_job(
        session, lineage_ids=[lineage_id], reason=f"after {job.id} {job.state}"
    )
    return enqueue


def create_score_job(session: Session, version_id: str) -> tuple[Job, Enqueue]:
    """Score on test: a ``score_test`` job running ``test_eval`` once for a trained network
    version that has no test metrics (M11, EVAL-1.3; K8's exception, approved with SCR-11
    v2's low-fi on 2026-11-20). A version with test metrics is never scored again, so a
    study's "computed once" (HPO-1.4) holds."""
    from stratal.core.errors import WeightsDeleted
    from stratal.registry.compare import is_classical, test_metrics

    version = model_registry.get_version(session, version_id)
    if version.state != "trained" or version.dataset_version_id is None:
        raise Conflict(
            f"{version_id} is a {version.state} version; only trained versions are scored.",
            suggested_action="Pick a trained version.",
        )
    if test_metrics(version):
        raise Conflict(
            f"{version_id} already has test metrics; a version is scored on test once.",
            suggested_action="Compare it as it is.",
        )
    if is_classical(version):
        raise Conflict(
            f"{version_id} is a classical model; those are scored at the end of their run.",
            suggested_action="Re-train it to score it.",
        )
    if version.weights_status != "present" or version.weights_path is None:
        raise WeightsDeleted(
            f"The weights of {version_id} were deleted, so it cannot be scored.",
            suggested_action="Re-train it (REG-2.7); the new version is scored when it ends.",
        )
    active = session.scalars(
        select(Job.id).where(
            Job.kind == "score_test",
            Job.state.in_(("queued", "running", "paused", "stalled")),
            Job.spec["model_version_id"].astext == version_id,
        )
    ).first()
    if active is not None:
        raise Conflict(
            f"{version_id} is being scored by {active}.",
            suggested_action=f"Wait for {active} to finish.",
        )
    dataset_version = session.get(DatasetVersion, version.dataset_version_id)
    assert dataset_version is not None
    device = str((version.config or {}).get("device") or "auto")
    return create_job_from_plan(
        session,
        kind="score_test",
        spec={
            "kind": "score_test",
            "model_version_id": version_id,
            "dataset_version": version.dataset_version_id,
        },
        plan=[("test_eval", {"model_version_id": version_id})],
        dataset_id=dataset_version.dataset_id,
        input_version_id=version.dataset_version_id,
        queues={"test_eval": "cpu" if device == "cpu" else "gpu"},
    )


def create_retrain_job(session: Session, version_id: str) -> tuple[Job, Enqueue]:
    """A new run with a version's exact config and dataset version (REG-2.7)."""
    version = model_registry.get_version(session, version_id)
    if version.state != "trained" or version.dataset_version_id is None:
        raise Conflict(
            f"{version_id} is a {version.state} version; only trained versions are re-trained.",
            suggested_action="Re-train a trained version, or start a new run.",
        )
    model_spec: dict[str, Any] = dict(version.config.get("model") or {})
    if version.weights_kind == "adapter" and "split_version_id" in version.config:
        # an image LoRA (IMG-1.2): the same config and seed (ADR-0026 rule 12)
        stored = {k: v for k, v in version.config.items() if k != "split_version_id"}
        request = TrainRequest(
            kind="train",
            dataset_version=version.dataset_version_id,
            lora=LoraConfig.model_validate(stored),
        )
    elif version.weights_kind == "adapter":  # a QLoRA run (LLM-5.1, ADR-0014 Addendum B)
        request = TrainRequest(
            kind="train",
            dataset_version=version.dataset_version_id,
            qlora=QloraConfig.model_validate(version.config),
        )
    else:
        classical = model_spec.get("kind") == "sklearn"
        request = TrainRequest(
            kind="train",
            dataset_version=version.dataset_version_id,
            config=None if classical else TrainConfig.model_validate(version.config),
            classical=ClassicalConfig.model_validate(version.config) if classical else None,
        )
    job, enqueue = create_train_job(session, request)
    job.spec = {**job.spec, "retrain_of": version_id}
    return job, enqueue


# -- image generation (M14, IMG-1.1, ADR-0026 rules 1 to 8) --------------------------------

GPU_JOB_STATES = ("queued", "running", "stalled")
"""A job in one of these states with a GPU stage is in a generation's way (rule 8). A
paused job has given the card back, so it is not."""


def gpu_job_in_the_way(session: Session, engine: Any = None) -> str | None:
    """The job a generation would wait for, named for ``gpu_busy`` (rule 8): the lease's
    holder when it is a job, otherwise an active job with a GPU stage. The inference
    service's own hold does not count: it gives the card back to any job (ADR-0016)."""
    from stratal.runtime.gpu_lease import current_holder

    if engine is not None:
        holder = current_holder(engine)
        if holder is not None and holder.startswith("job_"):
            return holder
    row = session.execute(
        select(Job.id, Job.kind)
        .join(JobStage, JobStage.job_id == Job.id)
        .where(Job.state.in_(GPU_JOB_STATES), JobStage.queue == "gpu")
        .order_by(Job.created_at)
        .limit(1)
    ).first()
    return f"{row[0]} ({row[1]})" if row is not None else None


def create_generate_job(
    session: Session, request: Any, *, engine: Any = None
) -> tuple[Job, Enqueue, Any]:
    """A ``generate`` job and its ``generations`` row (rules 1, 2 and 26). Refused before
    anything is written when SD 1.5 is not pulled, the adapter does not fit (ADR-0015
    Addendum B rule 5), or another GPU job is in the way (rule 8)."""
    from stratal.core.errors import GpuBusy, ModelNotPulled
    from stratal.core.settings import get_settings
    from stratal.db.models import Generation
    from stratal.image.config import (
        BASE,
        GenerateStageConfig,
        draw_seed,
        new_generation_id,
    )
    from stratal.image.generate_stage import check_adapter
    from stratal.pretrained.catalog import get_model, local_path
    from stratal.pretrained.status import models_dir

    data_dir = get_settings().data_dir
    try:
        local_path(models_dir(data_dir), BASE)
    except ModelNotPulled as exc:
        raise ModelNotPulled(
            "SD 1.5 is not downloaded, so images cannot be generated.",
            suggested_action=exc.suggested_action,
        ) from exc
    adapter_name: str | None = None
    if request.adapter_version_id is not None:
        try:
            adapter = check_adapter(session, data_dir, request.adapter_version_id, BASE)
        except ValidationFailed as exc:
            raise ValidationFailed(
                exc.detail,
                suggested_action=exc.suggested_action,
                errors=[FieldProblem(loc=["adapter_version_id"], msg=exc.detail, code="invalid")],
            ) from exc
        adapter_name = adapter.lineage_name
    busy = gpu_job_in_the_way(session, engine)
    if busy is not None:
        raise GpuBusy(
            f"The GPU is in use by {busy}. Generating does not wait for it.",
            suggested_action="Try again when it ends, or pause it.",
        )
    model = get_model(BASE)
    config = GenerateStageConfig(
        generation_id=new_generation_id(),
        prompt=request.prompt,
        negative_prompt=request.negative_prompt,
        seed=request.seed if request.seed is not None else draw_seed(),
        images=request.images,
        steps=request.steps,
        guidance=request.guidance,
        size=request.size,
        adapter_version_id=request.adapter_version_id,
    )
    resolved = config.model_dump(mode="json")
    job, first = create_job_from_plan(
        session,
        kind="generate",
        spec={"kind": "generate", "stages": {"generate": resolved}},
        plan=[("generate", resolved)],
        queues={"generate": "gpu"},
    )
    generation = Generation(
        id=config.generation_id,
        job_id=job.id,
        session_id=request.session_id,
        prompt=config.prompt,
        negative_prompt=config.negative_prompt,
        seed=config.seed,
        images=config.images,
        steps=config.steps,
        guidance=config.guidance,
        scheduler=config.scheduler,
        size=config.size,
        base_model=f"{model.name}@{model.revision}",
        adapter_version_id=config.adapter_version_id,
        details={"adapter": adapter_name} if adapter_name else None,
    )
    session.add(generation)
    session.flush()
    return job, first, generation


def create_translate_job(
    session: Session,
    text: str,
    *,
    target: str,
    source: str | None = None,
    session_id: str | None = None,
    engine: Any = None,
    detected: bool | None = None,
) -> tuple[Job, Enqueue, Any]:
    """A ``translate`` job: one text translated by NLLB-200 (ADR-0028 Addendum A2, A4).
    ``detected`` says the source was found from the script by the caller, which then names
    it; by default it is True exactly when no source is given.
    Refused before anything is written when the text is empty or too long, the direction
    is not one of the six, NLLB is not pulled, or another GPU job is in the way (A3)."""
    from stratal.core.errors import GpuBusy, ModelNotPulled
    from stratal.core.settings import get_settings
    from stratal.pretrained.catalog import local_path
    from stratal.pretrained.status import models_dir
    from stratal.translate.config import TranslateStageConfig
    from stratal.translate.pairs import NLLB, NLLB_CODES, check_text, detect_language

    text = check_text(text)
    detected = source is None if detected is None else detected
    source = detect_language(text) if source is None else source
    unknown = next((c for c in (source, target) if c not in NLLB_CODES), None)
    if unknown is not None or source == target:
        raise ValidationFailed(
            f"NLLB-200 does not know the language {unknown!r}."
            if unknown is not None
            else "The target is the source's language.",
            suggested_action="Choose a language from GET /translate/languages, different "
            "from the source.",
            errors=[
                FieldProblem(
                    loc=["source" if unknown == source and unknown is not None else "target"],
                    msg="unknown language" if unknown is not None else "same as the source",
                    code="invalid",
                )
            ],
        )
    try:
        local_path(models_dir(get_settings().data_dir), NLLB)
    except ModelNotPulled as exc:
        raise ModelNotPulled(
            "NLLB-200 is not downloaded, so Better cannot translate.",
            suggested_action=exc.suggested_action,
        ) from exc
    busy = gpu_job_in_the_way(session, engine)
    if busy is not None:
        raise GpuBusy(
            f"The GPU is in use by {busy}. Better (NLLB) does not wait for it.",
            suggested_action="Try Fast, or again when it ends.",
        )
    config = TranslateStageConfig.model_validate(
        {
            "text": text,
            "source": source,
            "target": target,
            "detected": detected,
            "session_id": session_id,
        }
    )
    resolved = config.model_dump(mode="json")
    job, first = create_job_from_plan(
        session,
        kind="translate",
        spec={"kind": "translate", "stages": {"translate": resolved}},
        plan=[("translate", resolved)],
        queues={"translate": "gpu"},
    )
    return job, first, config


# -- the before/after report (M14, IMG-1.3, ADR-0026 rules 22 to 25) -----------------------


def create_img_compare_job(
    session: Session, adapter_version_id: str, config: dict[str, Any] | None = None
) -> tuple[Job, Enqueue]:
    """A one-stage report job on the GPU queue for a trained SD 1.5 adapter (rule 22). The
    adapter is checked as generation checks it (ADR-0015 Addendum B rule 5)."""
    from stratal.core.settings import get_settings
    from stratal.db.models import ModelVersion
    from stratal.eval.img_compare_config import ImgCompareConfig
    from stratal.image.config import BASE
    from stratal.image.generate_stage import check_adapter

    check_adapter(session, get_settings().data_dir, adapter_version_id, BASE)
    version = session.get(ModelVersion, adapter_version_id)
    assert version is not None
    try:
        resolved = ImgCompareConfig.model_validate(
            {**(config or {}), "adapter_version_id": adapter_version_id}
        ).model_dump(mode="json")
    except ValidationError as exc:
        raise ValidationFailed(
            "The report request did not pass validation.",
            suggested_action="Fix the fields listed in 'errors'.",
            errors=field_problems("img_compare", exc),
        ) from None
    split = version.dataset_version_id
    dataset_id = None
    if split is not None:
        dataset_id = registry.get_version(session, split).dataset_id
    plan = [("img_compare", resolved)]
    spec: dict[str, Any] = {
        "kind": "report",
        "version_id": split,
        "model_version_id": adapter_version_id,
        "stages": dict(plan),
    }
    return create_job_from_plan(
        session,
        kind="report",
        spec=spec,
        plan=plan,
        dataset_id=dataset_id,
        input_version_id=split,
        queues={"img_compare": "gpu"},
    )


def create_translate_compare_job(
    session: Session, adapter_version_id: str, others: list[str] | None = None
) -> tuple[Job, Enqueue]:
    """The translation report of a trained MarianMT adapter (TRANS-1.2, ADR-0028 rule 30), or
    of a model from scratch with a MarianMT tokenizer (EVAL-1.4): a one-stage job on the GPU
    queue comparing the base with ``others`` and the version, on the version's split's test
    pairs. ``422`` for anything else, and for an ``others`` entry that is not such a model."""
    from stratal.db.models import ModelVersion
    from stratal.pretrained.catalog import get_model
    from stratal.translate.compare_config import TranslateCompareConfig
    from stratal.translate.compare_stage import system_kind

    def refuse(detail: str, at: str = "version_id") -> ValidationFailed:
        return ValidationFailed(
            detail,
            suggested_action="Build the report from a trained translation model's page.",
            errors=[FieldProblem(loc=[at], msg="not a translation model", code="invalid")],
        )

    version = session.get(ModelVersion, adapter_version_id)
    if version is None or version.weights_kind not in ("adapter", "full"):
        raise refuse(f"{adapter_version_id} is not a translation model version.")
    if version.state != "trained" or version.weights_status != "present":
        raise refuse(f"{adapter_version_id} has no trained weights.")
    run = version.config or {}
    base_name = str(run.get("base") or (version.base_model or "").split("@")[0])
    try:
        base = get_model(base_name)
    except StratalError as exc:
        raise refuse(f"{adapter_version_id}'s base {base_name} is not on the allow-list.") from exc
    wanted = f"{base.name}@{base.revision}"
    if (
        base.role != "translator"
        or version.dataset_version_id is None
        or system_kind(session, version, wanted) is None
    ):
        raise refuse(f"{adapter_version_id} is not a translation adapter or model from scratch.")
    for other in others or []:
        found = session.get(ModelVersion, other)
        if (
            found is None
            or other == adapter_version_id
            or (others or []).count(other) > 1
            or found.dataset_version_id != version.dataset_version_id
            or system_kind(session, found, wanted) is None
        ):
            raise refuse(
                f"{other} cannot join this report: it must be another trained adapter on "
                f"{wanted}, or a model from scratch with its tokenizer, from the same split "
                "(a model from another split may have trained on these test pairs).",
                at="others",
            )
    systems = [*(others or []), adapter_version_id]
    try:
        resolved = TranslateCompareConfig.model_validate(
            {
                "split_version_id": version.dataset_version_id,
                "base": base.name,
                "source_lang": run.get("source_lang", ""),
                "target_lang": run.get("target_lang", ""),
                "prefix": run.get("prefix", ""),
                "systems": systems,
            }
        ).model_dump(mode="json")
    except ValidationError as exc:
        raise ValidationFailed(
            "The report request did not pass validation.",
            suggested_action="Fix the fields listed in 'errors'.",
            errors=field_problems("translate_compare", exc),
        ) from None
    split = version.dataset_version_id
    plan = [("translate_compare", resolved)]
    spec: dict[str, Any] = {
        "kind": "report",
        "version_id": split,
        "model_version_id": adapter_version_id,
        "stages": dict(plan),
    }
    return create_job_from_plan(
        session,
        kind="report",
        spec=spec,
        plan=plan,
        dataset_id=registry.get_version(session, split).dataset_id,
        input_version_id=split,
        queues={"translate_compare": "gpu"},
    )


def newest_translation_adapter(session: Session, scratch: ModelVersion) -> str | None:
    """The newest trained adapter on a scratch model's tokenizer base and split (EVAL-1.4,
    ADR-0028 rule 31): the "fine-tuned" row of "Scratch against pretrained"."""
    from stratal.db.models import ModelVersion
    from stratal.pretrained.catalog import get_model

    config: dict[str, Any] = scratch.config or {}
    try:
        base = get_model(str(config.get("base", "")))
    except StratalError:
        return None
    return session.scalars(
        select(ModelVersion.id)
        .where(
            ModelVersion.weights_kind == "adapter",
            ModelVersion.base_model == f"{base.name}@{base.revision}",
            ModelVersion.dataset_version_id == scratch.dataset_version_id,
            ModelVersion.state == "trained",
            ModelVersion.weights_status == "present",
        )
        .order_by(ModelVersion.created_at.desc())
        .limit(1)
    ).first()


def create_lm_eval_job(
    session: Session, model_version_id: str, others: list[str] | None = None
) -> tuple[Job, Enqueue]:
    """Queue a held-out ``lm_eval`` report job for a from-scratch LM/MoE version (EVAL-1.7)."""
    from stratal.eval.lm_eval import LmEvalConfig

    version = session.get(ModelVersion, model_version_id)
    if version is None or version.state != "trained" or version.weights_status != "present":
        raise ValidationFailed(
            f"{model_version_id} is not a trained model version with weights on disk.",
            suggested_action="Build the LM evaluation report from a trained Decoder/MoE version.",
        )
    if version.dataset_version_id is None:
        raise ValidationFailed(f"{model_version_id} has no dataset_version_id.")
    ds_ver = registry.get_version(session, version.dataset_version_id)
    for other_id in others or []:
        other = session.get(ModelVersion, other_id)
        if other is None or other.state != "trained" or other.weights_status != "present":
            raise ValidationFailed(
                f"{other_id} cannot join this LM evaluation: weights are not present.",
                errors=[FieldProblem(loc=["others"], msg="weights missing", code="invalid")],
            )
    resolved = LmEvalConfig(model_version_id=model_version_id, others=list(others or []))
    cfg = resolved.model_dump(mode="json")
    return create_job_from_plan(
        session,
        kind="report",
        spec={"kind": "report", "report": "lm_eval", **cfg},
        plan=[("lm_eval", cfg)],
        dataset_id=ds_ver.dataset_id,
        input_version_id=version.dataset_version_id,
    )


def create_sample_gen_job(
    session: Session, model_version_id: str, request: Any
) -> tuple[Any, Job, Enqueue]:
    """Queue a short ``sample_gen`` GPU job for a trained GAN/DiT/UNet version (IMG-1.5)."""
    from stratal.core.errors import WeightsDeleted
    from stratal.db.models import ChatSession, Generation, ModelLineage
    from stratal.image.config import draw_seed, new_generation_id
    from stratal.image.sample_gen_stage import GenSampler, SampleGenRequest, SampleGenStageConfig

    body = (
        request
        if isinstance(request, SampleGenRequest)
        else SampleGenRequest.model_validate(request)
    )
    version = session.get(ModelVersion, model_version_id)
    if version is None:
        raise NotFound(f"No model version {model_version_id}.")
    if version.weights_status != "present":
        raise WeightsDeleted(
            f"Weights of {model_version_id} were deleted ({version.weights_status}).",
            suggested_action="Choose a version with present weights or re-train it.",
        )
    if version.state != "trained":
        raise ValidationFailed(
            f"{model_version_id} is {version.state}; sampling needs a trained version.",
            suggested_action="Wait for training to finish or pick a trained version.",
        )
    metrics = version.metrics or {}
    family = str(metrics.get("gen_family") or "")
    lineage = session.get(ModelLineage, version.lineage_id)
    if not family and lineage is not None and lineage.task == "generation":
        family = "gan"
    if family not in ("gan", "dit", "unet"):
        raise ValidationFailed(
            f"{model_version_id} is not a trained generative model (GAN, DiT, or UNet).",
            suggested_action="Use /predict for classifiers/regressors or /generate for LMs.",
        )
    if body.session_id is not None and session.get(ChatSession, body.session_id) is None:
        raise NotFound(f"No chat session {body.session_id}.")

    pred = str(metrics.get("pred") or "epsilon")
    sampler: GenSampler = (
        body.sampler
        if body.sampler is not None
        else ("gan" if family == "gan" else ("euler" if pred == "flow" else "ddim"))
    )
    seed = body.seed if body.seed is not None else draw_seed()
    gen_id = new_generation_id()
    cfg = SampleGenStageConfig(
        generation_id=gen_id,
        model_version_id=model_version_id,
        count=body.count,
        seed=seed,
        sampler=sampler,
        steps=1 if family == "gan" else body.steps,
        guidance_scale=body.guidance_scale,
        class_label=body.class_label,
        prompt=body.prompt,
        use_ema=body.use_ema,
    ).model_dump(mode="json")

    job, first = create_job_from_plan(
        session,
        kind="generate",
        spec={"kind": "generate", "stage": "sample_gen", **cfg},
        plan=[("sample_gen", cfg)],
        dataset_id=lineage.dataset_id if lineage else None,
        input_version_id=version.dataset_version_id,
    )
    img_sz = int(lineage.input_shape[1] if lineage and len(lineage.input_shape) >= 2 else 64)
    row = Generation(
        id=gen_id,
        job_id=job.id,
        session_id=body.session_id,
        prompt=body.prompt or (body.class_label or f"{family} sample"),
        negative_prompt="",
        seed=seed,
        images=body.count,
        steps=cfg["steps"],
        guidance=body.guidance_scale,
        scheduler=sampler,
        size=img_sz,
        base_model=f"scratch:{family}",
        model_version_id=model_version_id,
        sampler=sampler,
        class_label=body.class_label,
        details={"lineage_name": lineage.name if lineage else None, "gen_family": family},
    )
    session.add(row)
    session.flush()
    return row, job, first


def create_gen_eval_job(
    session: Session,
    model_version_id: str,
    *,
    num_samples: int = 500,
    others: list[str] | None = None,
) -> tuple[Job, Enqueue]:
    """Queue a held-out ``gen_eval`` report job for a trained generative version (EVAL-1.8)."""
    from stratal.eval.gen_eval import GenEvalConfig

    version = session.get(ModelVersion, model_version_id)
    if version is None or version.state != "trained" or version.weights_status != "present":
        raise ValidationFailed(
            f"{model_version_id} is not a trained generative model with weights on disk.",
            suggested_action="Run generative evaluation on a trained GAN, DiT, or UNet version.",
        )
    if version.dataset_version_id is None:
        raise ValidationFailed(f"{model_version_id} has no dataset_version_id.")
    ds_ver = registry.get_version(session, version.dataset_version_id)
    resolved = GenEvalConfig(
        model_version_id=model_version_id,
        num_samples=num_samples,
        others=list(others or []),
    )
    cfg = resolved.model_dump(mode="json")
    return create_job_from_plan(
        session,
        kind="report",
        spec={"kind": "report", "report": "gen_eval", **cfg},
        plan=[("gen_eval", cfg)],
        dataset_id=ds_ver.dataset_id,
        input_version_id=version.dataset_version_id,
    )


def create_dense_eval_job(
    session: Session,
    model_version_id: str,
    *,
    conf_threshold: float = 0.05,
    nms_iou: float = 0.50,
    max_samples: int = 500,
    others: list[str] | None = None,
) -> tuple[Job, Enqueue]:
    """Queue a held-out ``dense_eval`` report job for a dense model version (EVAL-1.9)."""
    from stratal.eval.dense_eval import DenseEvalConfig

    version = session.get(ModelVersion, model_version_id)
    if version is None or version.state != "trained" or version.weights_status != "present":
        raise ValidationFailed(
            f"{model_version_id} is not a trained dense prediction model with weights on disk.",
            suggested_action="Run dense evaluation on a trained detection or segmentation version.",
        )
    if version.dataset_version_id is None:
        raise ValidationFailed(f"{model_version_id} has no dataset_version_id.")
    ds_ver = registry.get_version(session, version.dataset_version_id)
    resolved = DenseEvalConfig(
        model_version_id=model_version_id,
        conf_threshold=conf_threshold,
        nms_iou=nms_iou,
        max_samples=max_samples,
        others=list(others or []),
    )
    cfg = resolved.model_dump(mode="json")
    return create_job_from_plan(
        session,
        kind="report",
        spec={"kind": "report", "report": "dense_eval", **cfg},
        plan=[("dense_eval", cfg)],
        dataset_id=ds_ver.dataset_id,
        input_version_id=version.dataset_version_id,
    )


def create_multimodal_eval_job(
    session: Session,
    model_version_id: str,
    *,
    max_samples: int = 500,
    compute_clip_score: bool = False,
    others: list[str] | None = None,
) -> tuple[Job, Enqueue]:
    """Queue a held-out ``multimodal_eval`` report job for a multimodal version (EVAL-1.9)."""
    from stratal.eval.multimodal_eval import MultimodalEvalConfig

    version = session.get(ModelVersion, model_version_id)
    if version is None or version.state != "trained" or version.weights_status != "present":
        raise ValidationFailed(
            f"{model_version_id} is not a trained multimodal model with weights on disk.",
            suggested_action="Run multimodal evaluation on a trained CLIP or captioner version.",
        )
    if version.dataset_version_id is None:
        raise ValidationFailed(f"{model_version_id} has no dataset_version_id.")
    ds_ver = registry.get_version(session, version.dataset_version_id)
    resolved = MultimodalEvalConfig(
        model_version_id=model_version_id,
        max_samples=max_samples,
        compute_clip_score=compute_clip_score,
        others=list(others or []),
    )
    cfg = resolved.model_dump(mode="json")
    return create_job_from_plan(
        session,
        kind="report",
        spec={"kind": "report", "report": "multimodal_eval", **cfg},
        plan=[("multimodal_eval", cfg)],
        dataset_id=ds_ver.dataset_id,
        input_version_id=version.dataset_version_id,
    )


def create_hybrid_eval_job(
    session: Session,
    model_version_id: str,
    *,
    max_samples: int = 500,
    compute_clip_score: bool = False,
    baseline_version_id: str | None = None,
    others: list[str] | None = None,
) -> tuple[Job, Enqueue]:
    """Queue a held-out ``hybrid_eval`` report job for a Hybrid VLM version (EVAL-1.10)."""
    from stratal.eval.hybrid_eval import HybridEvalConfig

    version = session.get(ModelVersion, model_version_id)
    if version is None or version.state != "trained" or version.weights_status != "present":
        raise ValidationFailed(
            f"{model_version_id} is not a trained Hybrid VLM with weights on disk.",
            suggested_action="Run hybrid evaluation on a trained Hybrid VLM version.",
        )
    if version.dataset_version_id is None:
        raise ValidationFailed(f"{model_version_id} has no dataset_version_id.")
    ds_ver = registry.get_version(session, version.dataset_version_id)
    resolved = HybridEvalConfig(
        model_version_id=model_version_id,
        max_samples=max_samples,
        compute_clip_score=compute_clip_score,
        baseline_version_id=baseline_version_id,
        others=list(others or []),
    )
    cfg = resolved.model_dump(mode="json")
    return create_job_from_plan(
        session,
        kind="report",
        spec={"kind": "report", "report": "hybrid_eval", **cfg},
        plan=[("hybrid_eval", cfg)],
        dataset_id=ds_ver.dataset_id,
        input_version_id=version.dataset_version_id,
    )


def report_after_lora(session: Session, job: Job) -> Enqueue | None:
    """Rule 22: a completed image LoRA, seq2seq, LM, dense, or multimodal run queues its report."""
    if job.kind not in ("train", "import") or job.state != "completed":
        return None
    names = {s.name for s in stages_of(session, job.id)}
    version = model_registry.run_version(session, job.id)
    if version is None or version.state != "trained":
        return None
    task = (version.metrics or {}).get("task")
    if "train" in names and task == "language_modeling":
        _, enqueue = create_lm_eval_job(session, version.id)
        return enqueue
    if "train" in names and task in ("detection", "segmentation"):
        _, enqueue = create_dense_eval_job(session, version.id)
        return enqueue
    if "train" in names and task in ("multimodal_dual", "multimodal_caption"):
        _, enqueue = create_multimodal_eval_job(session, version.id)
        return enqueue
    if "train" in names and task == "multimodal_hybrid":
        _, enqueue = create_hybrid_eval_job(session, version.id)
        return enqueue
    if not names & {"lora", "lora_import", "seq2seq"}:
        return None
    if "seq2seq" in names:  # ADR-0028 rule 24: the base against the new adapter
        others: list[str] = []
        if version.weights_kind == "full":  # EVAL-1.4: also the newest adapter on the split
            adapter = newest_translation_adapter(session, version)
            others = [adapter] if adapter is not None else []
        parent = session.get(ModelVersion, version.parent_version_id or "")
        if (  # Addendum C3: the adapter it continued, when it was trained on the same split
            parent is not None
            and parent.weights_kind == "adapter"
            and parent.dataset_version_id == version.dataset_version_id
        ):
            others = [parent.id]
        _, enqueue = create_translate_compare_job(session, version.id, others)
        return enqueue
    _, enqueue = create_img_compare_job(session, version.id)
    return enqueue
