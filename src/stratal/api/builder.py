"""The model builder's API (M9, ADR-0017; docs/API.md §3.11).

- ``GET /model-specs/schema``: the JSON Schema of a layer and of a graph spec, from
  which SCR-08 generates its forms (UI-2.3).
- ``POST /model-specs/validate``: shapes, parameter counts, the memory estimate and
  every problem, between a dataset version's locked ends (BUILD-1.3 to BUILD-1.6). A
  spec with problems is a ``200`` whose ``problems`` list them; a field out of range
  is a ``422 validation_error`` (BUILD-1.2).
- ``GET /dataset-types``: each type's input, model families and default metrics
  (DATA-5.5).
- ``/model-templates``: saved specs (BUILD-1.7).

Plain Python throughout: the API image has no ML library (ADR-0017 rule 4).
"""

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Query, Response
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from stratal.api.jobs import Db
from stratal.build import blocks_store, codegen, store
from stratal.build.fixes import GraphFix, apply_fix
from stratal.build.io import v2_input_shapes_for_version, version_io
from stratal.build.layers import Layer
from stratal.build.library import layer_catalog, v2_layer_schema
from stratal.build.shapes import Shape
from stratal.build.spec import (
    MAX_EDGES,
    MAX_NODES,
    GraphSpec,
    Optimizer,
    SpecReport,
    validate_graph,
)
from stratal.build.spec_v2 import (
    MAX_EDGES_V2,
    MAX_NODES_V2,
    AnyGraphSpec,
    BlockDef,
    GraphSpecV2,
    SpecReportV2,
    validate_graph_v2,
)
from stratal.core.settings import get_settings
from stratal.data.dataset_types import TYPE_INFO, Family, InputKind
from stratal.db.engine import get_engine
from stratal.runtime import stages as stage_registry

router = APIRouter(tags=["builder"])


class SpecSchema(BaseModel):
    layer: dict[str, Any]
    graph: dict[str, Any]
    max_nodes: int
    max_edges: int
    v2_layers: dict[str, Any]
    v2_catalog: list[dict[str, Any]]
    v2_graph: dict[str, Any]
    v2_max_nodes: int
    v2_max_edges: int


@router.get("/model-specs/schema", response_model=SpecSchema)
def spec_schema() -> SpecSchema:
    """JSON Schemas for SCR-08's forms (UI-2.3): one per layer type, under ``$defs``."""
    return SpecSchema(
        layer=TypeAdapter(Layer).json_schema(),
        graph=GraphSpec.model_json_schema(),
        max_nodes=MAX_NODES,
        max_edges=MAX_EDGES,
        v2_layers=v2_layer_schema(),
        v2_catalog=layer_catalog(),
        v2_graph=GraphSpecV2.model_json_schema(),
        v2_max_nodes=MAX_NODES_V2,
        v2_max_edges=MAX_EDGES_V2,
    )


class ValidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    graph: AnyGraphSpec
    dataset_version: str | None = Field(
        default=None, description="The split the model will train on."
    )
    input_shapes: dict[str, dict[str, Any]] | None = Field(
        default=None, description="Explicit named input shapes for v2 design-only validation."
    )
    optimizer: Optimizer = Field(default="adam", description="For the memory estimate.")


class DatasetEnds(BaseModel):
    version_id: str
    dataset_type: str
    input: dict[str, Any] | None
    input_text: str | None
    output_size: int | None
    classes: list[str]
    families: list[Family]
    trainable: bool
    problem: str | None


class ValidateResponse(BaseModel):
    dataset: DatasetEnds | None
    report: SpecReport | SpecReportV2 | None
    """``None`` when the dataset version cannot feed the builder (``dataset.problem``)."""


@router.post("/model-specs/validate", response_model=ValidateResponse)
def validate_spec(session: Db, body: ValidateRequest) -> ValidateResponse:
    """Check a v1 or v2 spec against a dataset version's ends (BUILD-1.3–1.6, BUILD-2.4–2.8)."""
    if isinstance(body.graph, GraphSpecV2):
        ends_out: DatasetEnds | None = None
        shapes: dict[str, Shape] = {}
        if body.dataset_version is not None:
            io = version_io(get_engine(), get_settings().data_dir, body.dataset_version)
            shapes = v2_input_shapes_for_version(
                get_engine(), get_settings().data_dir, body.dataset_version, body.graph
            )
            is_img_cap_split = io.dataset_type == "image_caption" and (
                io.problem is None or "not trained by the builder" in io.problem
            )
            dense_problem = io.problem
            if io.dataset_type == "boxes_masks" and "masks" in body.graph.outputs:
                from stratal.data import registry as data_registry
                from stratal.data.records import has_masks_of

                _, mpath = data_registry.manifest_for(
                    session, get_settings().data_dir, body.dataset_version
                )
                if not has_masks_of(mpath):
                    dense_problem = (
                        "This boxes_masks split has no segmentation masks (missing_masks). "
                        "Re-ingest with masks or switch to a detection head."
                    )
            ends_out = DatasetEnds(
                version_id=io.version_id,
                dataset_type=io.dataset_type,
                input=io.input_shape.as_json() if io.input_shape is not None else None,
                input_text=(
                    " · ".join(f"{k}: {s.describe()}" for k, s in shapes.items())
                    if is_img_cap_split and shapes
                    else (io.input_shape.describe() if io.input_shape is not None else None)
                ),
                output_size=io.output_size,
                classes=list(io.classes),
                families=list(io.info.families),
                trainable=True if is_img_cap_split else io.info.trainable,
                problem=None if is_img_cap_split else dense_problem,
            )
        if body.input_shapes is not None:
            for name, raw_shape in body.input_shapes.items():
                shapes[name] = Shape.from_json(raw_shape)
        report_v2 = validate_graph_v2(
            body.graph,
            input_shapes=shapes,
            optimizer=body.optimizer,
            block_resolver=blocks_store.make_block_resolver(session),
        )
        return ValidateResponse(dataset=ends_out, report=report_v2)

    if body.dataset_version is None:
        from stratal.core.errors import ValidationFailed

        raise ValidationFailed("dataset_version is required for spec_version 1.")
    io = version_io(get_engine(), get_settings().data_dir, body.dataset_version)
    ends = DatasetEnds(
        version_id=io.version_id,
        dataset_type=io.dataset_type,
        input=io.input_shape.as_json() if io.input_shape is not None else None,
        input_text=io.input_shape.describe() if io.input_shape is not None else None,
        output_size=io.output_size,
        classes=list(io.classes),
        families=list(io.info.families),
        trainable=io.info.trainable,
        problem=io.problem,
    )
    if io.input_shape is None or io.output_size is None:
        return ValidateResponse(dataset=ends, report=None)
    report = validate_graph(
        body.graph,
        input_shape=io.input_shape,
        output_size=io.output_size,
        optimizer=body.optimizer,
        families=io.info.families,
    )
    return ValidateResponse(dataset=ends, report=report)


class ApplyFixRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    graph: GraphSpecV2
    fix: GraphFix


@router.post("/model-specs/apply-fix", response_model=GraphSpecV2)
def apply_graph_fix(body: ApplyFixRequest) -> GraphSpecV2:
    """Apply a one-click fix from ``POST /model-specs/validate`` (BUILD-2.8)."""
    return apply_fix(body.graph, body.fix)


class CodeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    graph: AnyGraphSpec
    dataset_version: str | None = None
    input_shapes: dict[str, dict[str, Any]] | None = None
    optimizer: Optimizer = "adam"


class CodeResponse(BaseModel):
    python: str
    spec_json: str
    spec: AnyGraphSpec
    structure_hash: str


@router.post("/model-specs/code", response_model=CodeResponse)
def spec_code(session: Db, body: CodeRequest) -> CodeResponse:
    """Generate read-only PyTorch code and self-contained canonical JSON (BUILD-2.10, INV-01)."""
    import json

    from stratal.build.spec import canonical as canonical_v1
    from stratal.build.spec import structure_hash as structure_hash_v1
    from stratal.build.spec_v2 import structure_hash_v2

    if isinstance(body.graph, GraphSpecV2):
        snap = blocks_store.resolve_and_snapshot_blocks(
            body.graph, blocks_store.make_block_resolver(session)
        )
        shapes: dict[str, Shape] = {}
        if body.dataset_version is not None:
            shapes = v2_input_shapes_for_version(
                get_engine(), get_settings().data_dir, body.dataset_version, snap
            )
        if body.input_shapes is not None:
            for name, raw_shape in body.input_shapes.items():
                shapes[name] = Shape.from_json(raw_shape)
        rep_v2 = (
            validate_graph_v2(snap, input_shapes=shapes, optimizer=body.optimizer)
            if shapes
            else None
        )
        py_code = codegen.generate_pytorch_code(snap, report=rep_v2)
        digest = structure_hash_v2(snap)
        return CodeResponse(
            python=py_code,
            spec_json=json.dumps(snap.model_dump(mode="json"), indent=2),
            spec=snap,
            structure_hash=digest,
        )

    form_v1 = canonical_v1(body.graph)
    rep_v1: SpecReport | None = None
    if body.dataset_version is not None:
        io = version_io(get_engine(), get_settings().data_dir, body.dataset_version)
        if io.input_shape is not None and io.output_size is not None:
            rep_v1 = validate_graph(
                form_v1,
                input_shape=io.input_shape,
                output_size=io.output_size,
                optimizer=body.optimizer,
                families=io.info.families,
            )
    py_code = codegen.generate_pytorch_code(form_v1, report=rep_v1)
    digest = structure_hash_v1(form_v1)
    return CodeResponse(
        python=py_code,
        spec_json=json.dumps(form_v1.model_dump(mode="json"), indent=2),
        spec=form_v1,
        structure_hash=digest,
    )


class ImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw: str | dict[str, Any]
    dataset_version: str | None = None
    input_shapes: dict[str, dict[str, Any]] | None = None
    optimizer: Optimizer = "adam"


class ImportResponse(BaseModel):
    spec: AnyGraphSpec
    report: SpecReport | SpecReportV2 | None
    structure_hash: str


@router.post("/model-specs/import", response_model=ImportResponse)
def import_spec(session: Db, body: ImportRequest) -> ImportResponse:
    """Safely parse and validate a JSON spec without executing code (BUILD-2.10.AC1, NFR-8)."""
    spec, digest = codegen.import_spec_json(body.raw)
    if isinstance(spec, GraphSpecV2):
        shapes: dict[str, Shape] = {}
        if body.dataset_version is not None:
            shapes = v2_input_shapes_for_version(
                get_engine(), get_settings().data_dir, body.dataset_version, spec
            )
        if body.input_shapes is not None:
            for name, raw_shape in body.input_shapes.items():
                shapes[name] = Shape.from_json(raw_shape)
        rep_v2 = (
            validate_graph_v2(
                spec,
                input_shapes=shapes,
                optimizer=body.optimizer,
                block_resolver=blocks_store.make_block_resolver(session),
            )
            if shapes
            else None
        )
        return ImportResponse(spec=spec, report=rep_v2, structure_hash=digest)

    rep_v1: SpecReport | None = None
    if body.dataset_version is not None:
        io = version_io(get_engine(), get_settings().data_dir, body.dataset_version)
        if io.input_shape is not None and io.output_size is not None:
            rep_v1 = validate_graph(
                spec,
                input_shape=io.input_shape,
                output_size=io.output_size,
                optimizer=body.optimizer,
                families=io.info.families,
            )
    return ImportResponse(spec=spec, report=rep_v1, structure_hash=digest)


class TypeStage(BaseModel):
    name: str
    optional: bool
    """Run only when the request configures it (``transform``, ADR-0019 Addendum B rule 25)."""


class DatasetTypeOut(BaseModel):
    name: str
    title: str
    input_kind: InputKind | None
    families: list[Family]
    default_metrics: list[str]
    trainable: bool
    note: str
    source: str
    """What a source folder of this type holds (the Start pipeline drawer, SCREENS.md v4)."""
    stages: list[TypeStage]
    """The type's pipeline stages in order, as POST /jobs runs them (open point 7b)."""
    lm_stages: list[TypeStage] | None = None
    """Optional alternate LM pipeline branch stages (text_corpus, DATA-4.9, ADR-0031)."""


@router.get("/dataset-types", response_model=list[DatasetTypeOut])
def dataset_types() -> list[DatasetTypeOut]:
    """Each dataset type's input, compatible model families and default metrics (DATA-5.5),
    and its pipeline's stages with what its source folder holds (DATA-5.2)."""
    available = stage_registry.registered()
    return [
        DatasetTypeOut(
            name=t.name,
            title=t.title,
            input_kind=t.input_kind,
            families=list(t.families),
            default_metrics=list(t.default_metrics),
            trainable=t.trainable,
            note=t.note,
            source=t.source,
            stages=[
                TypeStage(name=name, optional=name in stage_registry.OPTIONAL_STAGES)
                for name in stage_registry.PIPELINE_ORDERS[t.name]
                if name in available
            ],
            lm_stages=(
                [
                    TypeStage(name=name, optional=name in stage_registry.OPTIONAL_STAGES)
                    for name in stage_registry.TEXT_CORPUS_LM_ORDER
                    if name in available
                ]
                if t.name == "text_corpus"
                else None
            ),
        )
        for t in TYPE_INFO.values()
    ]


# ---------------------------------------------------------------------------- templates


class TemplateOut(BaseModel):
    id: str
    name: str
    description: str
    dataset_type: str
    builtin: bool
    spec: AnyGraphSpec
    structure_hash: str
    created_at: datetime
    updated_at: datetime


class TemplateCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=500)
    dataset_type: str
    spec: AnyGraphSpec


class TemplateUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=500)
    spec: AnyGraphSpec | None = None


@router.get("/model-templates", response_model=list[TemplateOut])
def list_templates(session: Db, dataset_type: str | None = Query(default=None)) -> list[Any]:
    store.ensure_builtins(session)
    session.commit()
    return [
        store.template_view(t) for t in store.list_templates(session, dataset_type=dataset_type)
    ]


@router.post("/model-templates", response_model=TemplateOut, status_code=201)
def create_template(session: Db, body: TemplateCreate) -> Any:
    template = store.create_template(
        session,
        name=body.name,
        description=body.description,
        spec=body.spec,
        dataset_type=body.dataset_type,
    )
    session.commit()
    return store.template_view(template)


@router.get("/model-templates/{template_id}", response_model=TemplateOut)
def get_template(session: Db, template_id: str) -> Any:
    return store.template_view(store.get_template(session, template_id))


@router.put("/model-templates/{template_id}", response_model=TemplateOut)
def update_template(session: Db, template_id: str, body: TemplateUpdate) -> Any:
    template = store.update_template(
        session, template_id, name=body.name, description=body.description, spec=body.spec
    )
    session.commit()
    return store.template_view(template)


@router.delete("/model-templates/{template_id}", status_code=204)
def delete_template(session: Db, template_id: str) -> Response:
    store.delete_template(session, template_id)
    session.commit()
    return Response(status_code=204)


# ---------------------------------------------------------------------------- blocks (BUILD-2.7)


class BlockUsageOut(BaseModel):
    kind: str
    id: str
    name: str
    node_ids: list[str]


class BlockOut(BaseModel):
    id: str
    name: str
    description: str
    spec: BlockDef
    structure_hash: str
    usages: list[BlockUsageOut] = Field(default_factory=list[BlockUsageOut])
    created_at: datetime
    updated_at: datetime


class BlockCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
    description: str = Field(default="", max_length=500)
    spec: BlockDef


class BlockUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(
        default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$"
    )
    description: str | None = Field(default=None, max_length=500)
    spec: BlockDef | None = None


@router.get("/model-blocks", response_model=list[BlockOut])
def list_blocks(session: Db) -> list[Any]:
    return [
        blocks_store.block_view(b, blocks_store.block_usages(session, b.id))
        for b in blocks_store.list_blocks(session)
    ]


@router.post("/model-blocks", response_model=BlockOut, status_code=201)
def create_block(session: Db, body: BlockCreate) -> Any:
    block = blocks_store.create_block(
        session, name=body.name, description=body.description, spec=body.spec
    )
    session.commit()
    return blocks_store.block_view(block, [])


@router.get("/model-blocks/{block_id}", response_model=BlockOut)
def get_block(session: Db, block_id: str) -> Any:
    block = blocks_store.get_block(session, block_id)
    return blocks_store.block_view(block, blocks_store.block_usages(session, block.id))


@router.put("/model-blocks/{block_id}", response_model=BlockOut)
def update_block(session: Db, block_id: str, body: BlockUpdate) -> Any:
    block = blocks_store.update_block(
        session, block_id, name=body.name, description=body.description, spec=body.spec
    )
    session.commit()
    return blocks_store.block_view(block, blocks_store.block_usages(session, block.id))


@router.delete("/model-blocks/{block_id}", status_code=204)
def delete_block(session: Db, block_id: str, detach: bool = Query(default=False)) -> Response:
    blocks_store.delete_block(session, block_id, detach=detach)
    session.commit()
    return Response(status_code=204)


# ------------------------------------------------------------------ arch templates (BUILD-2.1–2.3)


class ArchTemplateBuildRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config: dict[str, Any] = Field(default_factory=dict)
    preset: str | None = None
    dataset_version: str | None = None
    optimizer: Optimizer = "adam"


class ArchTemplateBuildResponse(BaseModel):
    template_id: str
    preset: str | None = None
    config: dict[str, Any]
    spec: GraphSpecV2 | None = None
    diagram: dict[str, Any]
    problems: list[dict[str, Any]]
    report: SpecReportV2 | None = None
    compatible: bool = True
    incompatible_reason: str | None = None
    trainable_parameters: int
    active_parameters: int
    frozen_parameters: int
    fixed_parameters: int


def _version_context(
    dataset_version: str | None,
) -> tuple[str | None, str | None, tuple[str, str] | None]:
    """Return ``(dataset_type, dataset_slug, languages)`` for a version ID."""
    if dataset_version is None:
        return None, None, None
    from sqlalchemy.orm import Session

    from stratal.build.io import version_languages
    from stratal.data import registry
    from stratal.db.models import Dataset

    engine = get_engine()
    data_dir = get_settings().data_dir
    io = version_io(engine, data_dir, dataset_version)
    slug: str | None = None
    with Session(engine) as session:
        ver = registry.get_version(session, dataset_version)
        ds = session.get(Dataset, ver.dataset_id)
        if ds is not None:
            slug = ds.slug
    langs = (
        version_languages(engine, data_dir, dataset_version)
        if io.dataset_type == "parallel_text"
        else None
    )
    return io.dataset_type, slug, langs


@router.get("/model-specs/templates")
def list_arch_templates(
    dataset_version: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    """Return gallery metadata for all ten architecture templates (BUILD-2.1, ADR-0029 §6)."""
    from stratal.build import arch_templates

    dtype, slug, langs = _version_context(dataset_version)
    return [
        item.model_dump(mode="json")
        for item in arch_templates.list_templates(
            dataset_type=dtype, dataset_name=slug, languages=langs
        )
    ]


@router.post("/model-specs/templates/{template_id}/build", response_model=ArchTemplateBuildResponse)
def build_arch_template(
    template_id: str,
    body: ArchTemplateBuildRequest,
) -> ArchTemplateBuildResponse:
    """Build a template config into a v2 GraphSpec, diagram and report (BUILD-2.1–2.3)."""
    from stratal.build import arch_templates
    from stratal.build.io import marian_tokenizer_vocab
    from stratal.core.errors import NotFound, ValidationFailed

    if template_id not in arch_templates.TEMPLATES:
        raise NotFound(f"Unknown architecture template '{template_id}'.")

    dtype, slug, langs = _version_context(body.dataset_version)
    cfg = dict(body.config)
    if (
        template_id == "detect"
        and dtype == "labelled_images"
        and "task" not in cfg
        and body.preset is None
    ):
        cfg["task"] = "classify"
    boxes_has_masks: bool | None = None
    if template_id == "detect" and dtype == "boxes_masks" and body.dataset_version:
        from sqlalchemy.orm import Session

        from stratal.data import registry as data_registry
        from stratal.data.records import has_masks_of

        io_bm = version_io(get_engine(), get_settings().data_dir, body.dataset_version)
        if "classes" not in cfg and body.preset is None and io_bm.classes:
            cfg["classes"] = len(io_bm.classes)
        with Session(get_engine()) as s_bm:
            _, mpath = data_registry.manifest_for(
                s_bm, get_settings().data_dir, body.dataset_version
            )
            boxes_has_masks = has_masks_of(mpath)
    if (
        template_id == "encdec"
        and dtype == "parallel_text"
        and "vocab" not in cfg
        and body.preset is None
    ):
        marian_vocab = marian_tokenizer_vocab(get_settings().data_dir, langs)
        if marian_vocab is not None:
            cfg["vocab"] = marian_vocab
    if (
        template_id in ("decoder", "moe")
        and dtype == "text_corpus"
        and body.dataset_version
        and body.preset is None
    ):
        from stratal.build.io import corpus_tokenizer_info

        tok_meta = corpus_tokenizer_info(
            get_engine(), get_settings().data_dir, body.dataset_version
        )
        if tok_meta is not None:
            if "vocab" not in cfg:
                cfg["vocab"] = int(tok_meta["actual_vocab_size"])
            if "ctx" not in cfg:
                cfg["ctx"] = int(tok_meta["max_length"])

    try:
        built = arch_templates.build_template(template_id, cfg, preset=body.preset)
    except KeyError as exc:
        raise ValidationFailed(str(exc)) from exc

    compat, reason = arch_templates.template_fits_dataset(
        template_id, dtype, config=built.config, dataset_name=slug, languages=langs
    )
    if (
        compat
        and template_id == "detect"
        and dtype == "boxes_masks"
        and built.config.get("task") == "segment"
        and boxes_has_masks is False
    ):
        compat = False
        reason = (
            "This boxes_masks split has no segmentation masks (missing_masks). "
            "Re-ingest with masks or choose the 'detect' task."
        )

    report: SpecReportV2 | None = None
    if built.spec is not None:
        report = validate_graph_v2(
            built.spec,
            input_shapes=arch_templates.spec_input_shapes(built.spec),
            optimizer=body.optimizer,
        )

    return ArchTemplateBuildResponse(
        template_id=built.template_id,
        preset=built.preset,
        config=built.config,
        spec=built.spec,
        diagram=built.diagram.model_dump(mode="json"),
        problems=[p.model_dump(mode="json") for p in built.problems],
        report=report,
        compatible=compat,
        incompatible_reason=reason,
        trainable_parameters=built.trainable_parameters,
        active_parameters=built.active_parameters,
        frozen_parameters=built.frozen_parameters,
        fixed_parameters=built.fixed_parameters,
    )
