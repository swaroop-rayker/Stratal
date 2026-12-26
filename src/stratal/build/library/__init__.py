"""Registry for all 112 active v2 model-builder library entries in 13 groups (ADR-0029 rule 10).

Pure Python throughout: imported by ``api`` for validation and schema generation,
and by ``compile_v2`` in the PyTorch workers. The 5 ``later`` entries from mockup
frame C are listed in :data:`LATER_CATALOG` as disabled display metadata only.
"""

from typing import Annotated, Any, cast

from pydantic import BeforeValidator, SerializeAsAny, WithJsonSchema

from stratal.build.library.attn_rec_reg import ATTN_REC_REG_LAYER_TYPES
from stratal.build.library.base import AppliedV2, BaseLayerV2, LayerOrigin, PortSpec
from stratal.build.library.conv_norm_act import CONV_NORM_ACT_LAYER_TYPES
from stratal.build.library.core import CORE_LAYER_TYPES
from stratal.build.library.generative_blocks_pretrained import GEN_BLOCK_FROZEN_LAYER_TYPES
from stratal.build.library.io_dense import IO_DENSE_LAYER_TYPES
from stratal.build.library.routes import ROUTE_LAYER_TYPES
from stratal.build.library.transforms import TRANSFORM_LAYER_TYPES

LIBRARY_TYPES: tuple[type[BaseLayerV2], ...] = (
    *CORE_LAYER_TYPES,
    *ROUTE_LAYER_TYPES,
    *IO_DENSE_LAYER_TYPES,
    *CONV_NORM_ACT_LAYER_TYPES,
    *ATTN_REC_REG_LAYER_TYPES,
    *TRANSFORM_LAYER_TYPES,
    *GEN_BLOCK_FROZEN_LAYER_TYPES,
)

BY_TYPE: dict[str, type[BaseLayerV2]] = {
    str(cls.model_fields["type"].default): cls for cls in LIBRARY_TYPES
}

GROUP_ORDER: tuple[str, ...] = (
    "Inputs and outputs",
    "Dense and embedding",
    "Convolution and pooling",
    "Normalisation",
    "Activations",
    "Attention and positions",
    "Recurrent and state",
    "Transformations",
    "Routes and merges",
    "Regularisation",
    "Generative parts",
    "Template blocks",
    "Pretrained, frozen",
)

LATER_CATALOG: tuple[dict[str, str], ...] = (
    {"type": "conv3d", "title": "Conv3d", "group": "Convolution and pooling", "origin": "later"},
    {
        "type": "relative_bias",
        "title": "Relative bias",
        "group": "Attention and positions",
        "origin": "later",
    },
    {
        "type": "state_space",
        "title": "State-space (S4/Mamba)",
        "group": "Recurrent and state",
        "origin": "later",
    },
    {
        "type": "custom_formula",
        "title": "Custom formula",
        "group": "Transformations",
        "origin": "later",
    },
    {
        "type": "vector_quantiser",
        "title": "Vector quantiser",
        "group": "Generative parts",
        "origin": "later",
    },
)


def parse_layer_v2(value: Any) -> BaseLayerV2:
    """Validate a dict or ``BaseLayerV2`` instance against :data:`BY_TYPE`."""
    if isinstance(value, BaseLayerV2):
        return value
    if not isinstance(value, dict):
        raise ValueError("layer must be an object with a 'type' field")
    data = cast(dict[str, Any], value)
    layer_type = data.get("type")
    if not isinstance(layer_type, str) or layer_type not in BY_TYPE:
        raise ValueError(f"unknown layer type {layer_type!r}")
    return BY_TYPE[layer_type].model_validate(data)


def v2_layer_schema() -> dict[str, Any]:
    """Combined JSON Schema of every active v2 layer type, under ``$defs``."""
    defs: dict[str, Any] = {}
    refs: list[dict[str, str]] = []
    for cls in LIBRARY_TYPES:
        name = cls.__name__
        defs[name] = cls.model_json_schema()
        refs.append({"$ref": f"#/$defs/{name}"})
    return {"$defs": defs, "oneOf": refs}


LayerV2 = Annotated[
    SerializeAsAny[BaseLayerV2],
    BeforeValidator(parse_layer_v2),
    WithJsonSchema({"type": "object", "required": ["type"]}),
]
"""Pydantic field type for any active v2 library entry."""


def layer_catalog(*, include_later: bool = True) -> list[dict[str, Any]]:
    """Catalogue metadata per layer type for SCR-08's searchable 13-group palette."""
    entries: list[dict[str, Any]] = []
    for cls in LIBRARY_TYPES:
        type_name = str(cls.model_fields["type"].default)
        sample = cls()
        entry: dict[str, Any] = {
            "type": type_name,
            "title": cls.title or cls.__name__,
            "group": cls.group,
            "origin": cls.origin,
            "input_ports": [p.name for p in sample.input_ports()],
            "output_ports": [p.name for p in sample.output_ports()],
        }
        cat = getattr(cls, "catalog_name", None)
        if isinstance(cat, str):
            entry["catalog_name"] = cat
        entries.append(entry)
    if include_later:
        entries.extend(dict(item) for item in LATER_CATALOG)
    group_rank = {g: i for i, g in enumerate(GROUP_ORDER)}
    entries.sort(key=lambda e: (group_rank.get(e["group"], 999), e["origin"] == "later"))
    return entries


__all__ = [
    "BY_TYPE",
    "GROUP_ORDER",
    "LATER_CATALOG",
    "LIBRARY_TYPES",
    "AppliedV2",
    "BaseLayerV2",
    "LayerOrigin",
    "LayerV2",
    "PortSpec",
    "layer_catalog",
    "parse_layer_v2",
    "v2_layer_schema",
]
