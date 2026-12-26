"""Registry for v2 model-builder library entries (ADR-0029 rule 10).

Pure Python throughout: imported by ``api`` for validation and schema generation,
and by ``compile_v2`` in the PyTorch workers.
"""

from typing import Annotated, Any, cast

from pydantic import BeforeValidator, SerializeAsAny, WithJsonSchema

from stratal.build.library.base import AppliedV2, BaseLayerV2, LayerOrigin, PortSpec
from stratal.build.library.core import CORE_LAYER_TYPES
from stratal.build.library.routes import ROUTE_LAYER_TYPES

LIBRARY_TYPES: tuple[type[BaseLayerV2], ...] = (*CORE_LAYER_TYPES, *ROUTE_LAYER_TYPES)

BY_TYPE: dict[str, type[BaseLayerV2]] = {
    str(cls.model_fields["type"].default): cls for cls in LIBRARY_TYPES
}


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


def layer_catalog() -> list[dict[str, Any]]:
    """Catalogue metadata per layer type for SCR-08's searchable palette."""
    entries: list[dict[str, Any]] = []
    for cls in LIBRARY_TYPES:
        type_name = str(cls.model_fields["type"].default)
        sample = cls()
        entries.append(
            {
                "type": type_name,
                "title": cls.title or cls.__name__,
                "group": cls.group,
                "origin": cls.origin,
                "input_ports": [p.name for p in sample.input_ports()],
                "output_ports": [p.name for p in sample.output_ports()],
            }
        )
    return entries


__all__ = [
    "BY_TYPE",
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
