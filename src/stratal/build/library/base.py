"""Base protocol for v2 model-builder library entries (ADR-0029 rules 7 and 10).

Every entry in the 13-group layer library is a frozen Pydantic model with
``extra="forbid"`` that declares:

- its named input and output ports (:class:`PortSpec`);
- pure-Python shape inference and parameter counts (:meth:`apply_ports`);
- catalogue metadata (``group``, ``title``, ``origin``) exported by
  ``GET /model-specs/schema``.

No PyTorch is imported anywhere under ``stratal.build.library``.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict

from stratal.build.shapes import Shape, SpecProblem
from stratal.data.dataset_types import Family

LayerOrigin = Literal["existing", "torch", "scratch", "frozen"]
"""Where the layer comes from, matching mockup SCR-08freeform_v1 frame C."""


@dataclass(frozen=True)
class PortSpec:
    """One named input or output port on a v2 layer (ADR-0029 rule 7)."""

    name: str
    required: bool = True
    variadic: bool = False
    description: str = ""


@dataclass(frozen=True)
class AppliedV2:
    """Pure-Python inference result for one v2 layer node."""

    outputs: dict[str, Shape]
    parameters: int
    fixed_parameters: int = 0
    """Non-trainable buffers such as fixed 2-D sinusoidal positions (BUILD-2.3)."""
    frozen_parameters: int = 0
    """Pretrained frozen weights counted apart from the 100 M trainable cap (BUILD-2.4)."""
    inactive_parameters: int = 0
    """Expert parameters not active per token in an MoE layer (BUILD-2.1)."""

    @property
    def primary_shape(self) -> Shape:
        if "out" in self.outputs:
            return self.outputs["out"]
        return next(iter(self.outputs.values()))


SINGLE_IN: tuple[PortSpec, ...] = (PortSpec("in"),)
SINGLE_OUT: tuple[PortSpec, ...] = (PortSpec("out"),)
MERGE_PORTS: tuple[PortSpec, ...] = (
    PortSpec("a", required=False),
    PortSpec("b", required=False),
    PortSpec("in", required=False, variadic=True),
)


class BaseLayerV2(BaseModel):
    """Abstract base for every v2 library entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group: ClassVar[str] = "Other"
    title: ClassVar[str] = ""
    origin: ClassVar[LayerOrigin] = "torch"

    def input_ports(self) -> tuple[PortSpec, ...]:
        return SINGLE_IN

    def output_ports(self) -> tuple[PortSpec, ...]:
        return SINGLE_OUT

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        raise NotImplementedError

    def family(self) -> Family | None:
        return None


def single_input(inputs: Mapping[str, list[Shape]], port: str = "in") -> Shape:
    """Fetch the sole tensor entering ``port``, raising ``SpecProblem`` otherwise."""
    shapes = inputs.get(port, [])
    if not shapes:
        raise SpecProblem("missing_input", f"port '{port}' is not connected", port=port)
    if len(shapes) > 1:
        raise SpecProblem(
            "too_many_inputs",
            f"port '{port}' takes one input, got {len(shapes)}",
            port=port,
        )
    return shapes[0]


def merge_inputs(inputs: Mapping[str, list[Shape]], what: str) -> list[Shape]:
    """Collect inputs connected to ``a``, ``b``, ... or variadic ``in`` in deterministic order."""
    ordered: list[Shape] = []
    for key in sorted(inputs, key=lambda k: (k == "in", k)):
        ordered.extend(inputs[key])
    if len(ordered) < 2:
        raise SpecProblem(
            "merge_needs_two",
            f"{what} joins two or more inputs, got {len(ordered)}",
        )
    return ordered


def require_float(shape: Shape, what: str, *, port: str | None = None) -> None:
    if shape.kind == "tokens" or shape.dtype == "int":
        raise SpecProblem(
            "tokens_need_embedding",
            f"{what} needs floating-point numbers, got {shape.describe()}: add an embedding first",
            port=port,
        )


def require_kinds(
    shape: Shape,
    allowed: tuple[str, ...],
    what: str,
    hint: str,
    *,
    port: str | None = None,
) -> None:
    if shape.kind not in allowed:
        raise SpecProblem(
            "rank_mismatch",
            f"{what} takes {' or '.join(allowed)} input, got {shape.describe()}: {hint}",
            port=port,
        )


def normalise_axis(axis: int, rank: int, what: str) -> int:
    """Resolve a negative axis against ``rank`` (without the batch axis)."""
    resolved = axis + rank if axis < 0 else axis
    if resolved < 0 or resolved >= rank:
        raise SpecProblem(
            "invalid_axis",
            f"{what}: axis {axis} is out of range for a {rank}-D sample shape",
            field="axis",
        )
    return resolved
