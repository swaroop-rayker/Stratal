"""Library group 8: remaining 13 Transformations entries (17 active total)."""

import math
from collections.abc import Mapping
from typing import ClassVar, Literal

from pydantic import Field

from stratal.build.library.base import (
    AppliedV2,
    BaseLayerV2,
    LayerOrigin,
    PortSpec,
    normalise_axis,
    require_float,
    require_kinds,
    single_input,
)
from stratal.build.shapes import Shape, SpecProblem, shape_for_dims

GROUP = "Transformations"


class ReshapeLayer(BaseLayerV2):
    """Reshape sample dimensions preserving element count (-1 infers one axis)."""

    type: Literal["reshape"] = "reshape"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Reshape"
    origin: ClassVar[LayerOrigin] = "torch"

    dims: list[int] = Field(default_factory=lambda: [-1], min_length=1, max_length=5)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Reshape")
        neg = [i for i, d in enumerate(self.dims) if d == -1]
        if len(neg) > 1 or any(d == 0 or d < -1 for d in self.dims):
            raise SpecProblem("invalid_dims", f"invalid reshape dims {self.dims}", field="dims")
        resolved = list(self.dims)
        if neg:
            known = math.prod(d for d in self.dims if d > 0)
            if shape.elements % known != 0:
                raise SpecProblem(
                    "shape_mismatch",
                    f"{shape.elements} elements cannot reshape into {self.dims}",
                    field="dims",
                )
            resolved[neg[0]] = shape.elements // known
        elif math.prod(resolved) != shape.elements:
            raise SpecProblem(
                "shape_mismatch",
                f"reshape product {math.prod(resolved)} != input elements {shape.elements}",
                field="dims",
            )
        return AppliedV2({"out": shape_for_dims(tuple(resolved))}, 0)


class UnflattenLayer(BaseLayerV2):
    """Expand one sample axis into multiple dimensions."""

    type: Literal["unflatten"] = "unflatten"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Unflatten"
    origin: ClassVar[LayerOrigin] = "torch"

    axis: int = Field(default=0, ge=-4, le=4)
    sizes: list[int] = Field(default_factory=lambda: [4, 4], min_length=2, max_length=4)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Unflatten")
        ax = normalise_axis(self.axis, shape.rank, "Unflatten")
        if any(s < 1 for s in self.sizes) or math.prod(self.sizes) != shape.dims[ax]:
            raise SpecProblem(
                "shape_mismatch",
                f"sizes {self.sizes} product must equal axis size {shape.dims[ax]}",
                field="sizes",
            )
        new_dims = (*shape.dims[:ax], *self.sizes, *shape.dims[ax + 1 :])
        return AppliedV2({"out": shape_for_dims(new_dims)}, 0)


class PermuteLayer(BaseLayerV2):
    """Reorder sample axes according to ``order`` (0-indexed without batch)."""

    type: Literal["permute"] = "permute"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Permute"
    origin: ClassVar[LayerOrigin] = "torch"

    order: list[int] = Field(default_factory=lambda: [1, 0], min_length=2, max_length=5)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Permute")
        if sorted(self.order) != list(range(shape.rank)):
            raise SpecProblem(
                "invalid_axis",
                f"permute order {self.order} must be a permutation of 0..{shape.rank - 1}",
                field="order",
            )
        dims = tuple(shape.dims[i] for i in self.order)
        return AppliedV2({"out": shape_for_dims(dims)}, 0)


class TransposeLayer(BaseLayerV2):
    """Swap two sample axes ``dim0`` and ``dim1``."""

    type: Literal["transpose"] = "transpose"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Transpose"
    origin: ClassVar[LayerOrigin] = "torch"

    dim0: int = Field(default=0, ge=-4, le=4)
    dim1: int = Field(default=1, ge=-4, le=4)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Transpose")
        a = normalise_axis(self.dim0, shape.rank, "Transpose")
        b = normalise_axis(self.dim1, shape.rank, "Transpose")
        dims = list(shape.dims)
        dims[a], dims[b] = dims[b], dims[a]
        return AppliedV2({"out": shape_for_dims(tuple(dims))}, 0)


class ChunkLayer(BaseLayerV2):
    """Split a tensor into ``chunks`` equal pieces along ``axis``."""

    type: Literal["chunk"] = "chunk"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Chunk"
    origin: ClassVar[LayerOrigin] = "torch"

    chunks: int = Field(default=2, ge=2, le=16)
    axis: int = Field(default=-1, ge=-4, le=4)

    def output_ports(self) -> tuple[PortSpec, ...]:
        return tuple(PortSpec(f"out_{i}") for i in range(self.chunks))

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Chunk")
        ax = normalise_axis(self.axis, shape.rank, "Chunk")
        if shape.dims[ax] % self.chunks != 0:
            raise SpecProblem(
                "shape_mismatch",
                f"axis size {shape.dims[ax]} does not divide into {self.chunks} equal chunks",
                field="chunks",
            )
        piece = shape.dims[ax] // self.chunks
        dims = list(shape.dims)
        dims[ax] = piece
        out_shape = shape_for_dims(tuple(dims))
        return AppliedV2({f"out_{i}": out_shape for i in range(self.chunks)}, 0)


class SliceLayer(BaseLayerV2):
    """Slice a contiguous range ``[start:end]`` along one sample axis."""

    type: Literal["slice"] = "slice"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Slice"
    origin: ClassVar[LayerOrigin] = "torch"

    axis: int = Field(default=0, ge=-4, le=4)
    start: int = Field(default=0, ge=0)
    end: int | None = Field(default=None, ge=1)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Slice")
        ax = normalise_axis(self.axis, shape.rank, "Slice")
        stop = shape.dims[ax] if self.end is None else min(self.end, shape.dims[ax])
        length = stop - self.start
        if length < 1:
            raise SpecProblem("invalid_slice", f"empty slice [{self.start}:{stop}]", field="start")
        dims = list(shape.dims)
        dims[ax] = length
        return AppliedV2({"out": shape_for_dims(tuple(dims))}, 0)


class GatherTokensLayer(BaseLayerV2):
    """Gather fixed token indices along a sequence (e.g. [0] for CLS or selected positions)."""

    type: Literal["gather_tokens"] = "gather_tokens"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Gather tokens"
    origin: ClassVar[LayerOrigin] = "torch"

    indices: list[int] = Field(default_factory=lambda: [0], min_length=1, max_length=256)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Gather tokens")
        require_kinds(shape, ("sequence",), "Gather tokens", "connect a sequence")
        seq_len, width = shape.dims
        for idx in self.indices:
            if idx < -seq_len or idx >= seq_len:
                raise SpecProblem(
                    "index_out_of_range",
                    f"token index {idx} out of range for length {seq_len}",
                    field="indices",
                )
        return AppliedV2({"out": Shape("sequence", (len(self.indices), width))}, 0)


class PadLayer(BaseLayerV2):
    """Zero-pad left and right along a chosen sample axis."""

    type: Literal["pad"] = "pad"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Pad"
    origin: ClassVar[LayerOrigin] = "torch"

    axis: int = Field(default=-1, ge=-4, le=4)
    left: int = Field(default=0, ge=0, le=256)
    right: int = Field(default=1, ge=0, le=256)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Pad")
        ax = normalise_axis(self.axis, shape.rank, "Pad")
        dims = list(shape.dims)
        dims[ax] += self.left + self.right
        return AppliedV2({"out": shape_for_dims(tuple(dims))}, 0)


class CropLayer(BaseLayerV2):
    """Centre-crop an image (C, H, W) to (C, height, width)."""

    type: Literal["crop"] = "crop"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Crop"
    origin: ClassVar[LayerOrigin] = "torch"

    height: int = Field(default=32, ge=1, le=2048)
    width: int = Field(default=32, ge=1, le=2048)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Crop")
        require_kinds(shape, ("image",), "Crop", "needs (C, H, W)")
        c, h, w = shape.dims
        if self.height > h or self.width > w:
            raise SpecProblem(
                "shape_mismatch", f"crop {self.height}×{self.width} exceeds image {h}×{w}"
            )
        return AppliedV2({"out": Shape("image", (c, self.height, self.width))}, 0)


class SqueezeUnsqueezeLayer(BaseLayerV2):
    """Insert a size-1 axis (``unsqueeze``) or remove a size-1 axis (``squeeze``)."""

    type: Literal["squeeze_unsqueeze"] = "squeeze_unsqueeze"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Squeeze / unsqueeze"
    origin: ClassVar[LayerOrigin] = "torch"

    op: Literal["squeeze", "unsqueeze"] = Field(default="unsqueeze")
    axis: int = Field(default=0, ge=-4, le=4)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Squeeze / unsqueeze")
        if self.op == "unsqueeze":
            ax = normalise_axis(self.axis, shape.rank + 1, "Unsqueeze")
            dims = (*shape.dims[:ax], 1, *shape.dims[ax:])
            return AppliedV2({"out": shape_for_dims(dims)}, 0)
        if shape.rank < 2:
            raise SpecProblem("rank_mismatch", "cannot squeeze a 1-D vector")
        ax = normalise_axis(self.axis, shape.rank, "Squeeze")
        if shape.dims[ax] != 1:
            raise SpecProblem(
                "shape_mismatch",
                f"cannot squeeze axis {self.axis} with size {shape.dims[ax]} != 1",
                field="axis",
            )
        dims = (*shape.dims[:ax], *shape.dims[ax + 1 :])
        return AppliedV2({"out": shape_for_dims(dims)}, 0)


class RepeatExpandLayer(BaseLayerV2):
    """Repeat a sample axis by an integer factor."""

    type: Literal["repeat_expand"] = "repeat_expand"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Repeat / expand"
    origin: ClassVar[LayerOrigin] = "torch"

    axis: int = Field(default=0, ge=-4, le=4)
    times: int = Field(default=2, ge=1, le=65_536)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Repeat / expand")
        ax = normalise_axis(self.axis, shape.rank, "Repeat / expand")
        dims = list(shape.dims)
        dims[ax] *= self.times
        return AppliedV2({"out": shape_for_dims(tuple(dims))}, 0)


class ScaleLayer(BaseLayerV2):
    """Multiply by a constant or learnable scalar factor (e.g. ``1/sqrt(d)`` or LayerScale)."""

    type: Literal["scale"] = "scale"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Scale"
    origin: ClassVar[LayerOrigin] = "torch"

    factor: float = Field(default=1.0, ge=-1000.0, le=1000.0)
    learnable: bool = Field(default=False)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Scale")
        return AppliedV2({"out": shape}, 1 if self.learnable else 0)


class CastPrecisionLayer(BaseLayerV2):
    """Cast activations to fp32, fp16 or bf16."""

    type: Literal["cast_precision"] = "cast_precision"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Cast precision"
    origin: ClassVar[LayerOrigin] = "torch"

    dtype: Literal["fp32", "fp16", "bf16"] = Field(default="fp32")

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Cast precision")
        return AppliedV2({"out": shape}, 0)


TRANSFORM_LAYER_TYPES: tuple[type[BaseLayerV2], ...] = (
    ReshapeLayer,
    UnflattenLayer,
    PermuteLayer,
    TransposeLayer,
    ChunkLayer,
    SliceLayer,
    GatherTokensLayer,
    PadLayer,
    CropLayer,
    SqueezeUnsqueezeLayer,
    RepeatExpandLayer,
    ScaleLayer,
    CastPrecisionLayer,
)
