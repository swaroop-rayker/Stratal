"""Library groups 1 & 2: Inputs and outputs (remaining 8) and Dense and embedding (remaining 2)."""

from collections.abc import Mapping
from typing import ClassVar, Literal

from pydantic import Field

from stratal.build.library.base import (
    AppliedV2,
    BaseLayerV2,
    LayerOrigin,
    PortSpec,
    require_float,
    require_kinds,
    single_input,
)
from stratal.build.shapes import Kind, Shape, SpecProblem, shape_for_dims

IO_GROUP = "Inputs and outputs"
DENSE_GROUP = "Dense and embedding"


class DatasetInput(BaseLayerV2):
    """Explicit dataset input passthrough node (shape comes from the bound input slot)."""

    type: Literal["dataset_input"] = "dataset_input"
    group: ClassVar[str] = IO_GROUP
    title: ClassVar[str] = "Dataset input"
    origin: ClassVar[LayerOrigin] = "existing"

    slot: str = Field(default="input", min_length=1, max_length=64, description="Dataset slot.")

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        return AppliedV2({"out": single_input(inputs)}, 0)


class NoiseInput(BaseLayerV2):
    """Standard normal random vector/tensor generator for GANs and diffusion."""

    type: Literal["noise_input"] = "noise_input"
    group: ClassVar[str] = IO_GROUP
    title: ClassVar[str] = "Noise input"
    origin: ClassVar[LayerOrigin] = "torch"

    dims: list[int] = Field(
        default_factory=lambda: [128],
        min_length=1,
        max_length=4,
        description="Per-sample noise tensor shape.",
    )

    def input_ports(self) -> tuple[PortSpec, ...]:
        return (PortSpec("in", required=False),)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        del inputs
        if any(d < 1 for d in self.dims):
            raise SpecProblem("invalid_dims", "noise dims must be >= 1", field="dims")
        return AppliedV2({"out": shape_for_dims(tuple(self.dims))}, 0)


class ConstantTensor(BaseLayerV2):
    """Constant or learned parameter tensor (e.g. ViT [CLS] token or learned queries)."""

    type: Literal["constant_tensor"] = "constant_tensor"
    group: ClassVar[str] = IO_GROUP
    title: ClassVar[str] = "Constant / learned tensor"
    origin: ClassVar[LayerOrigin] = "torch"

    dims: list[int] = Field(
        default_factory=lambda: [1, 256],
        min_length=1,
        max_length=4,
        description="Per-sample shape of the tensor.",
    )
    learnable: bool = Field(
        default=True, description="Trainable parameter if on, fixed buffer off."
    )
    kind: Kind = Field(default="sequence", description="Logical tensor kind.")

    def input_ports(self) -> tuple[PortSpec, ...]:
        return (PortSpec("in", required=False),)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        del inputs
        if any(d < 1 for d in self.dims):
            raise SpecProblem("invalid_dims", "tensor dims must be >= 1", field="dims")
        shape = shape_for_dims(tuple(self.dims))
        elems = shape.elements
        return AppliedV2(
            {"out": shape},
            elems if self.learnable else 0,
            fixed_parameters=0 if self.learnable else elems,
        )


class ClassifyHead(BaseLayerV2):
    """Linear classification head mapping a vector (D) to class logits (num_classes)."""

    type: Literal["classify_head"] = "classify_head"
    group: ClassVar[str] = IO_GROUP
    title: ClassVar[str] = "Classify head"
    origin: ClassVar[LayerOrigin] = "existing"

    num_classes: int = Field(default=10, ge=2, le=100_000, description="Number of classes.")
    bias: bool = Field(default=True, description="Learn an additive bias.")

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Classify head")
        require_kinds(shape, ("vector",), "Classify head", "flatten or pool to a vector first")
        d = shape.dims[0]
        params = d * self.num_classes + (self.num_classes if self.bias else 0)
        return AppliedV2({"out": Shape("vector", (self.num_classes,))}, params)


class RegressHead(BaseLayerV2):
    """Linear regression head mapping a vector (D) to continuous target(s)."""

    type: Literal["regress_head"] = "regress_head"
    group: ClassVar[str] = IO_GROUP
    title: ClassVar[str] = "Regress head"
    origin: ClassVar[LayerOrigin] = "existing"

    out_features: int = Field(default=1, ge=1, le=4096, description="Number of scalar targets.")
    bias: bool = Field(default=True, description="Learn an additive bias.")

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Regress head")
        require_kinds(shape, ("vector",), "Regress head", "flatten or pool to a vector first")
        d = shape.dims[0]
        params = d * self.out_features + (self.out_features if self.bias else 0)
        return AppliedV2({"out": Shape("vector", (self.out_features,))}, params)


class NextTokenHead(BaseLayerV2):
    """Vocabulary projection head over every sequence step: (L, D) -> (L, vocab_size)."""

    type: Literal["next_token_head"] = "next_token_head"
    group: ClassVar[str] = IO_GROUP
    title: ClassVar[str] = "Next-token head"
    origin: ClassVar[LayerOrigin] = "torch"

    vocab_size: int = Field(default=16_000, ge=2, le=262_144, description="Vocabulary size.")
    bias: bool = Field(default=False, description="Learn output bias.")

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Next-token head")
        require_kinds(shape, ("sequence",), "Next-token head", "connect a sequence (L × D)")
        seq_len, d = shape.dims
        params = d * self.vocab_size + (self.vocab_size if self.bias else 0)
        return AppliedV2({"out": Shape("sequence", (seq_len, self.vocab_size))}, params)


class ReconstructionHead(BaseLayerV2):
    """Pass-through output marker for L1/L2 reconstruction losses (autoencoders, VAEs)."""

    type: Literal["reconstruction_head"] = "reconstruction_head"
    group: ClassVar[str] = IO_GROUP
    title: ClassVar[str] = "Reconstruction loss"
    origin: ClassVar[LayerOrigin] = "torch"

    loss: Literal["mse", "l1", "huber"] = Field(default="mse", description="Reconstruction norm.")

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Reconstruction loss")
        return AppliedV2({"out": shape}, 0)


class DenoisingHead(BaseLayerV2):
    """Output marker for epsilon/v diffusion denoising losses."""

    type: Literal["denoising_head"] = "denoising_head"
    group: ClassVar[str] = IO_GROUP
    title: ClassVar[str] = "Denoising loss"
    origin: ClassVar[LayerOrigin] = "torch"

    prediction: Literal["epsilon", "v"] = Field(
        default="epsilon", description="Predict added noise (epsilon) or velocity (v)."
    )

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Denoising loss")
        return AppliedV2({"out": shape}, 0)


class BilinearLayer(BaseLayerV2):
    """Bilinear interaction ``x1^T W x2 + b`` over two vector/sequence inputs (a, b)."""

    type: Literal["bilinear"] = "bilinear"
    group: ClassVar[str] = DENSE_GROUP
    title: ClassVar[str] = "Bilinear"
    origin: ClassVar[LayerOrigin] = "torch"

    out_features: int = Field(default=64, ge=1, le=4096, description="Output features.")
    bias: bool = Field(default=True, description="Learn an additive bias.")

    def input_ports(self) -> tuple[PortSpec, ...]:
        return (PortSpec("a"), PortSpec("b"))

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        a = single_input(inputs, "a")
        b = single_input(inputs, "b")
        require_float(a, "Bilinear a", port="a")
        require_float(b, "Bilinear b", port="b")
        require_kinds(a, ("vector", "sequence"), "Bilinear a", "needs vector or sequence", port="a")
        require_kinds(b, ("vector", "sequence"), "Bilinear b", "needs vector or sequence", port="b")
        if a.dims[:-1] != b.dims[:-1]:
            raise SpecProblem(
                "shape_mismatch",
                f"Bilinear leading dims differ: {a.describe()} vs {b.describe()}",
            )
        d1, d2 = a.dims[-1], b.dims[-1]
        params = self.out_features * d1 * d2 + (self.out_features if self.bias else 0)
        return AppliedV2({"out": Shape(a.kind, (*a.dims[:-1], self.out_features))}, params)


class LowRankLinear(BaseLayerV2):
    """Factored low-rank linear map ``(D -> r) -> (r -> out_features)``."""

    type: Literal["low_rank_linear"] = "low_rank_linear"
    group: ClassVar[str] = DENSE_GROUP
    title: ClassVar[str] = "Low-rank linear"
    origin: ClassVar[LayerOrigin] = "torch"

    out_features: int = Field(default=128, ge=1, le=65_536, description="Output features.")
    rank: int = Field(default=16, ge=1, le=2048, description="Bottleneck rank.")
    bias: bool = Field(default=True, description="Bias on the outer projection.")

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Low-rank linear")
        require_kinds(shape, ("vector", "sequence"), "Low-rank linear", "flatten or pool first")
        d = shape.dims[-1]
        params = (
            d * self.rank + self.rank * self.out_features + (self.out_features if self.bias else 0)
        )
        return AppliedV2({"out": Shape(shape.kind, (*shape.dims[:-1], self.out_features))}, params)


IO_DENSE_LAYER_TYPES: tuple[type[BaseLayerV2], ...] = (
    DatasetInput,
    NoiseInput,
    ConstantTensor,
    ClassifyHead,
    RegressHead,
    NextTokenHead,
    ReconstructionHead,
    DenoisingHead,
    BilinearLayer,
    LowRankLinear,
)
