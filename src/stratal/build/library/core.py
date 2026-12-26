"""Core v2 library entries: v1 layers adapted to named ports plus Part 1 multi-port essentials.

Wraps the 21 non-merge v1 layers from :mod:`stratal.build.layers` without modifying
them, and adds the Part 1 layers needed for multi-input / multi-output graphs and
mockup frame A/E: ``cross_attention``, ``patchify``, ``pool_tokens``,
``learned_positions``, ``contrastive_head``, ``tied_linear``, and ``split``.
Part 2 fills out the remaining groups to all 112 active library entries.
"""

from collections.abc import Mapping
from typing import Any, ClassVar, Literal

from pydantic import Field

from stratal.build import layers as L1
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
from stratal.data.dataset_types import Family


def _adapt_v1(
    v1_cls: type[L1._Layer],  # pyright: ignore[reportPrivateUsage]
    *,
    group: str,
    title: str,
    origin: LayerOrigin = "existing",
) -> type[BaseLayerV2]:
    """Build a ``BaseLayerV2`` subclass mirroring every field and rule of a v1 layer."""
    namespace: dict[str, Any] = {
        "__annotations__": {},
        "group": group,
        "title": title,
        "origin": origin,
    }
    for name, field_info in v1_cls.model_fields.items():
        namespace["__annotations__"][name] = field_info.annotation
        namespace[name] = field_info

    def apply_ports(self: BaseLayerV2, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        v1 = v1_cls.model_validate(self.model_dump())
        applied = v1.apply([shape])
        return AppliedV2({"out": applied.shape}, applied.parameters)

    def family(self: BaseLayerV2) -> Family | None:
        v1 = v1_cls.model_validate(self.model_dump())
        return v1.family()

    namespace["apply_ports"] = apply_ports
    namespace["family"] = family
    return type(f"{v1_cls.__name__}V2", (BaseLayerV2,), namespace)


# ---- Adapted v1 layers (existing BUILD-1.1 set)
LinearV2 = _adapt_v1(L1.Linear, group="Dense and embedding", title="Linear")
EmbeddingV2 = _adapt_v1(L1.Embedding, group="Dense and embedding", title="Embedding")
Conv2dV2 = _adapt_v1(L1.Conv2d, group="Convolution and pooling", title="Conv2d")
MaxPool2dV2 = _adapt_v1(L1.MaxPool2d, group="Convolution and pooling", title="MaxPool")
AvgPool2dV2 = _adapt_v1(L1.AvgPool2d, group="Convolution and pooling", title="AvgPool")
GlobalAvgPoolV2 = _adapt_v1(
    L1.GlobalAvgPool, group="Convolution and pooling", title="Global avg pool"
)
BatchNormV2 = _adapt_v1(L1.BatchNorm, group="Normalisation", title="BatchNorm")
LayerNormV2 = _adapt_v1(L1.LayerNorm, group="Normalisation", title="LayerNorm")
DropoutV2 = _adapt_v1(L1.Dropout, group="Regularisation", title="Dropout")
FlattenV2 = _adapt_v1(L1.Flatten, group="Transformations", title="Flatten")
RNNV2 = _adapt_v1(L1.RNN, group="Recurrent and state", title="RNN")
LSTMV2 = _adapt_v1(L1.LSTM, group="Recurrent and state", title="LSTM (own cell)")
GRUV2 = _adapt_v1(L1.GRU, group="Recurrent and state", title="GRU")
AttentionV2 = _adapt_v1(L1.Attention, group="Attention and positions", title="Self-attention")
PositionalEncodingV2 = _adapt_v1(
    L1.PositionalEncoding, group="Attention and positions", title="Sinusoidal"
)
ReLUV2 = _adapt_v1(L1.ReLU, group="Activations", title="ReLU")
LeakyReLUV2 = _adapt_v1(L1.LeakyReLU, group="Activations", title="LeakyReLU")
GELUV2 = _adapt_v1(L1.GELU, group="Activations", title="GELU")
TanhV2 = _adapt_v1(L1.Tanh, group="Activations", title="Tanh")
SigmoidV2 = _adapt_v1(L1.Sigmoid, group="Activations", title="Sigmoid")
SoftmaxV2 = _adapt_v1(L1.Softmax, group="Activations", title="Softmax")


# ---- Part 1 multi-port & frame A/E layers


class CrossAttentionV2(BaseLayerV2):
    """Multi-head cross-attention with named ``q`` and ``kv`` ports (BUILD-2.5, BUILD-2.8)."""

    type: Literal["cross_attention"] = "cross_attention"
    group: ClassVar[str] = "Attention and positions"
    title: ClassVar[str] = "Cross-attention"
    origin: ClassVar[LayerOrigin] = "existing"

    num_heads: int = Field(default=4, ge=1, le=128, description="Query attention heads.")
    kv_heads: int | None = Field(
        default=None,
        ge=1,
        le=128,
        description="Key/value heads; empty uses num_heads (GQA when fewer).",
    )
    kv_width: int | None = Field(
        default=None,
        ge=1,
        le=16_384,
        description="Expected kv feature width; empty infers from the kv port.",
    )
    norm: Literal["none", "pre_layer", "pre_rms"] = Field(
        default="none",
        description="Optional pre-normalisation applied to q and kv.",
    )
    bias: bool = Field(default=True, description="Learn projection biases.")
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0, description="Attention dropout.")

    def input_ports(self) -> tuple[PortSpec, ...]:
        return (
            PortSpec("q", description="Query sequence (Lq × Dq)."),
            PortSpec("kv", description="Key/value sequence (Lkv × Dkv)."),
        )

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        q = single_input(inputs, "q")
        kv = single_input(inputs, "kv")
        require_float(q, "Cross-attention q", port="q")
        require_float(kv, "Cross-attention kv", port="kv")
        require_kinds(q, ("sequence",), "Cross-attention q", "connect a sequence", port="q")
        require_kinds(kv, ("sequence",), "Cross-attention kv", "connect a sequence", port="kv")
        dq, dkv = q.dims[1], kv.dims[1]
        if dq % self.num_heads:
            raise SpecProblem(
                "heads_do_not_divide",
                f"q width {dq} does not divide by {self.num_heads} heads",
                port="q",
                field="num_heads",
            )
        kvh = self.kv_heads if self.kv_heads is not None else self.num_heads
        if self.num_heads % kvh:
            raise SpecProblem(
                "kv_heads_do_not_divide",
                f"{self.num_heads} heads do not divide by {kvh} key/value heads",
                field="kv_heads",
            )
        if self.kv_width is not None and self.kv_width != dkv:
            raise SpecProblem(
                "shape_mismatch",
                f"kv is {kv.dims[0]} × {dkv}, but kv_width is {self.kv_width}",
                port="kv",
                field="kv_width",
                fixes=(
                    {
                        "kind": "insert_linear",
                        "label": f"Insert Linear {dkv} → {self.kv_width}",
                        "params": {"out_features": self.kv_width, "port": "kv"},
                    },
                    {
                        "kind": "set_field",
                        "label": f"Set kv_width = {dkv}",
                        "params": {"field": "kv_width", "value": dkv},
                    },
                ),
            )
        hd = dq // self.num_heads
        kv_proj_out = kvh * hd
        b = 1 if self.bias else 0
        # Q: dq -> dq, K/V: dkv -> kv_proj_out each, O: dq -> dq
        params = (dq * dq + b * dq) + 2 * (dkv * kv_proj_out + b * kv_proj_out) + (dq * dq + b * dq)
        if self.norm == "pre_layer":
            params += 2 * dq + 2 * dkv
        elif self.norm == "pre_rms":
            params += dq + dkv
        return AppliedV2({"out": q}, params)

    def family(self) -> Family | None:
        return "transformer"


class Patchify(BaseLayerV2):
    """Split an image (C, H, W) into a sequence of patch embeddings (N, out_channels)."""

    type: Literal["patchify"] = "patchify"
    group: ClassVar[str] = "Convolution and pooling"
    title: ClassVar[str] = "Patchify"
    origin: ClassVar[LayerOrigin] = "torch"

    patch_size: int = Field(default=8, ge=1, le=64, description="Square patch side, in pixels.")
    out_channels: int = Field(default=256, ge=1, le=4096, description="Embedding width per patch.")
    bias: bool = Field(default=True, description="Learn a bias per output channel.")

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Patchify")
        require_kinds(shape, ("image",), "Patchify", "connect an image (C × H × W)")
        c, h, w = shape.dims
        if h % self.patch_size or w % self.patch_size:
            raise SpecProblem(
                "patch_does_not_divide",
                f"a {self.patch_size}-pixel patch does not divide {h}×{w}",
                field="patch_size",
            )
        n_patches = (h // self.patch_size) * (w // self.patch_size)
        params = c * self.out_channels * self.patch_size * self.patch_size + (
            self.out_channels if self.bias else 0
        )
        return AppliedV2({"out": Shape("sequence", (n_patches, self.out_channels))}, params)

    def family(self) -> Family | None:
        return "transformer"


class LearnedPositions(BaseLayerV2):
    """Add a learned position table (L × D) to a sequence."""

    type: Literal["learned_positions"] = "learned_positions"
    group: ClassVar[str] = "Attention and positions"
    title: ClassVar[str] = "Learned positions"
    origin: ClassVar[LayerOrigin] = "existing"

    max_len: int | None = Field(
        default=None,
        ge=1,
        le=32_768,
        description="Table length; empty matches the incoming sequence length.",
    )

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Learned positions")
        require_kinds(shape, ("sequence",), "Learned positions", "embed tokens or patchify first")
        seq_len, width = shape.dims
        table_len = self.max_len if self.max_len is not None else seq_len
        if seq_len > table_len:
            raise SpecProblem(
                "sequence_too_long",
                f"sequence length {seq_len} exceeds max_len {table_len}",
                field="max_len",
            )
        return AppliedV2({"out": shape}, table_len * width)

    def family(self) -> Family | None:
        return "transformer"


class PoolTokens(BaseLayerV2):
    """Reduce a sequence (L, D) to a vector (D) via mean, CLS (first), last, or max."""

    type: Literal["pool_tokens"] = "pool_tokens"
    group: ClassVar[str] = "Transformations"
    title: ClassVar[str] = "Pool tokens"
    origin: ClassVar[LayerOrigin] = "torch"

    mode: Literal["mean", "cls", "last", "max"] = Field(
        default="mean",
        description="Which token or summary to keep.",
    )

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Pool tokens")
        require_kinds(shape, ("sequence",), "Pool tokens", "connect a sequence")
        return AppliedV2({"out": Shape("vector", (shape.dims[1],))}, 0)


class ContrastiveHead(BaseLayerV2):
    """Symmetric CLIP-style cosine similarity matrix with learned log-temperature."""

    type: Literal["contrastive_head"] = "contrastive_head"
    group: ClassVar[str] = "Inputs and outputs"
    title: ClassVar[str] = "Contrastive loss"
    origin: ClassVar[LayerOrigin] = "torch"

    init_temperature: float = Field(
        default=0.07, gt=0.0, le=10.0, description="Initial temperature for logit scaling."
    )
    learnable: bool = Field(default=True, description="Learn the log-temperature scale.")

    def input_ports(self) -> tuple[PortSpec, ...]:
        return (
            PortSpec("image", description="First modality vector (D)."),
            PortSpec("text", description="Second modality vector (D)."),
        )

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        img = single_input(inputs, "image")
        txt = single_input(inputs, "text")
        require_float(img, "Contrastive image", port="image")
        require_float(txt, "Contrastive text", port="text")
        require_kinds(img, ("vector",), "Contrastive image", "pool to a vector first", port="image")
        require_kinds(txt, ("vector",), "Contrastive text", "pool to a vector first", port="text")
        if img.dims[0] != txt.dims[0]:
            raise SpecProblem(
                "shape_mismatch",
                f"image vector ({img.dims[0]}) and text vector ({txt.dims[0]}) "
                "must have equal width",
                port="text",
                fixes=(
                    {
                        "kind": "insert_linear",
                        "label": f"Insert Linear {txt.dims[0]} → {img.dims[0]}",
                        "params": {"out_features": img.dims[0], "port": "text"},
                    },
                ),
            )
        return AppliedV2({"out": Shape("vector", (1,))}, 1 if self.learnable else 0)


class TiedLinear(BaseLayerV2):
    """Linear projection intended to share weights with another node (e.g., an embedding)."""

    type: Literal["tied_linear"] = "tied_linear"
    group: ClassVar[str] = "Dense and embedding"
    title: ClassVar[str] = "Tied linear"
    origin: ClassVar[LayerOrigin] = "torch"

    out_features: int = Field(default=128, ge=1, le=262_144, description="Output features.")
    bias: bool = Field(default=False, description="Optional untied additive bias.")

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Tied linear")
        require_kinds(shape, ("vector", "sequence"), "Tied linear", "flatten or pool first")
        width = shape.dims[-1]
        out = Shape(shape.kind, (*shape.dims[:-1], self.out_features))
        params = width * self.out_features + (self.out_features if self.bias else 0)
        return AppliedV2({"out": out}, params)


class Split(BaseLayerV2):
    """Split one tensor along ``axis`` into named output ports ``out_0``, ``out_1``, ..."""

    type: Literal["split"] = "split"
    group: ClassVar[str] = "Transformations"
    title: ClassVar[str] = "Split"
    origin: ClassVar[LayerOrigin] = "torch"

    sizes: list[int] = Field(
        default_factory=lambda: [16, 16],
        min_length=2,
        max_length=16,
        description="Size of each split piece along axis; must sum to that axis.",
    )
    axis: int = Field(default=-1, ge=-4, le=4, description="Sample axis to split along.")

    def output_ports(self) -> tuple[PortSpec, ...]:
        return tuple(PortSpec(f"out_{i}") for i in range(len(self.sizes)))

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Split")
        if any(s < 1 for s in self.sizes):
            raise SpecProblem("invalid_sizes", "split sizes must all be at least 1", field="sizes")
        ax = normalise_axis(self.axis, shape.rank, "Split")
        if sum(self.sizes) != shape.dims[ax]:
            raise SpecProblem(
                "shape_mismatch",
                f"split sizes {self.sizes} sum to {sum(self.sizes)}, "
                f"but axis {self.axis} has size {shape.dims[ax]}",
                field="sizes",
            )
        outputs: dict[str, Shape] = {}
        for i, sz in enumerate(self.sizes):
            dims = list(shape.dims)
            dims[ax] = sz
            outputs[f"out_{i}"] = (
                Shape(shape.kind, tuple(dims))
                if shape.kind != "tokens"
                else shape_for_dims(tuple(dims))
            )
        return AppliedV2(outputs, 0)


CORE_LAYER_TYPES: tuple[type[BaseLayerV2], ...] = (
    LinearV2,
    EmbeddingV2,
    Conv2dV2,
    MaxPool2dV2,
    AvgPool2dV2,
    GlobalAvgPoolV2,
    BatchNormV2,
    LayerNormV2,
    DropoutV2,
    FlattenV2,
    RNNV2,
    LSTMV2,
    GRUV2,
    AttentionV2,
    PositionalEncodingV2,
    ReLUV2,
    LeakyReLUV2,
    GELUV2,
    TanhV2,
    SigmoidV2,
    SoftmaxV2,
    CrossAttentionV2,
    Patchify,
    LearnedPositions,
    PoolTokens,
    ContrastiveHead,
    TiedLinear,
    Split,
)
