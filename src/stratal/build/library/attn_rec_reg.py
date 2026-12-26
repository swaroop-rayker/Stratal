"""Library groups 6, 7 & 10: Attention/positions, Recurrent and Regularisation."""

import math
from collections.abc import Mapping
from typing import ClassVar, Literal

from pydantic import Field

from stratal.build.library.base import (
    AppliedV2,
    BaseLayerV2,
    LayerOrigin,
    require_float,
    require_kinds,
    single_input,
)
from stratal.build.shapes import Shape, SpecProblem
from stratal.data.dataset_types import Family

ATTN_GROUP = "Attention and positions"
REC_GROUP = "Recurrent and state"
REG_GROUP = "Regularisation"


class CausalAttentionLayer(BaseLayerV2):
    """Causal multi-head self-attention (shorthand for Self-attention with causal=True)."""

    type: Literal["causal_attention"] = "causal_attention"
    group: ClassVar[str] = ATTN_GROUP
    title: ClassVar[str] = "Causal attention"
    origin: ClassVar[LayerOrigin] = "existing"

    num_heads: int = Field(default=4, ge=1, le=128)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    bias: bool = Field(default=True)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Causal attention")
        require_kinds(shape, ("sequence",), "Causal attention", "embed tokens first")
        d = shape.dims[1]
        if d % self.num_heads != 0:
            raise SpecProblem(
                "heads_do_not_divide",
                f"{d} features do not divide by {self.num_heads} heads",
                field="num_heads",
            )
        params = 4 * d * d + (4 * d if self.bias else 0)
        return AppliedV2({"out": shape}, params)

    def family(self) -> Family | None:
        return "transformer"


class GQALayer(BaseLayerV2):
    """Grouped-query / multi-query attention with optional qk-norm & RoPE (owner unit)."""

    type: Literal["gqa"] = "gqa"
    group: ClassVar[str] = ATTN_GROUP
    title: ClassVar[str] = "Grouped-query attention"
    origin: ClassVar[LayerOrigin] = "scratch"

    num_heads: int = Field(default=8, ge=1, le=128)
    kv_heads: int = Field(default=2, ge=1, le=128)
    head_dim: int = Field(default=0, ge=0, le=512, description="0 takes width ÷ num_heads.")
    bias: bool = Field(default=False)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    causal: bool = Field(default=True)
    qk_norm: bool = Field(default=False)
    use_rope: bool = Field(default=True)
    rope_theta: float = Field(default=10_000.0, gt=1.0, le=1e8)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Grouped-query attention")
        require_kinds(shape, ("sequence",), "Grouped-query attention", "connect a sequence")
        d = shape.dims[1]
        if self.head_dim == 0 and d % self.num_heads != 0:
            raise SpecProblem(
                "heads_do_not_divide",
                f"width {d} does not divide by {self.num_heads} heads",
                field="num_heads",
            )
        if self.num_heads % self.kv_heads != 0:
            raise SpecProblem(
                "kv_heads_do_not_divide",
                f"{self.num_heads} heads do not divide into {self.kv_heads} key/value groups",
                field="kv_heads",
            )
        hd = self.head_dim if self.head_dim > 0 else d // self.num_heads
        if self.use_rope and hd % 2 != 0:
            raise SpecProblem(
                "odd_head_dim", f"RoPE needs even head_dim, got {hd}", field="head_dim"
            )
        q_dim = self.num_heads * hd
        kv_dim = self.kv_heads * hd
        b = 1 if self.bias else 0
        params = (
            (d * q_dim + b * q_dim)
            + 2 * (d * kv_dim + b * kv_dim)
            + (q_dim * d + b * d)
            + (2 * hd if self.qk_norm else 0)
        )
        return AppliedV2({"out": shape}, params)

    def family(self) -> Family | None:
        return "transformer"


class WindowAttentionLayer(BaseLayerV2):
    """Non-overlapping 2-D local window self-attention (owner unit)."""

    type: Literal["window_attention"] = "window_attention"
    group: ClassVar[str] = ATTN_GROUP
    title: ClassVar[str] = "Window attention"
    origin: ClassVar[LayerOrigin] = "scratch"

    num_heads: int = Field(default=4, ge=1, le=64)
    window_size: int = Field(default=4, ge=1, le=32)
    bias: bool = Field(default=True)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Window attention")
        require_kinds(
            shape, ("image", "sequence"), "Window attention", "needs image or square sequence"
        )
        if shape.kind == "image":
            c, h, w = shape.dims
            if h % self.window_size or w % self.window_size:
                raise SpecProblem(
                    "shape_mismatch",
                    f"grid {h}×{w} does not divide by window_size {self.window_size}",
                    field="window_size",
                )
            d = c
        else:
            length, d = shape.dims
            side = math.isqrt(length)
            if side * side != length or side % self.window_size:
                raise SpecProblem(
                    "shape_mismatch",
                    f"sequence length {length} must be a square divisible by {self.window_size}²",
                    field="window_size",
                )
        if d % self.num_heads != 0:
            raise SpecProblem(
                "heads_do_not_divide", f"width {d} does not divide by {self.num_heads} heads"
            )
        params = 4 * d * d + (4 * d if self.bias else 0)
        return AppliedV2({"out": shape}, params)

    def family(self) -> Family | None:
        return "transformer"


class LinearAttentionLayer(BaseLayerV2):
    """O(L) kernelised linear self-attention (owner unit)."""

    type: Literal["linear_attention"] = "linear_attention"
    group: ClassVar[str] = ATTN_GROUP
    title: ClassVar[str] = "Linear attention"
    origin: ClassVar[LayerOrigin] = "scratch"

    num_heads: int = Field(default=4, ge=1, le=64)
    bias: bool = Field(default=True)
    eps: float = Field(default=1e-6, gt=0.0, lt=1.0)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Linear attention")
        require_kinds(shape, ("sequence",), "Linear attention", "connect a sequence")
        d = shape.dims[1]
        if d % self.num_heads != 0:
            raise SpecProblem(
                "heads_do_not_divide",
                f"width {d} does not divide by {self.num_heads} heads",
                field="num_heads",
            )
        params = 4 * d * d + (4 * d if self.bias else 0)
        return AppliedV2({"out": shape}, params)

    def family(self) -> Family | None:
        return "transformer"


class RoPELayer(BaseLayerV2):
    """Rotary position embedding applied to a sequence (owner unit, 0 parameters)."""

    type: Literal["rope"] = "rope"
    group: ClassVar[str] = ATTN_GROUP
    title: ClassVar[str] = "RoPE"
    origin: ClassVar[LayerOrigin] = "scratch"

    theta: float = Field(default=10_000.0, gt=1.0, le=1e8)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "RoPE")
        require_kinds(shape, ("sequence",), "RoPE", "connect a sequence")
        if shape.dims[1] % 2 != 0:
            raise SpecProblem("odd_model_dim", f"RoPE needs even width, got {shape.dims[1]}")
        return AppliedV2({"out": shape}, 0)

    def family(self) -> Family | None:
        return "transformer"


class ALiBiLayer(BaseLayerV2):
    """Attention with Linear Biases positional node (owner unit, 0 parameters)."""

    type: Literal["alibi"] = "alibi"
    group: ClassVar[str] = ATTN_GROUP
    title: ClassVar[str] = "ALiBi"
    origin: ClassVar[LayerOrigin] = "scratch"

    num_heads: int = Field(default=4, ge=1, le=128)
    causal: bool = Field(default=True)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "ALiBi")
        require_kinds(shape, ("sequence",), "ALiBi", "connect a sequence")
        return AppliedV2({"out": shape}, 0)

    def family(self) -> Family | None:
        return "transformer"


class Positions2D(BaseLayerV2):
    """Fixed 2-D sin/cos positional embeddings for patch sequences (DiT/ViT)."""

    type: Literal["positions_2d"] = "positions_2d"
    group: ClassVar[str] = ATTN_GROUP
    title: ClassVar[str] = "2-D positions"
    origin: ClassVar[LayerOrigin] = "torch"

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "2-D positions")
        require_kinds(shape, ("sequence",), "2-D positions", "connect a patch sequence")
        n, d = shape.dims
        side = math.isqrt(n)
        if side * side != n:
            raise SpecProblem("shape_mismatch", f"2-D positions need square token count, got {n}")
        if d % 4 != 0:
            raise SpecProblem("shape_mismatch", f"2-D sin/cos needs width divisible by 4, got {d}")
        return AppliedV2({"out": shape}, 0, fixed_parameters=n * d)

    def family(self) -> Family | None:
        return "transformer"


# ---------------------------------------------------------------------------- Recurrent


class BidirectionalLayer(BaseLayerV2):
    """Bidirectional recurrent wrapper (GRU/LSTM/RNN reading forward & backward)."""

    type: Literal["bidirectional"] = "bidirectional"
    group: ClassVar[str] = REC_GROUP
    title: ClassVar[str] = "Bidirectional (wrapper)"
    origin: ClassVar[LayerOrigin] = "torch"

    cell: Literal["lstm", "gru", "rnn"] = Field(default="gru")
    hidden_size: int = Field(default=64, ge=1, le=4096)
    output: Literal["sequence", "last"] = Field(default="sequence")

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Bidirectional")
        require_kinds(shape, ("sequence",), "Bidirectional", "connect a sequence")
        gates = {"rnn": 1, "gru": 3, "lstm": 4}[self.cell]
        seq_len, width = shape.dims
        h = self.hidden_size
        params = 2 * gates * (h * width + h * h + 2 * h)
        out = (
            Shape("sequence", (seq_len, 2 * h))
            if self.output == "sequence"
            else Shape("vector", (2 * h,))
        )
        return AppliedV2({"out": out}, params)

    def family(self) -> Family | None:
        return "rnn"


# ---------------------------------------------------------------------------- Regularisation


class DropPathLayer(BaseLayerV2):
    """Stochastic depth dropping whole residual samples with probability ``p``."""

    type: Literal["drop_path"] = "drop_path"
    group: ClassVar[str] = REG_GROUP
    title: ClassVar[str] = "DropPath"
    origin: ClassVar[LayerOrigin] = "torch"

    p: float = Field(default=0.1, ge=0.0, lt=1.0)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "DropPath")
        return AppliedV2({"out": shape}, 0)


class GaussianNoiseLayer(BaseLayerV2):
    """Additive zero-mean Gaussian noise during training."""

    type: Literal["gaussian_noise"] = "gaussian_noise"
    group: ClassVar[str] = REG_GROUP
    title: ClassVar[str] = "Gaussian noise"
    origin: ClassVar[LayerOrigin] = "torch"

    std: float = Field(default=0.1, ge=0.0, le=10.0)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Gaussian noise")
        return AppliedV2({"out": shape}, 0)


class TokenDropoutLayer(BaseLayerV2):
    """Drops whole token vectors along a sequence during training."""

    type: Literal["token_dropout"] = "token_dropout"
    group: ClassVar[str] = REG_GROUP
    title: ClassVar[str] = "Token dropout"
    origin: ClassVar[LayerOrigin] = "torch"

    p: float = Field(default=0.1, ge=0.0, lt=1.0)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Token dropout")
        require_kinds(shape, ("sequence",), "Token dropout", "connect a sequence")
        return AppliedV2({"out": shape}, 0)


ATTN_REC_REG_LAYER_TYPES: tuple[type[BaseLayerV2], ...] = (
    CausalAttentionLayer,
    GQALayer,
    WindowAttentionLayer,
    LinearAttentionLayer,
    RoPELayer,
    ALiBiLayer,
    Positions2D,
    BidirectionalLayer,
    DropPathLayer,
    GaussianNoiseLayer,
    TokenDropoutLayer,
)
