"""Library groups 3, 4 & 5: Convolution/pooling, Normalisation and Activations."""

import math
from collections.abc import Mapping
from typing import ClassVar, Literal

from pydantic import Field

from stratal.build.layers import _spatial  # pyright: ignore[reportPrivateUsage]
from stratal.build.library.base import (
    AppliedV2,
    BaseLayerV2,
    LayerOrigin,
    PortSpec,
    require_float,
    require_kinds,
    single_input,
)
from stratal.build.shapes import Shape, SpecProblem
from stratal.data.dataset_types import Family

CONV_GROUP = "Convolution and pooling"
NORM_GROUP = "Normalisation"
ACT_GROUP = "Activations"


def _conv_transpose_dim(
    size: int, kernel: int, stride: int, padding: int, output_padding: int = 0
) -> int:
    return (size - 1) * stride - 2 * padding + kernel + output_padding


# ---------------------------------------------------------------------------- Convolution & pooling


class Conv1dLayer(BaseLayerV2):
    """1-D convolution over (C, L) or sequence (L, C) transposed to channels-first."""

    type: Literal["conv1d"] = "conv1d"
    group: ClassVar[str] = CONV_GROUP
    title: ClassVar[str] = "Conv1d"
    origin: ClassVar[LayerOrigin] = "torch"

    out_channels: int = Field(default=64, ge=1, le=4096)
    kernel_size: int = Field(default=3, ge=1, le=31)
    stride: int = Field(default=1, ge=1, le=16)
    padding: int = Field(default=1, ge=0, le=31)
    dilation: int = Field(default=1, ge=1, le=16)
    bias: bool = Field(default=True)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Conv1d")
        require_kinds(shape, ("sequence", "tensor"), "Conv1d", "needs 2-D (C, L) input")
        if shape.rank != 2:
            raise SpecProblem("rank_mismatch", f"Conv1d needs 2-D input, got {shape.describe()}")
        c, length = shape.dims
        out_l = _spatial(length, self.kernel_size, self.stride, self.padding, self.dilation)
        if out_l < 1:
            raise SpecProblem("below_one_pixel", f"Conv1d shrinks length {length} below 1")
        params = c * self.out_channels * self.kernel_size + (self.out_channels if self.bias else 0)
        return AppliedV2({"out": Shape(shape.kind, (self.out_channels, out_l))}, params)

    def family(self) -> Family | None:
        return "cnn"


class ConvTransposeLayer(BaseLayerV2):
    """Transposed 1-D or 2-D convolution (upsampling conv used by DCGAN & decoders)."""

    type: Literal["conv_transpose"] = "conv_transpose"
    group: ClassVar[str] = CONV_GROUP
    title: ClassVar[str] = "ConvTranspose1d/2d"
    origin: ClassVar[LayerOrigin] = "torch"

    dim: Literal[1, 2] = Field(default=2, description="Spatial dimensionality: 1 or 2.")
    out_channels: int = Field(default=64, ge=1, le=4096)
    kernel_size: int = Field(default=4, ge=1, le=15)
    stride: int = Field(default=2, ge=1, le=8)
    padding: int = Field(default=1, ge=0, le=15)
    output_padding: int = Field(default=0, ge=0, le=7)
    bias: bool = Field(default=False)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "ConvTranspose")
        if self.dim == 2:
            require_kinds(shape, ("image",), "ConvTranspose2d", "needs (C, H, W) input")
            c, h, w = shape.dims
            oh = _conv_transpose_dim(
                h, self.kernel_size, self.stride, self.padding, self.output_padding
            )
            ow = _conv_transpose_dim(
                w, self.kernel_size, self.stride, self.padding, self.output_padding
            )
            if oh < 1 or ow < 1:
                raise SpecProblem("below_one_pixel", f"ConvTranspose2d produced {oh}×{ow}")
            params = c * self.out_channels * self.kernel_size**2 + (
                self.out_channels if self.bias else 0
            )
            return AppliedV2({"out": Shape("image", (self.out_channels, oh, ow))}, params)
        if shape.rank != 2:
            raise SpecProblem(
                "rank_mismatch", f"ConvTranspose1d needs 2-D input, got {shape.describe()}"
            )
        c, length = shape.dims
        ol = _conv_transpose_dim(
            length, self.kernel_size, self.stride, self.padding, self.output_padding
        )
        if ol < 1:
            raise SpecProblem("below_one_pixel", f"ConvTranspose1d produced length {ol}")
        params = c * self.out_channels * self.kernel_size + (self.out_channels if self.bias else 0)
        return AppliedV2({"out": Shape(shape.kind, (self.out_channels, ol))}, params)

    def family(self) -> Family | None:
        return "cnn"


class DepthwiseConv2d(BaseLayerV2):
    """Depthwise 2-D convolution (``groups = in_channels``)."""

    type: Literal["depthwise_conv2d"] = "depthwise_conv2d"
    group: ClassVar[str] = CONV_GROUP
    title: ClassVar[str] = "Depthwise conv"
    origin: ClassVar[LayerOrigin] = "torch"

    kernel_size: int = Field(default=3, ge=1, le=15)
    stride: int = Field(default=1, ge=1, le=8)
    padding: int = Field(default=1, ge=0, le=15)
    bias: bool = Field(default=True)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Depthwise conv")
        require_kinds(shape, ("image",), "Depthwise conv", "needs (C, H, W)")
        c, h, w = shape.dims
        oh = _spatial(h, self.kernel_size, self.stride, self.padding)
        ow = _spatial(w, self.kernel_size, self.stride, self.padding)
        if oh < 1 or ow < 1:
            raise SpecProblem("below_one_pixel", f"Depthwise conv shrinks {h}×{w} below 1×1")
        params = c * self.kernel_size**2 + (c if self.bias else 0)
        return AppliedV2({"out": Shape("image", (c, oh, ow))}, params)

    def family(self) -> Family | None:
        return "cnn"


class SeparableConv2d(BaseLayerV2):
    """Depthwise-separable 2-D convolution (depthwise k×k followed by pointwise 1×1)."""

    type: Literal["separable_conv2d"] = "separable_conv2d"
    group: ClassVar[str] = CONV_GROUP
    title: ClassVar[str] = "Separable conv"
    origin: ClassVar[LayerOrigin] = "torch"

    out_channels: int = Field(default=64, ge=1, le=4096)
    kernel_size: int = Field(default=3, ge=1, le=15)
    stride: int = Field(default=1, ge=1, le=8)
    padding: int = Field(default=1, ge=0, le=15)
    bias: bool = Field(default=True)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Separable conv")
        require_kinds(shape, ("image",), "Separable conv", "needs (C, H, W)")
        c, h, w = shape.dims
        oh = _spatial(h, self.kernel_size, self.stride, self.padding)
        ow = _spatial(w, self.kernel_size, self.stride, self.padding)
        if oh < 1 or ow < 1:
            raise SpecProblem("below_one_pixel", f"Separable conv shrinks {h}×{w} below 1×1")
        params = (
            c * self.kernel_size**2
            + c * self.out_channels
            + (self.out_channels if self.bias else 0)
        )
        return AppliedV2({"out": Shape("image", (self.out_channels, oh, ow))}, params)

    def family(self) -> Family | None:
        return "cnn"


class DilatedConv2d(BaseLayerV2):
    """Atrous / dilated 2-D convolution with configurable dilation rate."""

    type: Literal["dilated_conv2d"] = "dilated_conv2d"
    group: ClassVar[str] = CONV_GROUP
    title: ClassVar[str] = "Dilated conv"
    origin: ClassVar[LayerOrigin] = "torch"

    out_channels: int = Field(default=64, ge=1, le=4096)
    kernel_size: int = Field(default=3, ge=1, le=15)
    dilation: int = Field(default=2, ge=1, le=16)
    padding: int = Field(default=2, ge=0, le=31)
    bias: bool = Field(default=True)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Dilated conv")
        require_kinds(shape, ("image",), "Dilated conv", "needs (C, H, W)")
        c, h, w = shape.dims
        oh = _spatial(h, self.kernel_size, 1, self.padding, self.dilation)
        ow = _spatial(w, self.kernel_size, 1, self.padding, self.dilation)
        if oh < 1 or ow < 1:
            raise SpecProblem("below_one_pixel", f"Dilated conv shrinks {h}×{w} below 1×1")
        params = c * self.out_channels * self.kernel_size**2 + (
            self.out_channels if self.bias else 0
        )
        return AppliedV2({"out": Shape("image", (self.out_channels, oh, ow))}, params)

    def family(self) -> Family | None:
        return "cnn"


class PointwiseConv2d(BaseLayerV2):
    """1×1 channel-mixing convolution."""

    type: Literal["pointwise_conv2d"] = "pointwise_conv2d"
    group: ClassVar[str] = CONV_GROUP
    title: ClassVar[str] = "Pointwise 1×1"
    origin: ClassVar[LayerOrigin] = "torch"

    out_channels: int = Field(default=64, ge=1, le=4096)
    bias: bool = Field(default=True)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Pointwise 1×1")
        require_kinds(shape, ("image",), "Pointwise 1×1", "needs (C, H, W)")
        c, h, w = shape.dims
        params = c * self.out_channels + (self.out_channels if self.bias else 0)
        return AppliedV2({"out": Shape("image", (self.out_channels, h, w))}, params)

    def family(self) -> Family | None:
        return "cnn"


class AdaptivePool2d(BaseLayerV2):
    """Adaptive average or max pooling to a fixed (output_h, output_w) grid."""

    type: Literal["adaptive_pool2d"] = "adaptive_pool2d"
    group: ClassVar[str] = CONV_GROUP
    title: ClassVar[str] = "Adaptive pool"
    origin: ClassVar[LayerOrigin] = "torch"

    mode: Literal["avg", "max"] = Field(default="avg")
    output_size: int = Field(default=1, ge=1, le=256)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Adaptive pool")
        require_kinds(shape, ("image",), "Adaptive pool", "needs (C, H, W)")
        c = shape.dims[0]
        return AppliedV2({"out": Shape("image", (c, self.output_size, self.output_size))}, 0)


class UpsampleLayer(BaseLayerV2):
    """Spatial upsampling by an integer scale factor (nearest or bilinear)."""

    type: Literal["upsample"] = "upsample"
    group: ClassVar[str] = CONV_GROUP
    title: ClassVar[str] = "Upsample"
    origin: ClassVar[LayerOrigin] = "torch"

    scale_factor: int = Field(default=2, ge=2, le=16)
    mode: Literal["nearest", "bilinear"] = Field(default="nearest")

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Upsample")
        require_kinds(shape, ("image",), "Upsample", "needs (C, H, W)")
        c, h, w = shape.dims
        return AppliedV2(
            {"out": Shape("image", (c, h * self.scale_factor, w * self.scale_factor))}, 0
        )


class PixelShuffleLayer(BaseLayerV2):
    """Sub-pixel convolution rearrange: (C*r^2, H, W) -> (C, H*r, W*r)."""

    type: Literal["pixel_shuffle"] = "pixel_shuffle"
    group: ClassVar[str] = CONV_GROUP
    title: ClassVar[str] = "Pixel shuffle"
    origin: ClassVar[LayerOrigin] = "torch"

    upscale_factor: int = Field(default=2, ge=2, le=8)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Pixel shuffle")
        require_kinds(shape, ("image",), "Pixel shuffle", "needs (C, H, W)")
        c, h, w = shape.dims
        r2 = self.upscale_factor**2
        if c % r2 != 0:
            raise SpecProblem(
                "channels_not_divisible",
                f"channels ({c}) must divide by upscale_factor² ({r2})",
                field="upscale_factor",
            )
        return AppliedV2(
            {"out": Shape("image", (c // r2, h * self.upscale_factor, w * self.upscale_factor))},
            0,
        )


class Unpatchify(BaseLayerV2):
    """Fold patch tokens (N, p*p*C) back into an image/latent grid (C, H, W)."""

    type: Literal["unpatchify"] = "unpatchify"
    group: ClassVar[str] = CONV_GROUP
    title: ClassVar[str] = "Unpatchify"
    origin: ClassVar[LayerOrigin] = "torch"

    patch_size: int = Field(default=2, ge=1, le=64)
    out_channels: int = Field(default=4, ge=1, le=64)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Unpatchify")
        require_kinds(shape, ("sequence",), "Unpatchify", "connect patch tokens (N × D)")
        n_tokens, width = shape.dims
        side = math.isqrt(n_tokens)
        if side * side != n_tokens:
            raise SpecProblem(
                "shape_mismatch", f"Unpatchify requires a square token count, got {n_tokens}"
            )
        expected_w = self.patch_size * self.patch_size * self.out_channels
        if width != expected_w:
            raise SpecProblem(
                "shape_mismatch",
                f"Unpatchify expects token width {expected_w} (p²×C), got {width}",
                field="out_channels",
            )
        grid = side * self.patch_size
        return AppliedV2({"out": Shape("image", (self.out_channels, grid, grid))}, 0)


# ---------------------------------------------------------------------------- Normalisation


class RMSNormLayer(BaseLayerV2):
    """Root-mean-square normalisation (scale only, owner unit)."""

    type: Literal["rms_norm"] = "rms_norm"
    group: ClassVar[str] = NORM_GROUP
    title: ClassVar[str] = "RMSNorm"
    origin: ClassVar[LayerOrigin] = "scratch"

    eps: float = Field(default=1e-6, gt=0.0, lt=1.0)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "RMSNorm")
        require_kinds(shape, ("vector", "sequence"), "RMSNorm", "needs vector or sequence")
        return AppliedV2({"out": shape}, shape.dims[-1])


class GroupNormLayer(BaseLayerV2):
    """Group normalisation over image/1-D channel axis (used in UNet/ResNet)."""

    type: Literal["group_norm"] = "group_norm"
    group: ClassVar[str] = NORM_GROUP
    title: ClassVar[str] = "GroupNorm"
    origin: ClassVar[LayerOrigin] = "torch"

    num_groups: int = Field(default=32, ge=1, le=128)
    eps: float = Field(default=1e-5, gt=0.0, lt=1.0)
    affine: bool = Field(default=True)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "GroupNorm")
        require_kinds(
            shape, ("image", "vector", "tensor"), "GroupNorm", "needs channels-first tensor"
        )
        c = shape.dims[0]
        if c % self.num_groups != 0:
            raise SpecProblem(
                "groups_do_not_divide",
                f"{c} channels do not divide into {self.num_groups} groups for GroupNorm",
                field="num_groups",
            )
        return AppliedV2({"out": shape}, 2 * c if self.affine else 0)


class InstanceNormLayer(BaseLayerV2):
    """Instance normalisation over spatial axes of an image."""

    type: Literal["instance_norm"] = "instance_norm"
    group: ClassVar[str] = NORM_GROUP
    title: ClassVar[str] = "InstanceNorm"
    origin: ClassVar[LayerOrigin] = "torch"

    affine: bool = Field(default=True)
    eps: float = Field(default=1e-5, gt=0.0, lt=1.0)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "InstanceNorm")
        require_kinds(shape, ("image",), "InstanceNorm", "needs (C, H, W)")
        return AppliedV2({"out": shape}, 2 * shape.dims[0] if self.affine else 0)


class AdaLNLayer(BaseLayerV2):
    """Adaptive LayerNorm-Zero / FiLM conditioning from a condition vector (owner unit)."""

    type: Literal["adaln"] = "adaln"
    group: ClassVar[str] = NORM_GROUP
    title: ClassVar[str] = "adaLN / FiLM"
    origin: ClassVar[LayerOrigin] = "scratch"

    eps: float = Field(default=1e-6, gt=0.0, lt=1.0)

    def input_ports(self) -> tuple[PortSpec, ...]:
        return (
            PortSpec("x", description="Sequence or vector to modulate."),
            PortSpec("cond", description="Conditioning vector (timestep + class)."),
        )

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        x = single_input(inputs, "x")
        cond = single_input(inputs, "cond")
        require_float(x, "adaLN x", port="x")
        require_float(cond, "adaLN cond", port="cond")
        require_kinds(x, ("sequence", "vector"), "adaLN x", "needs sequence or vector", port="x")
        require_kinds(cond, ("vector",), "adaLN cond", "needs conditioning vector", port="cond")
        dim = x.dims[-1]
        cdim = cond.dims[0]
        params = cdim * (6 * dim) + 6 * dim
        return AppliedV2({"out": x}, params)


class SpectralNormLayer(BaseLayerV2):
    """Linear or Conv2d wrapped with spectral normalisation (zero extra parameters)."""

    type: Literal["spectral_norm"] = "spectral_norm"
    group: ClassVar[str] = NORM_GROUP
    title: ClassVar[str] = "Spectral norm (wrapper)"
    origin: ClassVar[LayerOrigin] = "torch"

    out_features: int = Field(default=64, ge=1, le=4096)
    kernel_size: int = Field(default=3, ge=1, le=15, description="Used on images.")
    stride: int = Field(default=1, ge=1, le=8)
    padding: int = Field(default=1, ge=0, le=15)
    bias: bool = Field(default=True)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Spectral norm")
        if shape.kind == "image":
            c, h, w = shape.dims
            oh = _spatial(h, self.kernel_size, self.stride, self.padding)
            ow = _spatial(w, self.kernel_size, self.stride, self.padding)
            if oh < 1 or ow < 1:
                raise SpecProblem("below_one_pixel", f"Spectral norm conv produced {oh}×{ow}")
            params = c * self.out_features * self.kernel_size**2 + (
                self.out_features if self.bias else 0
            )
            return AppliedV2({"out": Shape("image", (self.out_features, oh, ow))}, params)
        require_kinds(
            shape, ("vector", "sequence"), "Spectral norm", "needs image, vector or sequence"
        )
        d = shape.dims[-1]
        params = d * self.out_features + (self.out_features if self.bias else 0)
        return AppliedV2({"out": Shape(shape.kind, (*shape.dims[:-1], self.out_features))}, params)


class WeightNormLayer(BaseLayerV2):
    """Linear layer wrapped with weight normalisation (g + v = out + out*in)."""

    type: Literal["weight_norm"] = "weight_norm"
    group: ClassVar[str] = NORM_GROUP
    title: ClassVar[str] = "Weight norm (wrapper)"
    origin: ClassVar[LayerOrigin] = "torch"

    out_features: int = Field(default=64, ge=1, le=4096)
    bias: bool = Field(default=True)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Weight norm")
        require_kinds(shape, ("vector", "sequence"), "Weight norm", "needs vector or sequence")
        d = shape.dims[-1]
        # parametrizations.weight_norm stores weight_g (out, 1) and weight_v (out, in)
        params = d * self.out_features + self.out_features + (self.out_features if self.bias else 0)
        return AppliedV2({"out": Shape(shape.kind, (*shape.dims[:-1], self.out_features))}, params)


# ---------------------------------------------------------------------------- Activations


class _ElementwiseAct(BaseLayerV2):
    group: ClassVar[str] = ACT_GROUP
    origin: ClassVar[LayerOrigin] = "torch"

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, self.title or "Activation")
        return AppliedV2({"out": shape}, 0)


class SiLU(_ElementwiseAct):
    type: Literal["silu"] = "silu"
    title: ClassVar[str] = "SiLU / Swish"


class Mish(_ElementwiseAct):
    type: Literal["mish"] = "mish"
    title: ClassVar[str] = "Mish"


class ELU(_ElementwiseAct):
    type: Literal["elu"] = "elu"
    title: ClassVar[str] = "ELU"
    alpha: float = Field(default=1.0, gt=0.0, le=10.0)


class Softplus(_ElementwiseAct):
    type: Literal["softplus"] = "softplus"
    title: ClassVar[str] = "Softplus"
    beta: float = Field(default=1.0, gt=0.0, le=20.0)


class GLU(BaseLayerV2):
    """Gated Linear Unit halving the last axis: ``a * sigmoid(b)``."""

    type: Literal["glu"] = "glu"
    group: ClassVar[str] = ACT_GROUP
    title: ClassVar[str] = "GLU"
    origin: ClassVar[LayerOrigin] = "torch"

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "GLU")
        last = shape.dims[-1]
        if last % 2 != 0:
            raise SpecProblem("shape_mismatch", f"GLU requires an even last axis, got {last}")
        return AppliedV2({"out": Shape(shape.kind, (*shape.dims[:-1], last // 2))}, 0)


class SwiGLULayer(BaseLayerV2):
    """SwiGLU gated feed-forward block with 3 matrices (owner unit)."""

    type: Literal["swiglu"] = "swiglu"
    group: ClassVar[str] = ACT_GROUP
    title: ClassVar[str] = "SwiGLU"
    origin: ClassVar[LayerOrigin] = "scratch"

    hidden_dim: int = Field(default=512, ge=1, le=65_536)
    bias: bool = Field(default=False)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "SwiGLU")
        require_kinds(shape, ("vector", "sequence"), "SwiGLU", "needs vector or sequence")
        d = shape.dims[-1]
        params = 3 * d * self.hidden_dim + (2 * self.hidden_dim + d if self.bias else 0)
        return AppliedV2({"out": shape}, params)


class GEGLULayer(BaseLayerV2):
    """GEGLU gated feed-forward block (2× hidden in-proj, GELU gate, out-proj)."""

    type: Literal["geglu"] = "geglu"
    group: ClassVar[str] = ACT_GROUP
    title: ClassVar[str] = "GEGLU"
    origin: ClassVar[LayerOrigin] = "torch"

    hidden_dim: int = Field(default=512, ge=1, le=65_536)
    bias: bool = Field(default=True)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "GEGLU")
        require_kinds(shape, ("vector", "sequence"), "GEGLU", "needs vector or sequence")
        d = shape.dims[-1]
        params = (d * 2 * self.hidden_dim + (2 * self.hidden_dim if self.bias else 0)) + (
            self.hidden_dim * d + (d if self.bias else 0)
        )
        return AppliedV2({"out": shape}, params)


CONV_NORM_ACT_LAYER_TYPES: tuple[type[BaseLayerV2], ...] = (
    Conv1dLayer,
    ConvTransposeLayer,
    DepthwiseConv2d,
    SeparableConv2d,
    DilatedConv2d,
    PointwiseConv2d,
    AdaptivePool2d,
    UpsampleLayer,
    PixelShuffleLayer,
    Unpatchify,
    RMSNormLayer,
    GroupNormLayer,
    InstanceNormLayer,
    AdaLNLayer,
    SpectralNormLayer,
    WeightNormLayer,
    SiLU,
    Mish,
    ELU,
    Softplus,
    GLU,
    SwiGLULayer,
    GEGLULayer,
)
