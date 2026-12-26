"""Library groups 11, 12 & 13: Generative parts, Template blocks and Pretrained frozen parts."""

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
from stratal.build.shapes import Shape, SpecProblem
from stratal.data.dataset_types import Family

GEN_GROUP = "Generative parts"
TPL_GROUP = "Template blocks"
FROZEN_GROUP = "Pretrained, frozen"

# Exact parameter counts verified on this laptop's allow-list safetensors headers (proposal §2)
SD15_VAE_ENCODER_PARAMS = 34_163_664
SD15_VAE_DECODER_PARAMS = 49_490_199
CLIP_B32_TEXT_PARAMS = 63_165_952
CLIP_B32_IMAGE_PARAMS = 87_849_216


# ---------------------------------------------------------------------------- Generative parts (5)


class TimestepEmbedding(BaseLayerV2):
    """Sinusoidal timestep projection + 2-layer SiLU MLP: scalar/vector -> (out_dim,)."""

    type: Literal["timestep_embedding"] = "timestep_embedding"
    group: ClassVar[str] = GEN_GROUP
    title: ClassVar[str] = "Timestep embedding"
    origin: ClassVar[LayerOrigin] = "torch"

    freq_dim: int = Field(default=256, ge=16, le=2048)
    out_dim: int = Field(default=384, ge=16, le=4096)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_kinds(shape, ("vector",), "Timestep embedding", "needs a 1-D timestep input")
        params = (self.freq_dim * self.out_dim + self.out_dim) + (
            self.out_dim * self.out_dim + self.out_dim
        )
        return AppliedV2({"out": Shape("vector", (self.out_dim,))}, params)


class ClassEmbedding(BaseLayerV2):
    """Class label embedding with optional null-class slot for classifier-free guidance."""

    type: Literal["class_embedding"] = "class_embedding"
    group: ClassVar[str] = GEN_GROUP
    title: ClassVar[str] = "Class embedding"
    origin: ClassVar[LayerOrigin] = "torch"

    num_classes: int = Field(default=80, ge=2, le=10_000)
    embedding_dim: int = Field(default=384, ge=8, le=4096)
    null_class: bool = Field(default=True, description="Reserve one extra class for guidance.")

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_kinds(shape, ("vector", "tokens"), "Class embedding", "needs class index input")
        total = self.num_classes + (1 if self.null_class else 0)
        return AppliedV2(
            {"out": Shape("vector", (self.embedding_dim,))}, total * self.embedding_dim
        )


class NoiseScheduleLayer(BaseLayerV2):
    """Diffusion noise schedule node (schema/shape pass-through in M16; full sampler in M18)."""

    type: Literal["noise_schedule"] = "noise_schedule"
    group: ClassVar[str] = GEN_GROUP
    title: ClassVar[str] = "Noise schedule"
    origin: ClassVar[LayerOrigin] = "scratch"

    steps: int = Field(default=1000, ge=10, le=4000)
    schedule: Literal["linear", "cosine"] = Field(default="linear")

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Noise schedule")
        return AppliedV2({"out": shape}, 0)


class ReparameteriseLayer(BaseLayerV2):
    """VAE reparameterisation trick: ``mu + exp(0.5 * logvar) * eps`` (ports ``mu``, ``logvar``)."""

    type: Literal["reparameterise"] = "reparameterise"
    group: ClassVar[str] = GEN_GROUP
    title: ClassVar[str] = "Reparameterise (VAE)"
    origin: ClassVar[LayerOrigin] = "torch"

    def input_ports(self) -> tuple[PortSpec, ...]:
        return (PortSpec("mu"), PortSpec("logvar"))

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        mu = single_input(inputs, "mu")
        lv = single_input(inputs, "logvar")
        require_float(mu, "Reparameterise mu", port="mu")
        require_float(lv, "Reparameterise logvar", port="logvar")
        if mu.dims != lv.dims:
            raise SpecProblem(
                "shape_mismatch", f"mu ({mu.describe()}) and logvar ({lv.describe()}) differ"
            )
        return AppliedV2({"out": mu}, 0)


class DiscriminatorHead(BaseLayerV2):
    """Real/fake scalar logit head for GANs (vector -> 1 or image -> 1)."""

    type: Literal["discriminator_head"] = "discriminator_head"
    group: ClassVar[str] = GEN_GROUP
    title: ClassVar[str] = "Discriminator head"
    origin: ClassVar[LayerOrigin] = "torch"

    bias: bool = Field(default=False)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Discriminator head")
        if shape.kind == "image":
            c, h, w = shape.dims
            params = c * h * w + (1 if self.bias else 0)
            return AppliedV2({"out": Shape("vector", (1,))}, params)
        require_kinds(shape, ("vector",), "Discriminator head", "needs image or vector")
        params = shape.dims[0] + (1 if self.bias else 0)
        return AppliedV2({"out": Shape("vector", (1,))}, params)


# ---------------------------------------------------------------------------- Template blocks (7)


class TransformerLayerBlock(BaseLayerV2):
    """Composite pre-norm Transformer block (norm + GQA/MHA + norm + MLP, with residuals)."""

    type: Literal["transformer_layer"] = "transformer_layer"
    group: ClassVar[str] = TPL_GROUP
    title: ClassVar[str] = "Transformer layer"
    origin: ClassVar[LayerOrigin] = "torch"

    num_heads: int = Field(default=4, ge=1, le=128)
    kv_heads: int | None = Field(default=None, ge=1, le=128)
    head_dim: int = Field(default=0, ge=0, le=512)
    ff_dim: int = Field(default=1024, ge=16, le=65_536)
    mlp: Literal["gelu", "relu", "swiglu"] = Field(default="gelu")
    norm: Literal["layer", "rms"] = Field(default="layer")
    bias: bool = Field(default=True)
    causal: bool = Field(default=False)
    qk_norm: bool = Field(default=False)
    use_rope: bool = Field(default=False)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Transformer layer")
        require_kinds(shape, ("sequence",), "Transformer layer", "connect a sequence")
        d = shape.dims[1]
        kvh = self.kv_heads if self.kv_heads is not None else self.num_heads
        if self.head_dim == 0 and d % self.num_heads != 0:
            raise SpecProblem(
                "heads_do_not_divide", f"width {d} does not divide by {self.num_heads}"
            )
        if self.num_heads % kvh != 0:
            raise SpecProblem(
                "kv_heads_do_not_divide", f"{self.num_heads} does not divide by {kvh}"
            )
        hd = self.head_dim if self.head_dim > 0 else d // self.num_heads
        nrm = d if self.norm == "rms" else 2 * d
        b = 1 if self.bias else 0
        q_dim, kv_dim = self.num_heads * hd, kvh * hd
        attn_p = (
            (d * q_dim + b * q_dim)
            + 2 * (d * kv_dim + b * kv_dim)
            + (q_dim * d + b * d)
            + (2 * hd if self.qk_norm else 0)
        )
        if self.mlp == "swiglu":
            mlp_p = 3 * d * self.ff_dim + (2 * self.ff_dim + d if self.bias else 0)
        else:
            mlp_p = 2 * d * self.ff_dim + (self.ff_dim + d if self.bias else 0)
        return AppliedV2({"out": shape}, 2 * nrm + attn_p + mlp_p)

    def family(self) -> Family | None:
        return "transformer"


class ResNetBlock(BaseLayerV2):
    """ResNet basic block: two 3×3 convs + BatchNorm + ReLU + optional downsampling skip."""

    type: Literal["resnet_block"] = "resnet_block"
    group: ClassVar[str] = TPL_GROUP
    title: ClassVar[str] = "ResNet block"
    origin: ClassVar[LayerOrigin] = "torch"

    out_channels: int = Field(default=64, ge=1, le=2048)
    stride: int = Field(default=1, ge=1, le=2)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "ResNet block")
        require_kinds(shape, ("image",), "ResNet block", "needs (C, H, W)")
        c, h, w = shape.dims
        oc = self.out_channels
        oh = (h + 2 - 3) // self.stride + 1
        ow = (w + 2 - 3) // self.stride + 1
        if oh < 1 or ow < 1:
            raise SpecProblem("below_one_pixel", f"ResNet block produced {oh}×{ow}")
        skip = (c * oc + 2 * oc) if (c != oc or self.stride != 1) else 0
        params = (c * oc * 9 + 2 * oc) + (oc * oc * 9 + 2 * oc) + skip
        return AppliedV2({"out": Shape("image", (oc, oh, ow))}, params)

    def family(self) -> Family | None:
        return "cnn"


class DiTBlockLayer(BaseLayerV2):
    """DiT block with adaLN-Zero conditioning, self-attention and GELU MLP."""

    type: Literal["dit_block"] = "dit_block"
    group: ClassVar[str] = TPL_GROUP
    title: ClassVar[str] = "DiT block"
    origin: ClassVar[LayerOrigin] = "torch"

    num_heads: int = Field(default=6, ge=1, le=64)
    mlp_ratio: int = Field(default=4, ge=1, le=8)

    def input_ports(self) -> tuple[PortSpec, ...]:
        return (PortSpec("x"), PortSpec("cond"))

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        x = single_input(inputs, "x")
        cond = single_input(inputs, "cond")
        require_float(x, "DiT block x", port="x")
        require_float(cond, "DiT block cond", port="cond")
        require_kinds(x, ("sequence",), "DiT block x", "needs patch sequence", port="x")
        require_kinds(cond, ("vector",), "DiT block cond", "needs condition vector", port="cond")
        d = x.dims[1]
        cd = cond.dims[0]
        if d % self.num_heads != 0:
            raise SpecProblem(
                "heads_do_not_divide", f"width {d} does not divide by {self.num_heads}"
            )
        ff = d * self.mlp_ratio
        ada = cd * (6 * d) + 6 * d
        attn = (d * 3 * d + 3 * d) + (d * d + d)
        mlp = (d * ff + ff) + (ff * d + d)
        return AppliedV2({"out": x}, ada + attn + mlp)

    def family(self) -> Family | None:
        return "transformer"


class MoELayerBlock(BaseLayerV2):
    """Full MoE Transformer layer: norm + GQA + norm + sparse MoE FFN."""

    type: Literal["moe_layer"] = "moe_layer"
    group: ClassVar[str] = TPL_GROUP
    title: ClassVar[str] = "MoE layer"
    origin: ClassVar[LayerOrigin] = "torch"

    num_heads: int = Field(default=6, ge=1, le=128)
    kv_heads: int = Field(default=2, ge=1, le=128)
    head_dim: int = Field(default=0, ge=0, le=512)
    expert_ff: int = Field(default=512, ge=16, le=65_536)
    num_experts: int = Field(default=8, ge=2, le=256)
    top_k: int = Field(default=2, ge=1, le=16)
    mlp: Literal["swiglu", "gelu", "relu"] = Field(default="swiglu")
    norm: Literal["rms", "layer"] = Field(default="rms")
    bias: bool = Field(default=False)
    shared_expert: bool = Field(default=False)
    shared_ff: int = Field(default=512, ge=16, le=65_536)
    qk_norm: bool = Field(default=False)
    use_rope: bool = Field(default=True)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "MoE layer")
        require_kinds(shape, ("sequence",), "MoE layer", "connect a sequence")
        d = shape.dims[1]
        if self.head_dim == 0 and d % self.num_heads != 0:
            raise SpecProblem(
                "heads_do_not_divide", f"width {d} does not divide by {self.num_heads}"
            )
        if self.num_heads % self.kv_heads != 0:
            raise SpecProblem(
                "kv_heads_do_not_divide", f"{self.num_heads} not divisible by {self.kv_heads}"
            )
        if self.top_k > self.num_experts:
            raise SpecProblem(
                "invalid_topk", f"top_k {self.top_k} > num_experts {self.num_experts}"
            )
        hd = self.head_dim if self.head_dim > 0 else d // self.num_heads
        nrm = d if self.norm == "rms" else 2 * d
        b = 1 if self.bias else 0
        q_dim, kv_dim = self.num_heads * hd, self.kv_heads * hd
        attn_p = (
            (d * q_dim + b * q_dim)
            + 2 * (d * kv_dim + b * kv_dim)
            + (q_dim * d + b * d)
            + (2 * hd if self.qk_norm else 0)
        )

        def _mlp(h: int) -> int:
            return (
                3 * d * h + (2 * h + d if self.bias else 0)
                if self.mlp == "swiglu"
                else 2 * d * h + (h + d if self.bias else 0)
            )

        one = _mlp(self.expert_ff)
        router_p = d * self.num_experts
        shared_p = _mlp(self.shared_ff) if self.shared_expert else 0
        total = 2 * nrm + attn_p + router_p + self.num_experts * one + shared_p
        inactive = (self.num_experts - self.top_k) * one
        return AppliedV2({"out": shape}, total, inactive_parameters=inactive)

    def family(self) -> Family | None:
        return "transformer"


class UNetLevelBlock(BaseLayerV2):
    """UNet ResNet level with GroupNorm(32), SiLU, optional SpatialTransformer and sampling."""

    type: Literal["unet_level"] = "unet_level"
    group: ClassVar[str] = TPL_GROUP
    title: ClassVar[str] = "U-Net level"
    origin: ClassVar[LayerOrigin] = "torch"

    out_channels: int = Field(default=128, ge=32, le=2048)
    temb_dim: int = Field(default=512, ge=32, le=4096)
    mode: Literal["keep", "down", "up"] = Field(default="keep")
    has_attn: bool = Field(default=False, description="Add a SpatialTransformer after ResNet.")
    num_heads: int = Field(default=4, ge=1, le=32)
    cross_dim: int = Field(
        default=0, ge=0, le=2048, description="Cross-attention context width (0 = self-attn only)."
    )

    def input_ports(self) -> tuple[PortSpec, ...]:
        return (
            PortSpec("x"),
            PortSpec("temb", required=False),
            PortSpec("context", required=False),
        )

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        x = single_input(inputs, "x")
        require_float(x, "U-Net level", port="x")
        require_kinds(x, ("image",), "U-Net level", "needs (C, H, W)", port="x")
        c, h, w = x.dims
        oc = self.out_channels
        if c % 32 != 0 or oc % 32 != 0:
            raise SpecProblem("groups_do_not_divide", "U-Net level channels must divide by 32")
        if self.has_attn and oc % self.num_heads != 0:
            raise SpecProblem(
                "heads_do_not_divide",
                f"{oc} channels do not divide by {self.num_heads} heads",
                field="num_heads",
            )
        res = (
            2 * c
            + (c * oc * 9 + oc)
            + (self.temb_dim * oc + oc)
            + 2 * oc
            + (oc * oc * 9 + oc)
            + (c * oc + oc if c != oc else 0)
        )
        attn_p = 0
        if self.has_attn:
            # Diffusers SpatialTransformer: GN + proj_in + norm1 + attn1(qkv no bias, out bias)
            # + norm2 + optional cross-attn2 + norm3 + GEGLU(oc -> 8*oc, 4*oc -> oc) + proj_out
            cross_p = (
                (oc * oc + 2 * self.cross_dim * oc + (oc * oc + oc) + 2 * oc)
                if self.cross_dim > 0
                else 0
            )
            attn_p = (
                2 * oc
                + (oc * oc + oc)
                + 2 * oc
                + (3 * oc * oc + (oc * oc + oc))
                + 2 * oc
                + cross_p
                + (oc * 8 * oc + 8 * oc)
                + (4 * oc * oc + oc)
                + (oc * oc + oc)
            )
        oh, ow = h, w
        extra = 0
        if self.mode == "down":
            if h < 2 or w < 2:
                raise SpecProblem("below_one_pixel", "cannot downsample below 1×1")
            oh, ow = h // 2, w // 2
            extra = oc * oc * 9 + oc
        elif self.mode == "up":
            oh, ow = h * 2, w * 2
            extra = oc * oc * 9 + oc
        return AppliedV2({"out": Shape("image", (oc, oh, ow))}, res + attn_p + extra)

    def family(self) -> Family | None:
        return "cnn"


class FPNBlock(BaseLayerV2):
    """Feature Pyramid Network block (1×1 lateral + 3×3 smooth conv)."""

    type: Literal["fpn"] = "fpn"
    group: ClassVar[str] = TPL_GROUP
    title: ClassVar[str] = "FPN"
    origin: ClassVar[LayerOrigin] = "torch"

    out_channels: int = Field(default=128, ge=16, le=1024)

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "FPN")
        require_kinds(shape, ("image",), "FPN", "needs (C, H, W)")
        c, h, w = shape.dims
        oc = self.out_channels
        params = (c * oc + oc) + (oc * oc * 9 + oc)
        return AppliedV2({"out": Shape("image", (oc, h, w))}, params)

    def family(self) -> Family | None:
        return "cnn"


class EncDecPairBlock(BaseLayerV2):
    """Encoder–decoder Transformer pair (ports ``src``, ``tgt`` -> decoded ``tgt``)."""

    type: Literal["encdec_pair"] = "encdec_pair"
    group: ClassVar[str] = TPL_GROUP
    title: ClassVar[str] = "Encoder–decoder pair"
    origin: ClassVar[LayerOrigin] = "torch"

    num_heads: int = Field(default=4, ge=1, le=64)
    ff_dim: int = Field(default=1024, ge=16, le=32_768)
    bias: bool = Field(default=True)

    def input_ports(self) -> tuple[PortSpec, ...]:
        return (PortSpec("src"), PortSpec("tgt"))

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        src = single_input(inputs, "src")
        tgt = single_input(inputs, "tgt")
        require_float(src, "Encoder–decoder src", port="src")
        require_float(tgt, "Encoder–decoder tgt", port="tgt")
        require_kinds(src, ("sequence",), "Encoder–decoder src", "needs sequence", port="src")
        require_kinds(tgt, ("sequence",), "Encoder–decoder tgt", "needs sequence", port="tgt")
        if src.dims[1] != tgt.dims[1]:
            raise SpecProblem(
                "shape_mismatch", f"src width {src.dims[1]} != tgt width {tgt.dims[1]}"
            )
        d = src.dims[1]
        if d % self.num_heads != 0:
            raise SpecProblem(
                "heads_do_not_divide", f"width {d} does not divide by {self.num_heads}"
            )
        b = 1 if self.bias else 0
        attn_p = 4 * d * d + 4 * b * d
        mlp_p = 2 * d * self.ff_dim + b * (self.ff_dim + d)
        enc_p = 2 * (2 * d) + attn_p + mlp_p
        dec_p = 3 * (2 * d) + 2 * attn_p + mlp_p
        return AppliedV2({"out": tgt}, enc_p + dec_p)

    def family(self) -> Family | None:
        return "transformer"


# ---------------------------------------------------------------------------- Pretrained frozen (3)


class SD15VAELayer(BaseLayerV2):
    """Frozen Stable Diffusion 1.5 VAE encoder or decoder from the allow-list (BUILD-2.4, K4)."""

    type: Literal["sd15_vae"] = "sd15_vae"
    group: ClassVar[str] = FROZEN_GROUP
    title: ClassVar[str] = "SD 1.5 VAE"
    origin: ClassVar[LayerOrigin] = "frozen"
    catalog_name: ClassVar[str] = "sd-1.5"

    mode: Literal["encode", "decode"] = Field(
        default="encode",
        description="'encode': 3×H×W -> 4×(H/8)×(W/8); 'decode': 4×h×w -> 3×(8h)×(8w).",
    )

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "SD 1.5 VAE")
        require_kinds(shape, ("image",), "SD 1.5 VAE", "needs (C, H, W)")
        c, h, w = shape.dims
        if self.mode == "encode":
            if c != 3 or h % 8 != 0 or w % 8 != 0:
                raise SpecProblem(
                    "shape_mismatch",
                    f"SD 1.5 VAE encode needs 3×H×W (H,W % 8 == 0), got {shape.describe()}",
                )
            return AppliedV2(
                {"out": Shape("image", (4, h // 8, w // 8))},
                0,
                frozen_parameters=SD15_VAE_ENCODER_PARAMS,
            )
        if c != 4:
            raise SpecProblem(
                "shape_mismatch",
                f"SD 1.5 VAE decode needs 4-channel latent, got {shape.describe()}",
            )
        return AppliedV2(
            {"out": Shape("image", (3, h * 8, w * 8))},
            0,
            frozen_parameters=SD15_VAE_DECODER_PARAMS,
        )


class CLIPB32TextLayer(BaseLayerV2):
    """Frozen CLIP ViT-B/32 text encoder from the allow-list (BUILD-2.4, K4)."""

    type: Literal["clip_b32_text"] = "clip_b32_text"
    group: ClassVar[str] = FROZEN_GROUP
    title: ClassVar[str] = "CLIP B/32 text tower"
    origin: ClassVar[LayerOrigin] = "frozen"
    catalog_name: ClassVar[str] = "clip-vit-b-32-laion2b"

    output: Literal["sequence", "pooled"] = Field(
        default="sequence", description="'sequence': L×512 tokens; 'pooled': 512 vector."
    )

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        if shape.kind != "tokens":
            raise SpecProblem(
                "rank_mismatch", f"CLIP text tower needs tokens, got {shape.describe()}"
            )
        out = (
            Shape("sequence", (shape.dims[0], 512))
            if self.output == "sequence"
            else Shape("vector", (512,))
        )
        return AppliedV2({"out": out}, 0, frozen_parameters=CLIP_B32_TEXT_PARAMS)


class CLIPB32ImageLayer(BaseLayerV2):
    """Frozen CLIP ViT-B/32 image encoder from the allow-list (BUILD-2.4, K4)."""

    type: Literal["clip_b32_image"] = "clip_b32_image"
    group: ClassVar[str] = FROZEN_GROUP
    title: ClassVar[str] = "CLIP B/32 image tower"
    origin: ClassVar[LayerOrigin] = "frozen"
    catalog_name: ClassVar[str] = "clip-vit-b-32-laion2b"

    output: Literal["pooled", "sequence"] = Field(
        default="pooled", description="'pooled': 512 vector; 'sequence': 50×768 patch tokens."
    )

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "CLIP image tower")
        require_kinds(shape, ("image",), "CLIP image tower", "needs 3×224×224 image")
        if shape.dims[0] != 3:
            raise SpecProblem(
                "shape_mismatch", f"CLIP image tower needs 3 channels, got {shape.dims[0]}"
            )
        out = Shape("vector", (512,)) if self.output == "pooled" else Shape("sequence", (50, 768))
        return AppliedV2({"out": out}, 0, frozen_parameters=CLIP_B32_IMAGE_PARAMS)


GEN_BLOCK_FROZEN_LAYER_TYPES: tuple[type[BaseLayerV2], ...] = (
    TimestepEmbedding,
    ClassEmbedding,
    NoiseScheduleLayer,
    ReparameteriseLayer,
    DiscriminatorHead,
    TransformerLayerBlock,
    ResNetBlock,
    DiTBlockLayer,
    MoELayerBlock,
    UNetLevelBlock,
    FPNBlock,
    EncDecPairBlock,
    SD15VAELayer,
    CLIPB32TextLayer,
    CLIPB32ImageLayer,
)
