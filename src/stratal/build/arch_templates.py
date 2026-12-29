"""Architecture templates engine: 10 templates, 12 presets, cross-field checks & diagrams.

Implements BUILD-2.1, BUILD-2.2, BUILD-2.3 and ADR-0029 §6 in pure Python (zero PyTorch
imports so ``api`` builds specs, diagrams and exact parameter counts directly). Every
template constructs both its canonical v2 :class:`GraphSpecV2` and its structured
:class:`TemplateDiagram` from the same config so diagram sums, spec validation and
compiled PyTorch ``sum(p.numel())`` always agree.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from stratal.build.shapes import Shape
from stratal.build.spec_v2 import GraphSpecV2

TEMPLATE_ORDER: tuple[str, ...] = (
    "vit",
    "detect",
    "encoder",
    "decoder",
    "encdec",
    "moe",
    "gan",
    "unet",
    "dit",
    "multimodal",
)

SD_VAE_ENCODER_PARAMS = 34_163_664
SD_VAE_DECODER_PARAMS = 49_490_199
SD_VAE_PARAMS = SD_VAE_ENCODER_PARAMS + SD_VAE_DECODER_PARAMS  # 83,653,863
SD_CLIP_TEXT_PARAMS = 123_060_480
CLIP_B32_TEXT_PARAMS = 63_165_952


class TemplateField(BaseModel):
    """One editable parameter or toggle on an architecture template (BUILD-2.2)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    type: Literal["int", "float", "bool", "enum"]
    section: str
    help: str
    min: float | None = None
    max: float | None = None
    options: list[str | int] | None = None


class TemplateProblem(BaseModel):
    """One range or cross-field problem naming its section and field (BUILD-2.2.AC1)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    section: str
    field: str
    code: str
    message: str


class DiagramNode(BaseModel):
    """One node box inside a template structure diagram (BUILD-2.3)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group: Literal[False] = False
    id: str
    ty: str = ""
    kv: str = ""
    out: str = ""
    parameters: int = 0
    section: str = ""
    lock: bool = False
    frozen: bool = False
    fixed: int = 0
    res: bool = False
    link: str = ""
    once: bool = False
    row: int | None = None


class DiagramGroup(BaseModel):
    """A repeated block box (drawn once with ×N) in a template diagram (BUILD-2.3)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    group: Literal[True] = True
    id: str
    label: str
    count: int
    nodes: list[DiagramNode]
    section: str = ""
    note: str = ""
    ptotal: int | None = None
    row: int | None = None


DiagramItem = DiagramNode | DiagramGroup


class DiagramColumn(BaseModel):
    """One vertical column of a template diagram (e.g. Encoder / Decoder, Down / Mid / Up)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    title: str
    items: list[DiagramItem]


class DiagramLink(BaseModel):
    """A cross-column connection (memory, skips, conditioning, generated images)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    from_ref: tuple[str, str]
    to_ref: tuple[str, str]
    label: str = ""
    skip: bool = False


class TemplateDiagram(BaseModel):
    """Structured diagram returned alongside the v2 GraphSpec (BUILD-2.3.AC1)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cols: list[DiagramColumn]
    links: list[DiagramLink] = Field(default_factory=list[DiagramLink])
    inactive: int = 0
    parts: list[tuple[str, int]] = Field(default_factory=list[tuple[str, int]])

    def totals(self) -> tuple[int, int, int, int]:
        """Return ``(trainable, active, frozen, fixed)`` summed over all columns/groups."""
        train = 0
        frozen = 0
        fixed = 0
        for col in self.cols:
            for item in col.items:
                if isinstance(item, DiagramGroup):
                    if item.ptotal is not None:
                        train += item.ptotal
                    else:
                        for node in item.nodes:
                            if node.frozen:
                                frozen += node.parameters * item.count
                            else:
                                train += node.parameters * item.count
                            fixed += node.fixed * item.count
                else:
                    if item.frozen:
                        frozen += item.parameters
                    else:
                        train += item.parameters
                    fixed += item.fixed
        return train, max(0, train - self.inactive), frozen, fixed


class TemplateDefinition(BaseModel):
    """Static definition of one of the ten architecture templates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str
    group: Literal["Vision", "Language", "Generative", "Multimodal"]
    glyph: str
    blurb: str
    data: str
    data_label: str
    objective: str
    fields: tuple[TemplateField, ...]
    defaults: dict[str, Any]
    presets: dict[str, dict[str, Any]]
    sections: dict[str, str]


class TemplateSummary(BaseModel):
    """Gallery card metadata returned by ``GET /model-specs/templates``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str
    group: str
    glyph: str
    blurb: str
    data: str
    data_label: str
    objective: str
    fields: list[TemplateField]
    defaults: dict[str, Any]
    presets: list[str]
    sections: dict[str, str]
    default_trainable: int
    default_frozen: int
    default_active: int
    compatible: bool
    incompatible_reason: str | None = None
    recommended: bool = False
    recommended_reason: str | None = None


class TemplateBuildResult(BaseModel):
    """Result of building a template config into a v2 GraphSpec + structured diagram."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    template_id: str
    preset: str | None = None
    config: dict[str, Any]
    spec: GraphSpecV2 | None = None
    diagram: TemplateDiagram
    problems: list[TemplateProblem] = Field(default_factory=list[TemplateProblem])
    trainable_parameters: int
    active_parameters: int
    frozen_parameters: int
    fixed_parameters: int


# ---------------------------------------------------------------------------- Shared fields

_F_VOCAB = TemplateField(
    key="vocab",
    type="int",
    min=100,
    max=262_144,
    help="Tokens in the tokenizer's vocabulary.",
    section="global",
)
_F_CTX = TemplateField(
    key="ctx",
    type="int",
    min=16,
    max=65_536,
    help="Longest sequence, in tokens.",
    section="global",
)
_F_D = TemplateField(
    key="d",
    type="int",
    min=32,
    max=8192,
    help="Width of every token vector (d_model).",
    section="global",
)
_F_POS = TemplateField(
    key="pos",
    type="enum",
    options=["learned", "rope", "sinusoidal"],
    help="Learned is a table; RoPE rotates q and k; sinusoidal is fixed.",
    section="global",
)
_F_NORM = TemplateField(
    key="norm",
    type="enum",
    options=["layer", "rms"],
    help="LayerNorm (scale and bias) or RMSNorm (scale only).",
    section="global",
)
_F_TIE = TemplateField(
    key="tie",
    type="bool",
    help="The output layer reuses the embedding.",
    section="global",
)
_F_LAYERS = TemplateField(
    key="layers",
    type="int",
    min=1,
    max=96,
    help="How many times the block repeats.",
    section="block",
)
_F_HEADS = TemplateField(
    key="heads",
    type="int",
    min=1,
    max=128,
    help="Attention heads.",
    section="block",
)
_F_KV = TemplateField(
    key="kv",
    type="int",
    min=1,
    max=128,
    help="Key/value heads: equal to heads is MHA, fewer is GQA, 1 is MQA.",
    section="block",
)
_F_HD = TemplateField(
    key="hd",
    type="int",
    min=0,
    max=512,
    help="Size per head; 0 takes width ÷ heads.",
    section="block",
)
_F_FF = TemplateField(
    key="ff",
    type="int",
    min=16,
    max=65_536,
    help="The MLP's hidden width.",
    section="block",
)
_F_MLP = TemplateField(
    key="mlp",
    type="enum",
    options=["gelu", "relu", "swiglu"],
    help="SwiGLU has three matrices, the others two.",
    section="block",
)
_F_BIAS = TemplateField(
    key="bias",
    type="bool",
    help="Biases on the linear layers.",
    section="block",
)
_F_QK = TemplateField(
    key="qk",
    type="bool",
    help="Normalise queries and keys per head (Qwen3).",
    section="block",
)
_F_DROPOUT = TemplateField(
    key="dropout",
    type="float",
    min=0.0,
    max=0.5,
    help="No parameters; regularises training.",
    section="block",
)

_DEC_FIELDS: tuple[TemplateField, ...] = (
    _F_VOCAB,
    _F_CTX,
    _F_D,
    _F_POS,
    _F_NORM,
    _F_TIE,
    _F_LAYERS,
    _F_HEADS,
    _F_KV,
    _F_HD,
    _F_FF,
    _F_MLP,
    _F_BIAS,
    _F_QK,
    _F_DROPOUT,
)

_MOE_FIELDS: tuple[TemplateField, ...] = (
    *_DEC_FIELDS,
    TemplateField(
        key="experts",
        type="int",
        min=2,
        max=256,
        help="Expert MLPs in each MoE layer.",
        section="moe",
    ),
    TemplateField(
        key="topk",
        type="int",
        min=1,
        max=16,
        help="Experts each token runs through.",
        section="moe",
    ),
    TemplateField(
        key="eff",
        type="int",
        min=16,
        max=65_536,
        help="Each expert's hidden width.",
        section="moe",
    ),
    TemplateField(
        key="every",
        type="int",
        min=1,
        max=8,
        help="1: every layer is MoE; 2: every second layer, the rest dense.",
        section="moe",
    ),
    TemplateField(
        key="shared",
        type="bool",
        help="One more expert that every token uses (DeepSeek).",
        section="moe",
    ),
    TemplateField(
        key="sff",
        type="int",
        min=16,
        max=65_536,
        help="The shared expert's hidden width.",
        section="moe",
    ),
    TemplateField(
        key="aux",
        type="float",
        min=0.0,
        max=0.1,
        help="Load-balancing loss weight; no parameters.",
        section="moe",
    ),
)

UNET_MULTS: dict[str, tuple[int, ...]] = {
    "1,2,2": (1, 2, 2),
    "1,2,4": (1, 2, 4),
    "1,2,2,4": (1, 2, 2, 4),
    "1,2,4,4": (1, 2, 4, 4),
}

# ---------------------------------------------------------------------------- Template catalogue

TEMPLATES: dict[str, TemplateDefinition] = {
    "decoder": TemplateDefinition(
        id="decoder",
        name="Decoder-only LM",
        group="Language",
        glyph="▤",
        blurb="A GPT- or Llama-style language model: causal attention, next-token prediction.",
        data="text_corpus",
        data_label="a text corpus",
        objective="next-token prediction (RUN-1.16)",
        fields=_DEC_FIELDS,
        defaults={
            "vocab": 16_000,
            "ctx": 512,
            "d": 384,
            "pos": "rope",
            "norm": "rms",
            "tie": True,
            "layers": 6,
            "heads": 6,
            "kv": 2,
            "hd": 0,
            "ff": 1024,
            "mlp": "swiglu",
            "bias": False,
            "qk": False,
            "dropout": 0.1,
        },
        presets={
            "GPT-2 small": {
                "vocab": 50_257,
                "ctx": 1024,
                "d": 768,
                "pos": "learned",
                "norm": "layer",
                "tie": True,
                "layers": 12,
                "heads": 12,
                "kv": 12,
                "hd": 0,
                "ff": 3072,
                "mlp": "gelu",
                "bias": True,
                "qk": False,
            },
            "Qwen3-1.7B shape": {
                "vocab": 151_936,
                "ctx": 40_960,
                "d": 2048,
                "pos": "rope",
                "norm": "rms",
                "tie": True,
                "layers": 28,
                "heads": 16,
                "kv": 8,
                "hd": 128,
                "ff": 6144,
                "mlp": "swiglu",
                "bias": False,
                "qk": True,
            },
        },
        sections={"global": "Whole model", "block": "Decoder layer"},
    ),
    "moe": TemplateDefinition(
        id="moe",
        name="Mixture of experts",
        group="Language",
        glyph="⋔",
        blurb="A decoder LM whose MLPs are experts chosen per token by a router.",
        data="text_corpus",
        data_label="a text corpus",
        objective="next-token prediction plus a load-balancing loss",
        fields=_MOE_FIELDS,
        defaults={
            "vocab": 16_000,
            "ctx": 512,
            "d": 384,
            "pos": "rope",
            "norm": "rms",
            "tie": True,
            "layers": 6,
            "heads": 6,
            "kv": 2,
            "hd": 0,
            "ff": 1024,
            "mlp": "swiglu",
            "bias": False,
            "qk": False,
            "dropout": 0.1,
            "experts": 8,
            "topk": 2,
            "eff": 512,
            "every": 2,
            "shared": False,
            "sff": 512,
            "aux": 0.01,
        },
        presets={
            "Mixtral 8×7B shape": {
                "vocab": 32_000,
                "ctx": 32_768,
                "d": 4096,
                "pos": "rope",
                "norm": "rms",
                "tie": False,
                "layers": 32,
                "heads": 32,
                "kv": 8,
                "hd": 128,
                "ff": 14_336,
                "mlp": "swiglu",
                "bias": False,
                "qk": False,
                "experts": 8,
                "topk": 2,
                "eff": 14_336,
                "every": 1,
                "shared": False,
            },
        },
        sections={
            "global": "Whole model",
            "block": "Attention and dense MLP",
            "moe": "Experts",
        },
    ),
    "encoder": TemplateDefinition(
        id="encoder",
        name="Encoder-only LM",
        group="Language",
        glyph="▥",
        blurb=(
            "A BERT-style encoder: every token sees every other; masked-token or "
            "classification training."
        ),
        data="labelled_text",
        data_label="labelled text, or a corpus for masked tokens",
        objective="classification, or masked-token prediction",
        fields=(
            _F_VOCAB,
            _F_CTX,
            _F_D,
            _F_POS,
            _F_NORM,
            TemplateField(
                key="types",
                type="int",
                min=0,
                max=8,
                help="Segment embeddings (BERT uses 2); 0 for none.",
                section="global",
            ),
            TemplateField(
                key="embnorm",
                type="bool",
                help="A norm after the embeddings (BERT).",
                section="global",
            ),
            _F_LAYERS,
            _F_HEADS,
            _F_FF,
            _F_MLP,
            _F_BIAS,
            TemplateField(
                key="prenorm",
                type="bool",
                help="Pre-norm trains more stably; BERT is post-norm. No parameter change.",
                section="block",
            ),
            TemplateField(
                key="pooler",
                type="bool",
                help="A dense layer on the first token (BERT).",
                section="head",
            ),
            TemplateField(
                key="head",
                type="enum",
                options=["classify", "mlm", "none"],
                help="What the output predicts.",
                section="head",
            ),
            TemplateField(
                key="classes",
                type="int",
                min=2,
                max=10_000,
                help="From the dataset when it has labels.",
                section="head",
            ),
        ),
        defaults={
            "vocab": 16_000,
            "ctx": 256,
            "d": 256,
            "pos": "learned",
            "norm": "layer",
            "types": 0,
            "embnorm": True,
            "layers": 4,
            "heads": 4,
            "ff": 1024,
            "mlp": "gelu",
            "bias": True,
            "prenorm": True,
            "pooler": False,
            "head": "classify",
            "classes": 12,
        },
        presets={
            "BERT-base": {
                "vocab": 30_522,
                "ctx": 512,
                "d": 768,
                "pos": "learned",
                "norm": "layer",
                "types": 2,
                "embnorm": True,
                "layers": 12,
                "heads": 12,
                "ff": 3072,
                "mlp": "gelu",
                "bias": True,
                "prenorm": False,
                "pooler": True,
                "head": "none",
            },
        },
        sections={"global": "Embeddings", "block": "Encoder layer", "head": "Head"},
    ),
    "encdec": TemplateDefinition(
        id="encdec",
        name="Encoder–decoder",
        group="Language",
        glyph="⇄",
        blurb=(
            "A Transformer for sequence to sequence: translation, summaries. "
            "The EVAL-1.4 model is its default."
        ),
        data="parallel_text",
        data_label="parallel text",
        objective="next-token prediction of the target",
        fields=(
            _F_VOCAB,
            _F_CTX,
            _F_D,
            _F_POS,
            _F_NORM,
            _F_TIE,
            TemplateField(
                key="enc", type="int", min=1, max=48, help="Encoder layers.", section="encoder"
            ),
            TemplateField(
                key="dec", type="int", min=1, max=48, help="Decoder layers.", section="decoder"
            ),
            _F_HEADS,
            _F_FF,
            _F_MLP,
            _F_BIAS,
        ),
        defaults={
            "vocab": 61_950,
            "ctx": 512,
            "d": 256,
            "pos": "learned",
            "norm": "layer",
            "tie": True,
            "enc": 4,
            "dec": 4,
            "heads": 4,
            "ff": 1024,
            "mlp": "relu",
            "bias": True,
        },
        presets={},
        sections={
            "global": "Whole model",
            "encoder": "Encoder layer",
            "decoder": "Decoder layer",
            "block": "Both sides",
        },
    ),
    "vit": TemplateDefinition(
        id="vit",
        name="Vision Transformer (ViT)",
        group="Vision",
        glyph="▦",
        blurb="An image cut into patches, each a token, through a Transformer encoder.",
        data="labelled_images",
        data_label="labelled images",
        objective="classification",
        fields=(
            TemplateField(
                key="image",
                type="int",
                min=16,
                max=1024,
                help="Side of the square input, in pixels.",
                section="global",
            ),
            TemplateField(
                key="patch",
                type="int",
                min=2,
                max=64,
                help="Side of a patch; it must divide the image.",
                section="global",
            ),
            TemplateField(
                key="pool",
                type="enum",
                options=["cls", "mean"],
                help="Classify from a class token or the mean of all tokens.",
                section="global",
            ),
            TemplateField(
                key="vpos",
                type="enum",
                options=["learned", "sinusoidal"],
                help="Position table: learned or fixed 2-D sin/cos.",
                section="global",
            ),
            _F_D,
            _F_LAYERS,
            _F_HEADS,
            _F_FF,
            _F_DROPOUT,
            TemplateField(
                key="droppath",
                type="float",
                min=0.0,
                max=0.5,
                help="Stochastic depth; no parameters.",
                section="block",
            ),
            TemplateField(
                key="classes",
                type="int",
                min=2,
                max=21_843,
                help="From the dataset.",
                section="head",
            ),
        ),
        defaults={
            "image": 32,
            "patch": 4,
            "pool": "cls",
            "vpos": "learned",
            "d": 192,
            "layers": 6,
            "heads": 3,
            "ff": 768,
            "dropout": 0.1,
            "droppath": 0.1,
            "classes": 10,
        },
        presets={
            "ViT-B/16": {
                "image": 224,
                "patch": 16,
                "pool": "cls",
                "vpos": "learned",
                "d": 768,
                "layers": 12,
                "heads": 12,
                "ff": 3072,
                "classes": 1000,
            },
        },
        sections={"global": "Patches and positions", "block": "Encoder layer", "head": "Head"},
    ),
    "multimodal": TemplateDefinition(
        id="multimodal",
        name="Multimodal",
        group="Multimodal",
        glyph="◫",
        blurb=(
            "An image tower and a text tower: CLIP matching, image captioner, or Hybrid VLM "
            "(text + image)."
        ),
        data="image_caption",
        data_label="image–caption pairs",
        objective="contrastive matching, caption prediction, or hybrid text + vision LM",
        fields=(
            TemplateField(
                key="variant",
                type="enum",
                options=["dual", "caption", "hybrid"],
                help=(
                    "dual: CLIP matching; caption: cross-attention captioner; "
                    "hybrid: prefix-projected VLM trained jointly on text + image-caption."
                ),
                section="global",
            ),
            TemplateField(
                key="proj",
                type="int",
                min=16,
                max=2048,
                help="Shared space both towers project into (dual).",
                section="global",
            ),
            TemplateField(
                key="image",
                type="int",
                min=32,
                max=512,
                help="Image side, in pixels.",
                section="vision",
            ),
            TemplateField(
                key="patch", type="int", min=4, max=64, help="Patch side.", section="vision"
            ),
            TemplateField(
                key="vd",
                type="int",
                min=32,
                max=2048,
                help="Image tower width.",
                section="vision",
            ),
            TemplateField(
                key="vl",
                type="int",
                min=1,
                max=48,
                help="Image tower layers.",
                section="vision",
            ),
            TemplateField(
                key="vh",
                type="int",
                min=1,
                max=32,
                help="Image tower heads.",
                section="vision",
            ),
            TemplateField(
                key="vff",
                type="int",
                min=32,
                max=8192,
                help="Image tower MLP width.",
                section="vision",
            ),
            TemplateField(
                key="vocab",
                type="int",
                min=100,
                max=262_144,
                help="Text vocabulary.",
                section="text",
            ),
            TemplateField(
                key="ctx",
                type="int",
                min=8,
                max=1024,
                help="Longest caption, in tokens.",
                section="text",
            ),
            TemplateField(
                key="td", type="int", min=32, max=2048, help="Text tower width.", section="text"
            ),
            TemplateField(
                key="tl", type="int", min=1, max=48, help="Text tower layers.", section="text"
            ),
            TemplateField(
                key="th", type="int", min=1, max=32, help="Text tower heads.", section="text"
            ),
            TemplateField(
                key="tff",
                type="int",
                min=32,
                max=8192,
                help="Text tower MLP width.",
                section="text",
            ),
        ),
        defaults={
            "variant": "dual",
            "proj": 256,
            "image": 64,
            "patch": 8,
            "vd": 256,
            "vl": 6,
            "vh": 4,
            "vff": 1024,
            "vocab": 16_000,
            "ctx": 48,
            "td": 256,
            "tl": 4,
            "th": 4,
            "tff": 1024,
        },
        presets={
            "CLIP ViT-B/32": {
                "variant": "dual",
                "proj": 512,
                "image": 224,
                "patch": 32,
                "vd": 768,
                "vl": 12,
                "vh": 12,
                "vff": 3072,
                "vocab": 49_408,
                "ctx": 77,
                "td": 512,
                "tl": 12,
                "th": 8,
                "tff": 2048,
            },
            "Hybrid VLM (Text + Image)": {
                "variant": "hybrid",
                "proj": 256,
                "image": 128,
                "patch": 16,
                "vd": 256,
                "vl": 2,
                "vh": 4,
                "vff": 1024,
                "vocab": 8_192,
                "ctx": 256,
                "td": 256,
                "tl": 4,
                "th": 4,
                "tff": 1024,
            },
        },
        sections={
            "global": "How the towers meet",
            "vision": "Image tower",
            "text": "Text tower",
        },
    ),
    "gan": TemplateDefinition(
        id="gan",
        name="GAN",
        group="Generative",
        glyph="⧉",
        blurb=(
            "A generator that turns noise into images and a discriminator that tells real "
            "from generated."
        ),
        data="images",
        data_label="images (labels optional)",
        objective="adversarial: the two networks train in turns",
        fields=(
            TemplateField(
                key="size",
                type="enum",
                options=[32, 64, 128],
                help="Generated image side.",
                section="global",
            ),
            TemplateField(
                key="nz",
                type="int",
                min=8,
                max=1024,
                help="Length of the noise vector.",
                section="gen",
            ),
            TemplateField(
                key="ngf",
                type="int",
                min=8,
                max=512,
                help="Generator filters in its last block; doubles each block back.",
                section="gen",
            ),
            TemplateField(
                key="gnorm",
                type="enum",
                options=["batch", "none"],
                help="Normalisation in the generator.",
                section="gen",
            ),
            TemplateField(
                key="ndf",
                type="int",
                min=8,
                max=512,
                help="Discriminator filters in its first block; doubles each block.",
                section="disc",
            ),
            TemplateField(
                key="dnorm",
                type="enum",
                options=["batch", "spectral", "none"],
                help="Spectral norm stabilises training and adds no parameters.",
                section="disc",
            ),
            TemplateField(
                key="cond",
                type="enum",
                options=["none", "class"],
                help="class: generate a chosen class (needs labels).",
                section="global",
            ),
            TemplateField(
                key="classes",
                type="int",
                min=2,
                max=1000,
                help="From the dataset.",
                section="global",
            ),
            TemplateField(
                key="loss",
                type="enum",
                options=["non-saturating", "hinge", "wgan-gp"],
                help="The adversarial loss.",
                section="global",
            ),
            TemplateField(
                key="dsteps",
                type="int",
                min=1,
                max=10,
                help="Discriminator steps per generator step.",
                section="disc",
            ),
        ),
        defaults={
            "size": 64,
            "nz": 128,
            "ngf": 64,
            "gnorm": "batch",
            "ndf": 64,
            "dnorm": "spectral",
            "cond": "none",
            "classes": 10,
            "loss": "hinge",
            "dsteps": 1,
        },
        presets={
            "DCGAN (PyTorch tutorial)": {
                "size": 64,
                "nz": 100,
                "ngf": 64,
                "gnorm": "batch",
                "ndf": 64,
                "dnorm": "batch",
                "cond": "none",
                "loss": "non-saturating",
            },
        },
        sections={"global": "Both networks", "gen": "Generator", "disc": "Discriminator"},
    ),
    "dit": TemplateDefinition(
        id="dit",
        name="Diffusion Transformer (DiT)",
        group="Generative",
        glyph="◇",
        blurb=(
            "Denoises image latents with a Transformer; the timestep and class steer every "
            "layer (adaLN-Zero)."
        ),
        data="images",
        data_label="images (labels for class conditioning)",
        objective="denoising: predict the added noise",
        fields=(
            TemplateField(
                key="space",
                type="enum",
                options=["latent", "pixel"],
                help="latent: SD 1.5's VAE, frozen, compresses 8×; pixel: denoise pixels directly.",
                section="global",
            ),
            TemplateField(
                key="image",
                type="int",
                min=32,
                max=1024,
                help="Image side, in pixels.",
                section="global",
            ),
            TemplateField(
                key="patch",
                type="int",
                min=1,
                max=16,
                help="Patch side on the latent or pixel grid.",
                section="global",
            ),
            _F_D,
            _F_LAYERS,
            _F_HEADS,
            TemplateField(
                key="ratio",
                type="int",
                min=1,
                max=8,
                help="MLP width ÷ model width.",
                section="block",
            ),
            TemplateField(
                key="cond",
                type="enum",
                options=["class", "none"],
                help="Class conditioning, with a null class for guidance.",
                section="global",
            ),
            TemplateField(
                key="classes",
                type="int",
                min=2,
                max=1000,
                help="From the dataset.",
                section="global",
            ),
            TemplateField(
                key="sigma",
                type="bool",
                help="Also predict the variance (DiT's learn_sigma).",
                section="head",
            ),
            TemplateField(
                key="steps",
                type="int",
                min=10,
                max=4000,
                help="Diffusion timesteps; no parameters.",
                section="global",
            ),
            TemplateField(
                key="schedule",
                type="enum",
                options=["linear", "cosine"],
                help="Noise schedule; no parameters.",
                section="global",
            ),
            TemplateField(
                key="pred",
                type="enum",
                options=["epsilon", "v", "flow"],
                help=(
                    "Training objective: DDPM noise (epsilon), velocity (v), or "
                    "Rectified Flow (flow)."
                ),
                section="global",
            ),
        ),
        defaults={
            "space": "latent",
            "image": 256,
            "patch": 2,
            "d": 384,
            "layers": 12,
            "heads": 6,
            "ratio": 4,
            "cond": "class",
            "classes": 80,
            "sigma": True,
            "steps": 1000,
            "schedule": "linear",
            "pred": "epsilon",
        },
        presets={
            "DiT-XL/2": {
                "space": "latent",
                "image": 256,
                "patch": 2,
                "d": 1152,
                "layers": 28,
                "heads": 16,
                "ratio": 4,
                "cond": "class",
                "classes": 1000,
                "sigma": True,
            },
        },
        sections={"global": "Input and conditioning", "block": "DiT block", "head": "Output"},
    ),
    "unet": TemplateDefinition(
        id="unet",
        name="Latent diffusion (UNet)",
        group="Generative",
        glyph="∪",
        blurb=(
            "A U-Net that denoises latents, with attention at chosen levels and optional "
            "text or class conditioning."
        ),
        data="images",
        data_label="images, or image–caption pairs for text",
        objective="denoising: predict the added noise",
        fields=(
            TemplateField(
                key="space",
                type="enum",
                options=["latent", "pixel"],
                help="latent: SD 1.5's VAE, frozen; pixel: denoise pixels.",
                section="global",
            ),
            TemplateField(
                key="image",
                type="int",
                min=32,
                max=1024,
                help="Image side, in pixels.",
                section="global",
            ),
            TemplateField(
                key="base",
                type="int",
                min=32,
                max=512,
                help="Channels at the first level; must divide by 32 groups.",
                section="levels",
            ),
            TemplateField(
                key="mults",
                type="enum",
                options=list(UNET_MULTS.keys()),
                help="Channel multiplier per level; one level per entry.",
                section="levels",
            ),
            TemplateField(
                key="lpb",
                type="int",
                min=1,
                max=4,
                help="ResNet blocks per level (down; up has one more).",
                section="levels",
            ),
            TemplateField(
                key="attn",
                type="enum",
                options=[
                    "all levels",
                    "all but the last",
                    "all but the first",
                    "the last two",
                    "none",
                ],
                help="Levels with a Transformer after each ResNet.",
                section="levels",
            ),
            TemplateField(
                key="heads", type="int", min=1, max=32, help="Attention heads.", section="attn"
            ),
            TemplateField(
                key="cond",
                type="enum",
                options=["text", "class", "none"],
                help="text: cross-attention to a frozen text encoder.",
                section="global",
            ),
            TemplateField(
                key="xdim",
                type="int",
                min=64,
                max=2048,
                help="Text encoder width (CLIP B/32: 512; SD 1.5: 768).",
                section="attn",
            ),
            TemplateField(
                key="classes",
                type="int",
                min=2,
                max=1000,
                help="From the dataset (class conditioning).",
                section="global",
            ),
            TemplateField(
                key="steps",
                type="int",
                min=10,
                max=4000,
                help="Diffusion timesteps; no parameters.",
                section="global",
            ),
            TemplateField(
                key="pred",
                type="enum",
                options=["epsilon", "v", "flow"],
                help=(
                    "What the network predicts: noise (epsilon), velocity (v), or "
                    "Rectified Flow (flow)."
                ),
                section="global",
            ),
        ),
        defaults={
            "space": "latent",
            "image": 256,
            "base": 128,
            "mults": "1,2,2",
            "lpb": 2,
            "attn": "all but the first",
            "heads": 4,
            "cond": "text",
            "xdim": 512,
            "classes": 80,
            "steps": 1000,
            "pred": "epsilon",
        },
        presets={
            "Stable Diffusion 1.5 UNet": {
                "space": "latent",
                "image": 512,
                "base": 320,
                "mults": "1,2,4,4",
                "lpb": 2,
                "attn": "all but the last",
                "heads": 8,
                "cond": "text",
                "xdim": 768,
            },
        },
        sections={"global": "Input and conditioning", "levels": "Levels", "attn": "Attention"},
    ),
    "detect": TemplateDefinition(
        id="detect",
        name="Detection and dense heads",
        group="Vision",
        glyph="⌗",
        blurb=(
            "A backbone, a feature pyramid and a head that predicts boxes, masks or a "
            "class per image."
        ),
        data="boxes_masks",
        data_label="images with boxes or masks",
        objective="box classification and regression, or per-pixel classes",
        fields=(
            TemplateField(
                key="task",
                type="enum",
                options=["detect", "segment", "classify"],
                help="classify drops the pyramid and keeps the backbone's own head.",
                section="global",
            ),
            TemplateField(
                key="backbone",
                type="enum",
                options=["resnet18", "resnet34"],
                help="Built from scratch: random weights.",
                section="backbone",
            ),
            TemplateField(
                key="image",
                type="int",
                min=64,
                max=1024,
                help="Input side, in pixels.",
                section="global",
            ),
            TemplateField(
                key="fpn",
                type="int",
                min=32,
                max=512,
                help="Feature pyramid channels (P3–P5).",
                section="neck",
            ),
            TemplateField(
                key="head",
                type="enum",
                options=["fcos", "centernet"],
                help="Anchor-free heads: FCOS on three levels, CenterNet on one.",
                section="head",
            ),
            TemplateField(
                key="tower",
                type="int",
                min=0,
                max=6,
                help="3×3 convolutions before each prediction.",
                section="head",
            ),
            TemplateField(
                key="classes", type="int", min=1, max=1000, help="Object classes.", section="head"
            ),
        ),
        defaults={
            "task": "detect",
            "backbone": "resnet18",
            "image": 512,
            "fpn": 128,
            "head": "fcos",
            "tower": 2,
            "classes": 80,
        },
        presets={
            "ResNet-18 (classify)": {
                "task": "classify",
                "backbone": "resnet18",
                "image": 224,
                "classes": 1000,
            },
            "ResNet-34 (classify)": {
                "task": "classify",
                "backbone": "resnet34",
                "image": 224,
                "classes": 1000,
            },
        },
        sections={
            "global": "Task and input",
            "backbone": "Backbone",
            "neck": "Feature pyramid",
            "head": "Head",
        },
    ),
}


# ------------------------------------------------------------------ Compatibility & checks

_DATASET_LABELS: dict[str, str] = {
    "text_corpus": "a text corpus",
    "labelled_text": "labelled text",
    "parallel_text": "parallel text",
    "image_caption": "image–caption pairs",
    "labelled_images": "labelled images",
    "boxes_masks": "boxes & masks",
    "tabular": "tabular data",
    "instruction_pairs": "instruction pairs",
}


def recommended_template_for(
    dataset_type: str | None,
    *,
    dataset_name: str | None = None,
    languages: tuple[str, str] | None = None,
) -> tuple[str | None, str | None]:
    """Return ``(template_id, reason)`` for the recommended template on a dataset type."""
    if dataset_type is None:
        return None, None
    ds = dataset_name or "this split"
    if dataset_type == "parallel_text":
        pair = f" ({languages[0]} → {languages[1]})" if languages else ""
        return (
            "encdec",
            f"Paired source → target sequences with cross-attention for {ds}{pair}; "
            "matches EVAL-1.4's defaults with full parameter and free-form editing.",
        )
    if dataset_type == "labelled_images":
        return (
            "detect",
            f"CNN / ResNet backbone in classify mode fits {ds}'s labelled images directly "
            "with strong accuracy and low VRAM.",
        )
    if dataset_type == "image_caption":
        return (
            "multimodal",
            f"Dual vision + text towers match {ds}'s paired images and captions.",
        )
    if dataset_type == "labelled_text":
        return (
            "encoder",
            f"Bidirectional Transformer encoder pools {ds}'s token sequences for classification.",
        )
    if dataset_type == "text_corpus":
        return (
            "decoder",
            f"Causal Transformer decoder with RoPE, GQA and SwiGLU for {ds}'s text stream.",
        )
    if dataset_type == "boxes_masks":
        return (
            "detect",
            f"ResNet + FPN detection or semantic segmentation head matches {ds}'s boxes & masks.",
        )
    return None, None


def template_fits_dataset(
    template_id: str,
    dataset_type: str | None,
    *,
    config: Mapping[str, Any] | None = None,
    dataset_name: str | None = None,
    languages: tuple[str, str] | None = None,
) -> tuple[bool, str | None]:
    """Return ``(compatible, reason)`` for a template on a dataset type (SCR-08 Frame A/B)."""
    if dataset_type is None:
        return True, None
    t = TEMPLATES[template_id]
    label = _DATASET_LABELS.get(dataset_type, dataset_type)
    pair = (
        f" ({languages[0]} → {languages[1]})"
        if languages and dataset_type == "parallel_text"
        else ""
    )
    ds_desc = f"{dataset_name} is {label}{pair}" if dataset_name else f"this split is {label}{pair}"
    if template_id == "detect" and config and config.get("task") == "classify":
        if dataset_type == "labelled_images":
            return True, None
        return False, f"Needs labelled images; {ds_desc}."
    if t.data == dataset_type:
        return True, None
    if t.data == "images" and dataset_type in ("image_caption", "labelled_images"):
        return True, None
    if t.data == "labelled_text" and dataset_type == "text_corpus" and template_id == "encoder":
        return True, None
    if t.data == "boxes_masks":
        if dataset_type == "boxes_masks":
            return True, None
        return False, f"Needs images with boxes or masks; {ds_desc}."
    if t.data == "labelled_images":
        return False, f"Needs labelled images; {ds_desc}."
    return False, f"Needs {t.data_label}; {ds_desc}."


def _divisors(n: int) -> list[int]:
    return [i for i in range(1, min(n, 64) + 1) if n % i == 0][-6:]


def _tf_problems(
    sec: str,
    d: int,
    h: int,
    kv: int | None = None,
    hd: int = 0,
    *,
    heads_field: str = "heads",
    kv_field: str = "kv",
) -> list[TemplateProblem]:
    probs: list[TemplateProblem] = []
    if hd == 0 and d % h != 0:
        divs = ", ".join(str(x) for x in _divisors(d))
        probs.append(
            TemplateProblem(
                section=sec,
                field=heads_field,
                code="heads_do_not_divide",
                message=(
                    f"The width {d} does not divide by {h} heads. Set head size, or use {divs}."
                ),
            )
        )
    if kv is not None and h % kv != 0:
        probs.append(
            TemplateProblem(
                section=sec,
                field=kv_field,
                code="kv_heads_do_not_divide",
                message=f"{h} heads do not divide into {kv} key/value groups.",
            )
        )
    return probs


def check_template_config(template_id: str, config: Mapping[str, Any]) -> list[TemplateProblem]:
    """Validate field ranges and cross-field rules naming exact fields (BUILD-2.2.AC1)."""
    t = TEMPLATES[template_id]
    probs: list[TemplateProblem] = []
    for f in t.fields:
        if f.key not in config:
            continue
        val = config[f.key]
        if f.type == "enum" and f.options is not None and val not in f.options:
            probs.append(
                TemplateProblem(
                    section=f.section,
                    field=f.key,
                    code="invalid_option",
                    message=f"{f.key} must be one of {f.options}, got {val!r}.",
                )
            )
        elif f.type in ("int", "float"):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                probs.append(
                    TemplateProblem(
                        section=f.section,
                        field=f.key,
                        code="invalid_type",
                        message=f"{f.key} must be a number.",
                    )
                )
                continue
            if f.min is not None and val < f.min:
                probs.append(
                    TemplateProblem(
                        section=f.section,
                        field=f.key,
                        code="out_of_range",
                        message=f"{f.key} must be at least {f.min}.",
                    )
                )
            if f.max is not None and val > f.max:
                probs.append(
                    TemplateProblem(
                        section=f.section,
                        field=f.key,
                        code="out_of_range",
                        message=f"{f.key} must be at most {f.max}.",
                    )
                )
    if probs:
        return probs

    if template_id == "decoder":
        probs.extend(
            _tf_problems(
                "block",
                int(config["d"]),
                int(config["heads"]),
                int(config["kv"]),
                int(config["hd"]),
            )
        )
        if config.get("pos") == "rope":
            hd_eff = int(config["hd"]) or (int(config["d"]) // max(1, int(config["heads"])))
            if hd_eff % 2 != 0:
                probs.append(
                    TemplateProblem(
                        section="block",
                        field="hd",
                        code="odd_head_dim",
                        message=f"RoPE needs an even head size, got {hd_eff}.",
                    )
                )
    elif template_id == "moe":
        probs.extend(
            _tf_problems(
                "block",
                int(config["d"]),
                int(config["heads"]),
                int(config["kv"]),
                int(config["hd"]),
            )
        )
        if int(config["topk"]) > int(config["experts"]):
            probs.append(
                TemplateProblem(
                    section="moe",
                    field="topk",
                    code="invalid_topk",
                    message=f"Top-{config['topk']} needs at least {config['topk']} experts.",
                )
            )
    elif template_id == "encoder":
        probs.extend(_tf_problems("block", int(config["d"]), int(config["heads"])))
    elif template_id == "encdec":
        probs.extend(_tf_problems("encoder", int(config["d"]), int(config["heads"])))
    elif template_id == "vit":
        probs.extend(_tf_problems("block", int(config["d"]), int(config["heads"])))
        if int(config["image"]) % int(config["patch"]) != 0:
            probs.append(
                TemplateProblem(
                    section="global",
                    field="patch",
                    code="patch_does_not_divide",
                    message=(
                        f"A {config['patch']}-pixel patch does not divide a "
                        f"{config['image']}-pixel image."
                    ),
                )
            )
    elif template_id == "multimodal":
        probs.extend(_tf_problems("vision", int(config["vd"]), int(config["vh"]), heads_field="vh"))
        probs.extend(_tf_problems("text", int(config["td"]), int(config["th"]), heads_field="th"))
        if int(config["image"]) % int(config["patch"]) != 0:
            probs.append(
                TemplateProblem(
                    section="vision",
                    field="patch",
                    code="patch_does_not_divide",
                    message=(
                        f"A {config['patch']}-pixel patch does not divide a "
                        f"{config['image']}-pixel image."
                    ),
                )
            )
    elif template_id == "gan":
        if config.get("loss") == "wgan-gp" and config.get("dnorm") == "batch":
            probs.append(
                TemplateProblem(
                    section="disc",
                    field="dnorm",
                    code="wgan_gp_batch_norm",
                    message=(
                        "WGAN-GP gradient penalty is incompatible with BatchNorm in the "
                        "discriminator: choose 'none' or 'spectral' for dnorm."
                    ),
                )
            )
    elif template_id == "dit":
        probs.extend(_tf_problems("block", int(config["d"]), int(config["heads"])))
        img = int(config["image"])
        patch = int(config["patch"])
        if config["space"] == "latent":
            if img % 8 != 0 or (img // 8) % patch != 0:
                side_str = f"{img / 8:g}"
                probs.append(
                    TemplateProblem(
                        section="global",
                        field="patch",
                        code="patch_does_not_divide",
                        message=f"A {patch}-cell patch does not divide the {side_str}-cell grid.",
                    )
                )
        elif img % patch != 0:
            probs.append(
                TemplateProblem(
                    section="global",
                    field="patch",
                    code="patch_does_not_divide",
                    message=f"A {patch}-cell patch does not divide the {img}-cell grid.",
                )
            )
    elif template_id == "unet":
        base = int(config["base"])
        mults = UNET_MULTS[str(config["mults"])]
        ch = [m * base for m in mults]
        img = int(config["image"])
        heads = int(config["heads"])
        if base % 32 != 0:
            probs.append(
                TemplateProblem(
                    section="levels",
                    field="base",
                    code="groups_do_not_divide",
                    message=f"{base} channels do not divide into 32 groups for GroupNorm.",
                )
            )
        side = img // 8 if config["space"] == "latent" else img
        halvings = 2 ** (len(ch) - 1)
        if (config["space"] == "latent" and img % 8 != 0) or side % halvings != 0:
            probs.append(
                TemplateProblem(
                    section="global",
                    field="image",
                    code="grid_does_not_halve",
                    message=f"The {side}-cell grid cannot halve {len(ch) - 1} times.",
                )
            )
        for c_val in ch:
            if c_val % heads != 0:
                probs.append(
                    TemplateProblem(
                        section="attn",
                        field="heads",
                        code="heads_do_not_divide",
                        message=f"{c_val} channels do not divide by {heads} heads.",
                    )
                )
                break
    elif template_id == "detect" and int(config["image"]) % 32 != 0:
        probs.append(
            TemplateProblem(
                section="global",
                field="image",
                code="image_not_divisible_by_32",
                message="The image side must divide by 32 (five halvings).",
            )
        )
    return probs


def merge_template_config(
    template_id: str,
    overrides: Mapping[str, Any] | None = None,
    *,
    preset: str | None = None,
) -> dict[str, Any]:
    """Merge defaults + optional preset + overrides and coerce field types cleanly."""
    if template_id not in TEMPLATES:
        raise KeyError(f"Unknown template '{template_id}'")
    t = TEMPLATES[template_id]
    cfg: dict[str, Any] = dict(t.defaults)
    if preset:
        if preset not in t.presets:
            raise KeyError(f"Unknown preset '{preset}' for template '{template_id}'")
        cfg.update(t.presets[preset])
    if overrides:
        for k, v in overrides.items():
            if k in cfg:
                cfg[k] = v
    # Coerce ints/floats/bools per field spec
    for f in t.fields:
        if f.key not in cfg:
            continue
        v = cfg[f.key]
        if f.type == "bool":
            cfg[f.key] = bool(v)
        elif f.type == "int" and not isinstance(v, bool) and isinstance(v, (int, float)):
            cfg[f.key] = int(v)
        elif f.type == "float" and not isinstance(v, bool) and isinstance(v, (int, float)):
            cfg[f.key] = float(v)
        elif (
            f.type == "enum"
            and f.options
            and isinstance(f.options[0], int)
            and isinstance(v, str)
            and v.isdigit()
        ):
            cfg[f.key] = int(v)
    return cfg


def build_template(
    template_id: str,
    overrides: Mapping[str, Any] | None = None,
    *,
    preset: str | None = None,
) -> TemplateBuildResult:
    """Build a template into its canonical v2 ``GraphSpecV2``, diagram and checks."""
    from stratal.build.arch_templates_builders import BUILDERS

    cfg = merge_template_config(template_id, overrides, preset=preset)
    probs = check_template_config(template_id, cfg)
    builder: Callable[
        [dict[str, Any], str | None, bool], tuple[GraphSpecV2 | None, TemplateDiagram]
    ] = BUILDERS[template_id]
    spec, diagram = builder(cfg, preset, len(probs) == 0)
    trainable, active, frozen, fixed = diagram.totals()
    return TemplateBuildResult(
        template_id=template_id,
        preset=preset,
        config=cfg,
        spec=spec,
        diagram=diagram,
        problems=probs,
        trainable_parameters=trainable,
        active_parameters=active,
        frozen_parameters=frozen,
        fixed_parameters=fixed,
    )


def spec_input_shapes(spec: GraphSpecV2) -> dict[str, Shape]:
    """Derive concrete input :class:`Shape` mapping from a template's declared ``spec.inputs``."""
    out: dict[str, Shape] = {}
    for name, inp in spec.inputs.items():
        if inp.dims is not None:
            out[name] = Shape(inp.kind, tuple(inp.dims), vocab=inp.vocab)
    return out


def list_templates(
    *,
    dataset_type: str | None = None,
    dataset_name: str | None = None,
    languages: tuple[str, str] | None = None,
) -> list[TemplateSummary]:
    """Return gallery metadata for all ten templates in canonical display order."""
    rec_id, rec_reason = recommended_template_for(
        dataset_type, dataset_name=dataset_name, languages=languages
    )
    out: list[TemplateSummary] = []
    for tid in TEMPLATE_ORDER:
        t = TEMPLATES[tid]
        effective_defaults = (
            {**t.defaults, "task": "classify"}
            if tid == "detect" and dataset_type == "labelled_images"
            else dict(t.defaults)
        )
        built = build_template(tid, effective_defaults)
        fits, reason = template_fits_dataset(
            tid,
            dataset_type,
            config=effective_defaults,
            dataset_name=dataset_name,
            languages=languages,
        )
        is_rec = tid == rec_id and fits
        out.append(
            TemplateSummary(
                id=t.id,
                name=t.name,
                group=t.group,
                glyph=t.glyph,
                blurb=t.blurb,
                data=t.data,
                data_label=t.data_label,
                objective=t.objective,
                fields=list(t.fields),
                defaults=effective_defaults,
                presets=list(t.presets.keys()),
                sections=dict(t.sections),
                default_trainable=built.trainable_parameters,
                default_frozen=built.frozen_parameters,
                default_active=built.active_parameters,
                compatible=fits,
                incompatible_reason=reason,
                recommended=is_rec,
                recommended_reason=rec_reason if is_rec else None,
            )
        )
    return out


__all__ = [
    "TEMPLATES",
    "TEMPLATE_ORDER",
    "UNET_MULTS",
    "DiagramColumn",
    "DiagramGroup",
    "DiagramItem",
    "DiagramLink",
    "DiagramNode",
    "TemplateBuildResult",
    "TemplateDefinition",
    "TemplateDiagram",
    "TemplateField",
    "TemplateProblem",
    "TemplateSummary",
    "build_template",
    "check_template_config",
    "list_templates",
    "merge_template_config",
    "spec_input_shapes",
    "template_fits_dataset",
]
