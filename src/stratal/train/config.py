"""What a training run is asked to do (ADR-0014 rules 1, 2, 5 and 8).

Torch-free, so the API can validate a request without PyTorch. The models
themselves are built by :func:`stratal.train.reference.build_model`, in the
images that have PyTorch.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from stratal.build.spec import GraphSpec, identity
from stratal.build.spec_v2 import AnyGraphSpec, GraphSpecV2, identity_v2
from stratal.ml.params import ClassicalConfig
from stratal.translate.seq2seq_config import Seq2SeqConfig

ReferenceModel = Literal["mlp", "small_cnn"]
"""Models defined in code (M8). Since M9 the builder's graphs train beside them."""

ALGORITHM_VERSION = 1
"""Bumped whenever the training loop changes what a run with the same config produces."""


class ModelSpec(BaseModel):
    """A model to train: a reference model by name, or the builder's graph (ADR-0017 rule 2).

    A reference spec serializes exactly as in M8 (``{"name": "small_cnn"}``), so the
    config hashes and lineage keys of runs before M9 do not change.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Literal["mlp", "small_cnn", "graph"] = Field(
        description="'mlp': two hidden layers (256, 128) on the flattened image. "
        "'small_cnn': three blocks of two 3×3 convolutions with batch norm, then a "
        "global average pool and one linear layer. 'graph': the model in `graph`, "
        "built on SCR-08."
    )
    graph: AnyGraphSpec | None = Field(
        default=None, description="The layers and edges, for 'graph' (v1 or v2)."
    )

    @model_validator(mode="after")
    def _graph_iff_named(self) -> "ModelSpec":
        if (self.name == "graph") != (self.graph is not None):
            raise ValueError("'graph' is given with name 'graph', and only then")
        return self

    @model_serializer(mode="wrap")
    def _without_empty_graph(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if data.get("graph") is None:
            data.pop("graph", None)
        return data

    @property
    def display(self) -> str:
        """What messages and lineage names call it: the graph's label, or the name."""
        return self.graph.label if self.graph is not None else self.name

    def identity(self) -> dict[str, Any]:
        """The spec as it enters a lineage key: a graph without its label (ADR-0017 rule 1)."""
        if self.graph is None:
            return self.model_dump(mode="json")
        if isinstance(self.graph, GraphSpecV2):
            return {"name": "graph", "graph": identity_v2(self.graph)}
        assert isinstance(self.graph, GraphSpec)
        return {"name": "graph", "graph": identity(self.graph)}


class BuilderLoraConfig(BaseModel):
    """Opt-in LoRA configuration for builder models with > 1 M parameters (RUN-1.13)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rank: int = Field(default=8, ge=1, le=64, description="LoRA rank.")
    alpha: int = Field(default=16, ge=1, le=256, description="LoRA scaling numerator.")
    dropout: float = Field(default=0.05, ge=0.0, le=0.5, description="Dropout on LoRA inputs.")
    target_kinds: list[Literal["linear", "conv2d", "embedding"]] = Field(
        default=["linear"],
        min_length=1,
        description="Layer kinds in the builder graph to wrap with LoRA.",
    )

    @field_validator("target_kinds")
    @classmethod
    def _kinds_unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("Each target kind once.")
        return value


class TrainConfig(BaseModel):
    """Settings for the train stage. Every field is recorded with the run (NFR-4)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: ModelSpec
    epochs: int = Field(default=10, ge=1, le=1000, description="Passes over the train split.")
    batch_size: int = Field(default=128, ge=1, le=4096, description="Images per step.")
    optimizer: Literal["adam", "sgd"] = Field(default="adam", description="Adam, or SGD.")
    learning_rate: float = Field(default=1e-3, gt=0, le=1, description="Initial learning rate.")
    momentum: float = Field(default=0.9, ge=0, lt=1, description="SGD only.")
    weight_decay: float = Field(default=0.0, ge=0, le=1, description="L2 penalty.")
    schedule: Literal["constant", "cosine"] = Field(
        default="cosine",
        description="'cosine' anneals the learning rate to zero over the run, step by step.",
    )
    seed: int = Field(
        default=0, ge=0, description="Initial weights, dropout and each epoch's data order."
    )
    deterministic: bool = Field(
        default=False,
        description="Use only deterministic GPU kernels: slower, but a resumed run then "
        "matches an uninterrupted one exactly (ADR-0014 rule 5).",
    )
    device: Literal["auto", "cpu", "gpu"] = Field(
        default="auto",
        description="'gpu' and 'cpu' are used as given. 'auto' uses the GPU, except that a "
        "model under 1 M parameters times 20 steps on each device and trains on the faster "
        "(RUN-1.9); the result is cached per model, input shape and batch size.",
    )
    loader_workers: int | None = Field(
        default=None,
        ge=0,
        le=8,
        description="Processes decoding images. Null: 4 on the GPU worker, 1 on the CPU "
        "worker (spike S-08).",
    )
    checkpoint_every_s: int = Field(
        default=300,
        ge=1,
        le=3600,
        description="A checkpoint is written after every epoch and whenever this many "
        "seconds have passed since the last one (ADR-0014 rule 5, OC-3).",
    )
    algorithm_version: int = Field(default=ALGORITHM_VERSION, json_schema_extra={"readOnly": True})
    init_from: str | None = Field(
        default=None,
        pattern=r"^mv_[0-9a-f]{12}$",
        description="Start from this trained version's weights instead of the lineage's "
        "base (RUN-1.10, ADR-0014 Addendum A). The model must be that version's.",
    )
    reset_head: bool = Field(
        default=False,
        description="With init_from: re-initialise only the locked output layer, so a split "
        "with other classes can be fine-tuned (RUN-1.10.AC3).",
    )
    freeze: list[str] = Field(
        default_factory=lambda: list[str](),
        max_length=500,
        description="With init_from: graph node IDs (or 'head') whose weights stay as the "
        "parent's; they are held in eval mode, so BatchNorm statistics stay too (RUN-1.10.AC2).",
    )
    lora: BuilderLoraConfig | None = Field(
        default=None,
        description="Opt-in LoRA adapter for builder models > 1 M parameters (RUN-1.13). "
        "Requires init_from; mutually exclusive with freeze.",
    )
    precision: Literal["fp32", "bf16", "fp16"] = Field(
        default="fp32",
        description="Mixed-precision autocast for training (RUN-1.16, ADR-0031 §2). "
        "Falls back to fp32 on CPU or GPUs without bf16.",
    )
    grad_accum_steps: int = Field(
        default=1,
        ge=1,
        le=64,
        description="Gradient accumulation micro-steps before each optimizer step (RUN-1.16).",
    )
    warmup_steps: int = Field(
        default=0,
        ge=0,
        le=10_000,
        description="Linear learning-rate warmup steps before cosine/constant schedule (RUN-1.16).",
    )
    grad_clip_norm: float = Field(
        default=1.0,
        ge=0.0,
        le=10.0,
        description="Max gradient L2 norm (0 disables clipping, RUN-1.16).",
    )
    aux_loss_weight: float = Field(
        default=0.01,
        ge=0.0,
        le=1.0,
        description="Multiplier on MoE router load-balancing auxiliary loss (RUN-1.21).",
    )
    sample_every_steps: int = Field(
        default=0,
        ge=0,
        le=10_000,
        description="Generate a greedy sample completion every N steps during LM training "
        "(0 disables, RUN-1.16).",
    )
    sample_prompt: str = Field(
        default="",
        max_length=512,
        description="Prompt for periodic LM sample completions; empty uses validation prefix.",
    )
    ema_decay: float = Field(
        default=0.999,
        ge=0.0,
        le=0.99999,
        description="Exponential moving average decay for generative models (0 disables, M18).",
    )
    cfg_drop_prob: float = Field(
        default=0.1,
        ge=0.0,
        le=0.5,
        description="Conditioning dropout probability for classifier-free guidance (RUN-1.18).",
    )
    gan_lr_d: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description="Optional separate discriminator learning rate for GANs (RUN-1.17).",
    )
    gan_beta1: float | None = Field(
        default=None,
        ge=0.0,
        lt=1.0,
        description="Optional Adam beta1 override for GAN training (default 0.5/0.0 by loss).",
    )
    gan_beta2: float | None = Field(
        default=None,
        ge=0.0,
        lt=1.0,
        description="Optional Adam beta2 override for GAN training (default 0.999/0.9 by loss).",
    )
    grad_checkpointing: bool = Field(
        default=False,
        description="Enable activation checkpointing on DiT/UNet blocks to save VRAM (RUN-1.18).",
    )
    ce_weight: float | None = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description="Cross-entropy loss weight for semantic segmentation (RUN-1.19).",
    )
    dice_weight: float | None = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description="Soft Dice loss weight for semantic segmentation (RUN-1.19).",
    )
    focal_alpha: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Sigmoid Focal Loss alpha for FCOS detection (RUN-1.19).",
    )
    focal_gamma: float | None = Field(
        default=None,
        ge=0.0,
        le=5.0,
        description="Sigmoid Focal Loss gamma for FCOS detection (RUN-1.19).",
    )
    conf_threshold: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Confidence threshold for detection preview/validation decoding (RUN-1.19).",
    )
    nms_iou: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="NMS IoU threshold for FCOS detection decoding (RUN-1.19).",
    )
    secondary_dataset_version: str | None = Field(
        default=None,
        description="Optional secondary text_corpus (train_tokenizer) or instruction_pairs "
        "split for hybrid text + image-caption VLM training (RUN-1.22).",
    )
    text_mix_ratio: float | None = Field(
        default=None,
        ge=0.0,
        le=0.9,
        description="Fraction of steps drawn from the secondary text split in hybrid VLM "
        "training (RUN-1.22, default 0.5).",
    )
    hybrid_mode: Literal["scratch", "pretrained"] | None = Field(
        default=None,
        description="Hybrid VLM mode: 'scratch' (Mode A ViT+MLP+Decoder) or 'pretrained' "
        "(Mode B frozen CLIP+MLP+4-bit Qwen3 LoRA) (RUN-1.22).",
    )

    @field_validator("freeze")
    @classmethod
    def _sorted_once(cls, value: list[str]) -> list[str]:
        return sorted(set(value))

    @model_validator(mode="after")
    def _needs_a_parent(self) -> "TrainConfig":
        if self.init_from is None and (self.reset_head or self.freeze or self.lora is not None):
            raise ValueError("reset_head, freeze, and lora need init_from (RUN-1.10, RUN-1.13)")
        if self.lora is not None and self.freeze:
            raise ValueError("lora and freeze are mutually exclusive (RUN-1.13)")
        return self

    @model_serializer(mode="wrap")
    def _without_fresh_start(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """A run that starts fresh serializes exactly as before M11, so the config hashes
        of earlier runs, and of every run without ``init_from``, do not change."""
        data: dict[str, Any] = handler(self)
        if data.get("init_from") is None:
            for name in ("init_from", "reset_head", "freeze", "lora"):
                data.pop(name, None)
        elif data.get("lora") is None:
            data.pop("lora", None)
        for opt_name in (
            "gan_lr_d",
            "gan_beta1",
            "gan_beta2",
            "ce_weight",
            "dice_weight",
            "focal_alpha",
            "focal_gamma",
            "conf_threshold",
            "nms_iou",
            "secondary_dataset_version",
            "text_mix_ratio",
            "hybrid_mode",
        ):
            if data.get(opt_name) is None:
                data.pop(opt_name, None)
        return data


class GenEncodeConfig(BaseModel):
    """Settings for the ``gen_encode`` pre-encoding stage (RUN-1.18, ADR-0032 §1)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split_version_id: str
    image_size: int = Field(default=256, ge=32, le=1024)
    space: Literal["latent", "pixel"] = Field(default="latent")
    cond: Literal["none", "class", "text"] = Field(default="none")
    xdim: int = Field(default=512, ge=64, le=2048)
    batch_size: int = Field(default=8, ge=1, le=64)


QLORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
"""Every linear layer of every block gets a LoRA (ADR-0014 Addendum B rule 6)."""

QLORA_ALGORITHM_VERSION = 1
"""Bumped whenever the QLoRA loop changes what a run with the same config produces."""

QloraTarget = Literal[
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "qkv_proj",
    "gate_up_proj",
]
QWEN3_1_7B_SHAPES: dict[str, tuple[int, int]] = {
    "q_proj": (2048, 2048),
    "k_proj": (2048, 1024),
    "v_proj": (2048, 1024),
    "o_proj": (2048, 2048),
    "gate_proj": (2048, 6144),
    "up_proj": (2048, 6144),
    "down_proj": (6144, 2048),
}
"""Each target's (in, out) in every one of Qwen3-1.7B's 28 blocks, from its config.json."""
QWEN3_1_7B_LAYERS = 28
QLORA_BASE_MB = 1266.0
"""S-12: the 4-bit base on the card, with double quantisation."""
QLORA_NO_DOUBLE_QUANT_MB = 76.0
"""ADR-0014 Q6: double quantisation saves about 0.37 bits on each of about 1.4 B quantised
weights; without it the base is this much larger."""
QLORA_CONTEXT_MB = 90.0
QLORA_MB_PER_TOKEN = 6.2
"""S-12's peak of 4,610 MiB at rank 8, every target and 512 tokens a step, less the base,
the context and the LoRA's own share, spread over the 512 tokens: activations and logits."""


def qlora_trainable(rank: int, targets: Sequence[str]) -> int:
    """A QLoRA's trainable parameters on Qwen3-1.7B: rank × (in + out) per wrapped matrix."""
    per_block = sum(sum(QWEN3_1_7B_SHAPES.get(t, (2048, 2048))) for t in targets)
    return rank * per_block * QWEN3_1_7B_LAYERS


def qlora_estimate_mb(config: "QloraConfig") -> float:
    """ADR-0014 Addendum C Q6: the run's peak on the card, NFR-1 counting. LoRA weights and
    gradients in fp32 and 8-bit AdamW's two moments: 10 bytes a trainable parameter."""
    lora_mb = qlora_trainable(config.rank, config.target_modules) * 10 / 2**20
    base_mb = QLORA_BASE_MB + (0.0 if config.double_quant else QLORA_NO_DOUBLE_QUANT_MB)
    return round(base_mb + QLORA_CONTEXT_MB + lora_mb + QLORA_MB_PER_TOKEN * config.token_budget, 1)


def qlora_estimate_for_model(config: "QloraConfig", models_dir: Path) -> Any:
    """Pre-run VRAM estimate for built-in or external ``llm_base`` models (RUN-1.12.AC2)."""
    import json

    from stratal.pretrained.catalog import get_model, local_path
    from stratal.pretrained.memory_estimate import (
        NFR1_CAP_MB,
        ConfigDims,
        MemoryEstimate,
        estimate_adapter_memory,
    )

    if config.base == "qwen3-1.7b":
        vram = qlora_estimate_mb(config)
        trainable = qlora_trainable(config.rank, config.target_modules)
        base_mb = QLORA_BASE_MB + (0.0 if config.double_quant else QLORA_NO_DOUBLE_QUANT_MB)
        lora_mb = round(trainable * 10 / 2**20, 1)
        act_mb = round(QLORA_MB_PER_TOKEN * config.token_budget, 1)
        fits = vram <= 5.5 * 1024
        suggestions: list[str] = []
        if not fits:
            if config.token_budget > 128:
                suggestions.append(
                    f"Lower token_budget from {config.token_budget} to {config.token_budget // 2}"
                )
            if config.rank > 4:
                suggestions.append(
                    f"Lower LoRA rank from {config.rank} to {max(4, config.rank // 2)}"
                )
            if not config.double_quant:
                suggestions.append("Enable double_quant to save ~76 MiB")
        return MemoryEstimate(
            trainable_parameters=trainable,
            adapter_mb=lora_mb,
            base_mb=base_mb,
            activations_mb=act_mb,
            vram_mb=vram,
            cap_mb=5.5 * 1024,
            fits_nfr1=fits,
            suggestions=tuple(suggestions),
        )

    model = get_model(config.base, models_dir=models_dir)
    folder = local_path(models_dir, config.base)
    cfg_path = folder / "config.json"
    raw: dict[str, Any] = (
        json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    )
    dims = ConfigDims.from_config_json(raw, weights_bytes=model.weights_bytes)
    return estimate_adapter_memory(
        dims,
        role=model.role,
        method="qlora",
        rank=config.rank,
        target_modules=config.target_modules,
        max_tokens=config.max_tokens,
        token_budget=config.token_budget,
        double_quant=config.double_quant,
        cap_mb=NFR1_CAP_MB,
    )


class QloraConfig(BaseModel):
    """Settings for the ``qlora`` stage (LLM-5.1, RUN-1.12, ADR-0014 Addendum B/C).
    Every field is recorded with the run (NFR-4). Supports ``qwen3-1.7b`` and any
    approved external ``llm_base`` model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base: str = Field(
        default="qwen3-1.7b",
        min_length=1,
        max_length=120,
        description="The allow-listed or approved external base (role llm_base), loaded in 4-bit.",
    )
    rank: int = Field(default=8, ge=1, le=64, description="LoRA rank.")
    target_modules: list[QloraTarget] = Field(
        default=list(QLORA_TARGETS),  # a value, not a factory: the schema shows it (UI-2.3)
        min_length=1,
        description="The linear layers in every block that get a LoRA.",
    )
    quant_type: Literal["nf4", "fp4"] = Field(default="nf4", description="The base's 4-bit format.")
    double_quant: bool = Field(
        default=True, description="Quantise the quantisation constants too: about 76 MB less."
    )
    compute_dtype: Literal["bf16", "fp16"] = Field(
        default="bf16", description="The 4-bit layers' compute; fp16 adds a gradient scaler."
    )
    weight_decay: float = Field(default=0.0, ge=0.0, le=0.1, description="AdamW's weight decay.")
    alpha: int = Field(default=16, ge=1, le=256, description="LoRA scaling numerator.")
    dropout: float = Field(default=0.05, ge=0, le=0.5, description="Dropout on LoRA's input.")
    max_tokens: int = Field(
        default=512,
        ge=64,
        le=1024,
        description="A pair rendered longer than this is left out, never cut (rule 2).",
    )
    token_budget: int = Field(
        default=512,
        ge=64,
        le=1024,
        description="Tokens per step: a batch's longest pair times its pairs (rule 8).",
    )
    accumulate: int = Field(default=8, ge=1, le=64, description="Steps per optimizer update.")
    epochs: int = Field(default=1, ge=1, le=10, description="Passes over the train split.")
    learning_rate: float = Field(default=2e-4, gt=0, le=1e-2, description="Peak learning rate.")
    schedule: Literal["constant", "linear", "cosine"] = Field(
        default="cosine", description="After the warm-up: constant, or down to zero."
    )
    warmup_steps: int = Field(
        default=20, ge=0, le=10_000, description="Optimizer updates of linear warm-up."
    )
    seed: int = Field(
        default=0, ge=0, description="Data order, dropout and LoRA's initial weights."
    )
    checkpoint_every_s: int = Field(
        default=300,
        ge=1,
        le=3600,
        description="A checkpoint at each epoch's end and whenever this many seconds pass.",
    )
    algorithm_version: int = Field(
        default=QLORA_ALGORITHM_VERSION, json_schema_extra={"readOnly": True}
    )
    init_from: str | None = Field(
        default=None,
        description="A QLoRA adapter of this base to continue (RUN-1.10.AC4); none starts "
        "from the downloaded base.",
    )

    @field_validator("target_modules")
    @classmethod
    def _targets_once(cls, targets: list[str]) -> list[str]:
        if len(set(targets)) != len(targets):
            raise ValueError("Each target module once.")
        return targets

    @model_validator(mode="after")
    def _budget_holds_a_pair(self) -> "QloraConfig":
        if self.max_tokens > self.token_budget:
            raise ValueError(
                "max_tokens must not exceed token_budget: a pair longer than the budget "
                "could never be batched (rule 8)"
            )
        return self


LORA_ALGORITHM_VERSION = 1
"""Bumped whenever the image LoRA's loop changes what a run with the same config produces."""


class LoraConfig(BaseModel):
    """Settings for an image LoRA of SD 1.5 (IMG-1.2, ADR-0026 rule 12; Addendum A1). Every
    field is recorded with the run (NFR-4). Fixed, not fields: the UNet in fp16 with gradient
    checkpointing, fp16 autocast, 8-bit AdamW, nothing on the text encoder (A2). Each field
    Addendum A added defaults to what the run did before it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base: Literal["sd-1.5"] = Field(
        default="sd-1.5",
        json_schema_extra={"readOnly": True},
        description="The allow-listed base (role image_gen).",
    )
    rank: int = Field(
        default=8, ge=1, le=64, description="LoRA rank (S-15: barely changes time or memory)."
    )
    alpha: int = Field(default=8, ge=1, le=256, description="LoRA's scale is alpha / rank.")
    target_modules: list[Literal["attention", "feed_forward", "resnet_convs"]] = Field(
        default=["attention"],  # a value, not a factory: the schema shows it (UI-2.3)
        min_length=1,
        description="Where LoRA goes in the UNet: attention, feed-forward, ResNet convolutions.",
    )
    size: Literal[512] = Field(
        default=512, json_schema_extra={"readOnly": True}, description="512 only in M14."
    )
    batch_size: int = Field(default=1, ge=1, le=4, description="Images per step.")
    accumulate: int = Field(default=1, ge=1, le=16, description="Steps per optimizer update.")
    epochs: int = Field(default=1, ge=1, le=20, description="Passes over the encoded train rows.")
    learning_rate: float = Field(default=1e-4, ge=1e-6, le=1e-3, description="Peak learning rate.")
    schedule: Literal["constant", "linear", "cosine"] = Field(
        default="constant", description="After the warm-up: constant, or down to zero."
    )
    warmup_steps: int = Field(
        default=0, ge=0, le=10_000, description="Optimizer updates of linear warm-up."
    )
    weight_decay: float = Field(default=0.01, ge=0, le=0.1)
    seed: int | None = Field(
        default=None, ge=0, le=2**31 - 1, description="Drawn and stored when left out."
    )
    checkpoint_every_s: int = Field(
        default=300, ge=60, le=3600, description="A checkpoint whenever this many seconds pass."
    )
    checkpoint_every_steps: int = Field(
        default=500, ge=1, le=100_000, description="And every this many steps."
    )
    validate_every_steps: int = Field(
        default=250, ge=50, le=5_000, description="The fixed validation loss (rule 15)."
    )
    sample_every_steps: int = Field(
        default=500, ge=0, le=10_000, description="4 sample images (rule 16); 0: only at the end."
    )
    algorithm_version: int = Field(
        default=LORA_ALGORITHM_VERSION, json_schema_extra={"readOnly": True}
    )
    init_from: str | None = Field(
        default=None,
        description="An image LoRA of this base to continue (RUN-1.10.AC4); none starts from "
        "the downloaded base.",
    )

    @field_validator("target_modules")
    @classmethod
    def _groups_once(cls, groups: list[str]) -> list[str]:
        if len(set(groups)) != len(groups):
            raise ValueError("Each target group once.")
        return groups


class LoraStageConfig(LoraConfig):
    """What the ``encode`` and ``lora`` stages run: the request resolved (the seed drawn),
    and the split version, which the ``lora`` stage cannot get from ``encode`` (it makes no
    version)."""

    seed: int = Field(ge=0, le=2**31 - 1)  # type: ignore[assignment]
    split_version_id: str


ADAPTER_ALGORITHM_VERSION = 1
"""Bumped whenever the unified pretrained adapter stage changes what a run produces (RUN-1.12)."""


class AdapterConfig(BaseModel):
    """Settings for the unified ``adapter`` stage: LoRA on allow-listed or external
    ``encoder_base``, ``vision_base``, or ``seq2seq_base`` transformers (RUN-1.12, ADR-0034)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base: str = Field(
        min_length=1,
        max_length=120,
        description="Allow-listed or external model name (role encoder_base, vision_base, "
        "or seq2seq_base).",
    )
    rank: int = Field(default=8, ge=1, le=64, description="LoRA rank.")
    alpha: int = Field(default=16, ge=1, le=256, description="LoRA scaling numerator.")
    dropout: float = Field(default=0.05, ge=0.0, le=0.5, description="Dropout on LoRA inputs.")
    target_modules: list[str] | None = Field(
        default=None,
        min_length=1,
        description="Module names to wrap with LoRA; null uses the model family's defaults.",
    )
    epochs: int = Field(default=3, ge=1, le=30, description="Passes over the train split.")
    batch_size: int = Field(default=16, ge=1, le=128, description="Examples per micro-step.")
    accumulate: int = Field(default=1, ge=1, le=64, description="Micro-steps per optimizer step.")
    learning_rate: float = Field(default=2e-4, gt=0.0, le=1e-2, description="Peak learning rate.")
    weight_decay: float = Field(default=0.01, ge=0.0, le=0.2, description="AdamW weight decay.")
    schedule: Literal["constant", "linear", "cosine"] = Field(
        default="cosine", description="Learning rate schedule after warm-up."
    )
    warmup_steps: int = Field(default=20, ge=0, le=10_000, description="Linear warm-up updates.")
    max_tokens: int = Field(
        default=128,
        ge=32,
        le=512,
        description="Maximum sequence length for text encoders / seq2seq models.",
    )
    precision: Literal["bf16", "fp32"] = Field(
        default="bf16", description="Frozen base and autocast precision."
    )
    grad_checkpointing: bool = Field(
        default=False, description="Enable gradient checkpointing to lower activation VRAM."
    )
    grad_clip: float = Field(default=1.0, ge=0.0, le=10.0, description="Max gradient L2 norm.")
    text_column: str | None = Field(
        default=None,
        max_length=128,
        description="For tabular splits with encoder_base: the string feature column to fine-tune.",
    )
    seed: int = Field(default=0, ge=0, le=2**31 - 1, description="Random seed.")
    checkpoint_every_s: int = Field(
        default=300, ge=1, le=3600, description="Periodic checkpoint interval in seconds."
    )
    init_from: str | None = Field(
        default=None,
        pattern=r"^mv_[0-9a-f]{12}$",
        description="An earlier adapter version on the same base to continue (RUN-1.10.AC4).",
    )
    algorithm_version: int = Field(
        default=ADAPTER_ALGORITHM_VERSION, json_schema_extra={"readOnly": True}
    )

    @field_validator("target_modules")
    @classmethod
    def _targets_unique(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and len(set(value)) != len(value):
            raise ValueError("Each target module once.")
        return value


def adapter_estimate_for_model(
    config: AdapterConfig, models_dir: Path, *, num_labels: int = 2
) -> Any:
    """Pre-run VRAM and trainable-parameter estimate for ``AdapterConfig`` (RUN-1.12.AC2)."""
    import json

    from stratal.pretrained.catalog import get_model, local_path
    from stratal.pretrained.families import family_for_model_type
    from stratal.pretrained.memory_estimate import (
        NFR1_CAP_MB,
        ConfigDims,
        estimate_adapter_memory,
    )

    model = get_model(config.base, models_dir=models_dir)
    folder = local_path(models_dir, config.base)
    cfg_path = folder / "config.json"
    raw: dict[str, Any] = (
        json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    )
    dims = ConfigDims.from_config_json(raw, weights_bytes=model.weights_bytes)
    fam = family_for_model_type(dims.model_type) or family_for_model_type(model.family)
    targets = (
        tuple(config.target_modules)
        if config.target_modules
        else (fam.default_targets if fam is not None else ())
    )
    return estimate_adapter_memory(
        dims,
        role=model.role,
        method="lora",
        rank=config.rank,
        target_modules=targets,
        batch_size=config.batch_size,
        max_tokens=config.max_tokens,
        precision=config.precision,
        grad_checkpointing=config.grad_checkpointing,
        num_labels=num_labels,
        cap_mb=NFR1_CAP_MB,
    )


class TrainRequest(BaseModel):
    """``POST /jobs`` with ``kind: train`` (RUN-1.1, ADR-0014 rule 1)."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["train"]
    dataset_version: str = Field(
        description="A split version: of a labelled-images dataset for a network, of a "
        "tabular dataset for a classical model, e.g. ds_f8e67211dd94."
    )
    config: TrainConfig | None = Field(
        default=None, description="A network's run (RUN-1.1). Give this or 'classical'."
    )
    classical: ClassicalConfig | None = Field(
        default=None,
        description="A classical model's run on a tabular split (ML-1.1, ADR-0019 rule 15); "
        "it runs on the CPU queue. Give this, 'config' or 'qlora'.",
    )
    qlora: QloraConfig | None = Field(
        default=None,
        description="QLoRA of an allow-listed LLM on a split of instruction pairs (LLM-5.1, "
        "RUN-1.12); runs on the GPU queue.",
    )
    lora: LoraConfig | None = Field(
        default=None,
        description="An image LoRA of SD 1.5 on a split of image-caption pairs (IMG-1.2, "
        "ADR-0026 rules 9-21): stages encode and lora, on the GPU queue.",
    )

    seq2seq: Seq2SeqConfig | None = Field(
        default=None,
        description="A translation fine-tune: a LoRA of the pulled MarianMT/NLLB/T5/BART base "
        "on a split of parallel text (TRANS-1.2, RUN-1.12): one stage seq2seq, on the GPU queue.",
    )

    adapter: AdapterConfig | None = Field(
        default=None,
        description="LoRA adapter of an encoder_base, vision_base, or seq2seq_base pretrained "
        "transformer (RUN-1.12, ADR-0034): one stage adapter, on the GPU queue.",
    )

    @model_validator(mode="after")
    def _one_kind(self) -> "TrainRequest":
        kinds = (self.config, self.classical, self.qlora, self.lora, self.seq2seq, self.adapter)
        given = [x for x in kinds if x is not None]
        if len(given) != 1:
            raise ValueError(
                "give exactly one of 'config' (a network), 'classical', 'qlora', 'lora', "
                "'seq2seq' and 'adapter'"
            )
        return self
