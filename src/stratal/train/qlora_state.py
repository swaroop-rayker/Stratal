# pyright: basic, reportMissingImports=false
# PyTorch, transformers, PEFT and bitsandbytes are installed only in the GPU image.
"""QLoRA on the card: the base in 4-bit with LoRA, its batches, and out of memory (LLM-5.1).

Owner units (ADR-0012, ADR-0014 Addendum B rule 15), written by the agent at the owner's
request on 2026-12-03 ("You write them"), to the contracts below:

- :meth:`QloraState.open` and :meth:`QloraState.close`: the VRAM handling (rule 7,
  RUN-1.4);
- :func:`token_batches`: the batching (rule 8);
- :func:`qlora_oom_error`: out of memory (rule 9, RUN-1.5).

What spike S-12 found and these contracts build on: the 4-bit base takes 1,266 MiB;
512 tokens a step at rank 8 peak at 4,610 MiB (NFR-1 counting) when the embeddings stay
bf16, 5,270 MiB when PEFT's ``prepare_model_for_kbit_training`` casts them to fp32. The
vocabulary's logits (151,936 per token) are what grows with the batch, so the batch is
measured in tokens.

PyTorch, transformers, PEFT and bitsandbytes are installed only in the GPU image, so this
module imports them inside ``open`` and ``close``; the model and optimizer are typed ``Any``.

Tests: ``tests/unit/test_LLM_5_1_token_batches.py`` and
``tests/unit/test_LLM_5_1_qlora_oom.py`` (dev), ``tests/gpu/test_LLM_5_1_qlora_state.py``
(the card, a tiny Qwen3 built from a config, no download).
"""

import gc
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stratal.core.errors import GpuOom
from stratal.train.config import QloraConfig

MIN_BUDGET = 64
"""The smallest ``token_budget`` a config allows (``QloraConfig``)."""


@dataclass
class QloraOpened:
    """What :meth:`QloraState.open` hands the stage."""

    model: Any
    """The PEFT model: the 4-bit base with LoRA on every target, in train mode, on cuda:0."""
    optimizer: Any
    """bitsandbytes' ``AdamW8bit`` over the trainable (LoRA) parameters only."""
    trainable_parameters: int
    total_parameters: int
    footprint_mb: float
    """The model's memory on the card after loading, in MiB (``get_memory_footprint``)."""
    scaler: Any = None
    """``torch.amp.GradScaler("cuda")`` when ``compute_dtype`` is fp16 (Addendum C Q3);
    ``None`` with bf16, which needs none."""


class QloraState:
    """The base, its LoRA and the optimizer, as one thing loaded and unloaded (RUN-1.4).

    The constructor is plumbing. ``open()`` and ``close()`` are the owner's.

    ``open()`` must satisfy (ADR-0014 Addendum B rule 7):

    1. Loads the base from ``model_dir`` (a pulled, verified folder) with
       ``AutoModelForCausalLM.from_pretrained`` and a ``BitsAndBytesConfig`` of
       ``load_in_4bit`` and ``config``'s ``quant_type``, ``double_quant`` and
       ``compute_dtype`` (Addendum C Q1; by default ``nf4``, on and bf16), with
       ``device_map={"": 0}`` and ``dtype=torch.bfloat16``, so the weights go straight
       to the card and never wait whole in host memory.
    2. Does **not** call PEFT's ``prepare_model_for_kbit_training``. Every base parameter
       has ``requires_grad`` False; the embeddings and norms stay bf16.
    3. Turns on gradient (activation) checkpointing on every layer (``use_reentrant=False``) and
       ``enable_input_require_grads``; sets ``config.use_cache`` to False.
    4. Calls ``torch.manual_seed(config.seed)`` just before attaching the LoRA, so two
       opens with the same seed start from identical LoRA weights.
    5. Attaches a ``LoraConfig(r=config.rank, lora_alpha=config.alpha,
       lora_dropout=config.dropout, target_modules=list(config.target_modules), bias="none",
       task_type="CAUSAL_LM")`` with ``get_peft_model``. Only LoRA parameters are trainable,
       and each is fp32.
    6. Builds ``bitsandbytes.optim.AdamW8bit`` over exactly the trainable parameters, with
       ``lr=config.learning_rate`` and ``weight_decay=config.weight_decay`` (0 by default);
       with fp16 compute, also a ``torch.amp.GradScaler("cuda")`` (Addendum C Q3).
    7. Records the baseline (``torch.cuda.memory_allocated()``) before loading anything,
       for ``close()``.
    8. Returns a :class:`QloraOpened`; also keeps it as ``self.opened``.
    9. Lets ``torch.OutOfMemoryError`` propagate: the stage turns it into
       :func:`qlora_oom_error`.

    ``close()`` must satisfy:

    1. Every trainable parameter's gradient is set to ``None``.
    2. The optimizer's state is emptied.
    3. ``self.opened`` becomes ``None``; the caller holds no other reference.
    4. After garbage collection and ``torch.cuda.empty_cache()``,
       ``torch.cuda.memory_allocated()`` is back at the baseline of rule 7, within 1 MiB
       (RUN-1.4.AC1).
    5. Calling it twice, or before ``open()``, is harmless.
    """

    def __init__(self, *, model_dir: Path, config: QloraConfig) -> None:
        self.model_dir = model_dir
        self.config = config
        self.targets = tuple(config.target_modules)
        self.opened: QloraOpened | None = None
        self.baseline_bytes: int | None = None

    def open(self) -> QloraOpened:
        if self.opened is not None:
            return self.opened
        import bitsandbytes as bnb
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        # Rule 7: what close() must come back to, measured before anything is loaded.
        self.baseline_bytes = torch.cuda.memory_allocated()
        compute = torch.float16 if self.config.compute_dtype == "fp16" else torch.bfloat16
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=self.config.quant_type,
            bnb_4bit_use_double_quant=self.config.double_quant,
            bnb_4bit_compute_dtype=compute,
        )
        # Rule 1: each tensor goes to the card as it is read and is quantised there.
        model = AutoModelForCausalLM.from_pretrained(
            self.model_dir,
            quantization_config=quantization,
            device_map={"": 0},
            dtype=torch.bfloat16,
        )
        # Rule 2: freeze the base where it is. prepare_model_for_kbit_training would cast
        # the embeddings and norms to fp32 (S-12: +660 MiB, 27 % slower, no better loss).
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        # Rule 3: recompute activations in the backward pass. The inputs to the first
        # block must require a gradient, or nothing upstream of a frozen embedding would
        # reach the LoRA layers through the checkpointed blocks.
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
        model.config.use_cache = False
        # Rule 4: LoRA's A matrices are drawn from the generator; seed it just before.
        torch.manual_seed(self.config.seed)
        model = get_peft_model(
            model,
            LoraConfig(
                r=self.config.rank,
                lora_alpha=self.config.alpha,
                lora_dropout=self.config.dropout,
                target_modules=list(self.targets),
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
        # Rule 5: only LoRA trains, in fp32 (PEFT already upcasts adapters; make sure).
        trainable = [p for p in model.parameters() if p.requires_grad]
        for parameter in trainable:
            if parameter.dtype != torch.float32:
                parameter.data = parameter.data.float()
        # Rule 6: 8-bit moments for exactly those parameters.
        optimizer = bnb.optim.AdamW8bit(
            trainable, lr=self.config.learning_rate, weight_decay=self.config.weight_decay
        )
        self.opened = QloraOpened(
            model=model,
            optimizer=optimizer,
            trainable_parameters=sum(p.numel() for p in trainable),
            total_parameters=sum(p.numel() for p in model.parameters()),
            footprint_mb=model.get_memory_footprint() / 2**20,
            scaler=torch.amp.GradScaler("cuda") if self.config.compute_dtype == "fp16" else None,
        )
        return self.opened

    def close(self) -> None:
        opened, self.opened = self.opened, None  # rule 3 first: this object pins nothing now
        if opened is None:
            return
        import torch

        model, optimizer = opened.model, opened.optimizer
        del opened
        for parameter in model.parameters():  # rule 1
            parameter.grad = None
        optimizer.zero_grad(set_to_none=True)
        optimizer.state.clear()  # rule 2: the 8-bit moments and their quantisation maps
        optimizer.param_groups.clear()  # a scheduler still holding it would pin the LoRA
        del model, optimizer
        gc.collect()
        torch.cuda.empty_cache()  # rule 4 is checked by the caller's VRAM manager and tests


def token_batches(lengths: Sequence[int], budget: int, *, seed: int, epoch: int) -> list[list[int]]:
    """One epoch's batches of pair indices, by token budget (ADR-0014 Addendum B rule 8).

    ``lengths[i]`` is pair ``i``'s rendered length in tokens. A batch costs its longest
    pair times its number of pairs (they are padded to the longest).

    Must satisfy:

    1. The batches, concatenated, are a permutation of ``range(len(lengths))``: every
       index exactly once.
    2. That permutation depends only on ``(seed, epoch)`` and ``len(lengths)``, and two
       different epochs give different permutations (for more than a few pairs).
    3. Batches are cut greedily in that order, never re-sorted: a batch takes the next
       index while ``max(lengths in it) * count <= budget``; the first index that would
       break this starts the next batch. So every batch except the last is full in that
       sense: adding the next batch's first index would exceed the budget.
    4. No batch exceeds the budget.
    5. The same arguments give the same batches, in any process (a resume rebuilds an
       epoch from them).
    6. Raises ``ValueError`` when ``budget < 1``, when any length is below 1, or when a
       single pair is longer than ``budget`` (the stage leaves those out first, rule 2).
    7. Empty ``lengths`` gives ``[]``.
    """
    if budget < 1:
        raise ValueError(f"token budget must be at least 1, got {budget}")
    for index, length in enumerate(lengths):
        if length < 1:
            raise ValueError(f"pair {index} has {length} tokens; every pair has at least 1")
        if length > budget:
            raise ValueError(
                f"pair {index} has {length} tokens, over the budget of {budget}: "
                "leave it out before batching (rule 2)"
            )
    # Rules 2 and 5: random.Random seeded with a string is the same in every process
    # (it hashes the string with SHA-512, not with Python's per-process hash).
    order = list(range(len(lengths)))
    random.Random(f"qlora:{seed}:{epoch}").shuffle(order)
    # Rule 3: cut greedily in that order. A batch is padded to its longest pair, so its
    # cost is longest × count; the next pair joins only if that stays within the budget.
    batches: list[list[int]] = []
    current: list[int] = []
    longest = 0
    for index in order:
        length = lengths[index]
        if current and max(longest, length) * (len(current) + 1) > budget:
            batches.append(current)
            current, longest = [], 0
        current.append(index)
        longest = max(longest, length)
    if current:
        batches.append(current)
    return batches


def qlora_oom_error(*, token_budget: int, max_tokens: int, peak_mb: float, cap_mb: float) -> GpuOom:
    """The typed error a QLoRA run fails with after running out of VRAM (RUN-1.5, rule 9).

    The run never lowers its own budget: that would change the result (ADR-0014 rule 10).

    Must satisfy:

    1. Returns (does not raise) a :class:`~stratal.core.errors.GpuOom`.
    2. The suggestion is ``token_budget // 2``, when that is at least ``MIN_BUDGET``.
       Its message contains ``"reduce token_budget from <budget> → <suggested>"``, and its
       ``suggested_action`` tells the person to set ``token_budget`` to it, and also
       ``max_tokens`` to it when ``max_tokens`` is larger, then start the run again.
    3. Without a suggestion (the budget is already below ``2 * MIN_BUDGET``), the message
       says even the smallest budget does not fit, and ``suggested_action`` says to close
       whatever else uses the card and try again.
    4. The detail gives ``peak_mb`` and ``cap_mb`` in GB to one decimal (MB / 1024), as
       :func:`stratal.train.memory.training_oom_error` does.
    """
    figures = f"peak {peak_mb / 1024:.1f} GB against a cap of {cap_mb / 1024:.1f} GB"
    suggested = token_budget // 2
    if suggested < MIN_BUDGET:
        return GpuOom(
            f"Out of GPU memory at {token_budget} tokens a step ({figures}); "
            f"no budget below {MIN_BUDGET} tokens is allowed.",
            suggested_action="Close whatever else uses the GPU (chat, another job), "
            "then start the run again.",
        )
    also = f" and max_tokens to {suggested}" if max_tokens > suggested else ""
    return GpuOom(
        f"Out of GPU memory at {token_budget} tokens a step ({figures}): "
        f"reduce token_budget from {token_budget} → {suggested}.",
        suggested_action=f"Set token_budget to {suggested}{also}, then start the run again.",
    )
