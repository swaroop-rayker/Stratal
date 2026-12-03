"""QLoRA on the card: the base in 4-bit with LoRA, its batches, and out of memory (LLM-5.1).

Owner units (ADR-0012, ADR-0014 Addendum B rule 15). The agent wrote the stubs, the
contracts below and the tests; the owner writes the bodies marked
``raise NotImplementedError``:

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
module imports none of them at the top; the model and optimizer are typed ``Any``.

Tests: ``tests/unit/test_LLM_5_1_token_batches.py`` and
``tests/unit/test_LLM_5_1_qlora_oom.py`` (dev), ``tests/gpu/test_LLM_5_1_qlora_state.py``
(the card, a tiny Qwen3 built from a config, no download).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stratal.core.errors import GpuOom
from stratal.train.config import QLORA_TARGETS, QloraConfig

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


class QloraState:
    """The base, its LoRA and the optimizer, as one thing loaded and unloaded (RUN-1.4).

    The constructor is plumbing. ``open()`` and ``close()`` are the owner's.

    ``open()`` must satisfy (ADR-0014 Addendum B rule 7):

    1. Loads the base from ``model_dir`` (a pulled, verified folder) with
       ``AutoModelForCausalLM.from_pretrained`` and a ``BitsAndBytesConfig`` of
       ``load_in_4bit``, ``nf4``, double quantisation and bf16 compute, with
       ``device_map={"": 0}`` and ``dtype=torch.bfloat16``, so the weights go straight
       to the card and never wait whole in host memory.
    2. Does **not** call PEFT's ``prepare_model_for_kbit_training``. Every base parameter
       has ``requires_grad`` False; the embeddings and norms stay bf16.
    3. Turns on gradient checkpointing (``use_reentrant=False``) and
       ``enable_input_require_grads``; sets ``config.use_cache`` to False.
    4. Calls ``torch.manual_seed(config.seed)`` just before attaching the LoRA, so two
       opens with the same seed start from identical LoRA weights.
    5. Attaches a ``LoraConfig(r=config.rank, lora_alpha=config.alpha,
       lora_dropout=config.dropout, target_modules=list(QLORA_TARGETS), bias="none",
       task_type="CAUSAL_LM")`` with ``get_peft_model``. Only LoRA parameters are trainable,
       and each is fp32.
    6. Builds ``bitsandbytes.optim.AdamW8bit`` over exactly the trainable parameters, with
       ``lr=config.learning_rate`` and ``weight_decay=0``.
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
        self.targets = QLORA_TARGETS
        self.opened: QloraOpened | None = None
        self.baseline_bytes: int | None = None

    def open(self) -> QloraOpened:
        raise NotImplementedError("LLM-5.1: QloraState.open is the owner's to write")

    def close(self) -> None:
        raise NotImplementedError("LLM-5.1: QloraState.close is the owner's to write")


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
    raise NotImplementedError("LLM-5.1: token_batches is the owner's to write")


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
    raise NotImplementedError("LLM-5.1: qlora_oom_error is the owner's to write")
