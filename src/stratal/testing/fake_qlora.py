# pyright: basic, reportMissingImports=false
# PyTorch, transformers and PEFT are installed only in the worker images.
"""Simple stand-ins for the owner's QLoRA units (LLM-5.1, ADR-0014 Addendum B rule 15).

The ``qlora`` stage calls these until the owner writes the real ones in
``stratal.train.qlora_state`` and ``stratal.train.qlora_eval`` (ADR-0012). They are
deliberately simple, and each says how it falls short of its contract:

- :class:`FakeQloraState` loads the base unquantised in bf16 (no bitsandbytes), on the GPU
  if there is one, with LoRA and plain ``torch.optim.AdamW``; ``close()`` only drops its
  references. Fine for a tiny model in tests; the real 1.7 B base would not fit unquantised.
- :func:`one_pair_batches` puts one pair in each batch, in a seeded order: never more than
  the budget, but it wastes it.
- :func:`batch_mean_loss` averages the model's own per-batch loss, which weighs a short
  answer like a long one: exactly what rule 14 forbids.
- :func:`plain_qlora_oom_error` halves the budget and gives no figures.
"""

import random
from collections.abc import Iterable, Sequence
from typing import Any

from stratal.core.errors import GpuOom
from stratal.train.qlora_eval import AnswerBatch, HeldOutLoss
from stratal.train.qlora_state import QloraOpened, QloraState


class FakeQloraState(QloraState):
    def open(self) -> QloraOpened:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(self.model_dir, dtype=torch.bfloat16).to(
            device
        )
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.config.use_cache = False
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
        trainable = [p for p in model.parameters() if p.requires_grad]
        for parameter in trainable:
            parameter.data = parameter.data.float()
        optimizer = torch.optim.AdamW(
            trainable, lr=self.config.learning_rate, weight_decay=self.config.weight_decay
        )
        self.opened = QloraOpened(
            model=model,
            optimizer=optimizer,
            trainable_parameters=sum(p.numel() for p in trainable),
            total_parameters=sum(p.numel() for p in model.parameters()),
            footprint_mb=model.get_memory_footprint() / 2**20,
        )
        return self.opened

    def close(self) -> None:
        self.opened = None


def one_pair_batches(
    lengths: Sequence[int], budget: int, *, seed: int, epoch: int
) -> list[list[int]]:
    if budget < 1 or any(n < 1 or n > budget for n in lengths):
        raise ValueError("every pair must be 1..budget tokens")
    order = list(range(len(lengths)))
    random.Random(f"{seed}:{epoch}").shuffle(order)
    return [[i] for i in order]


def batch_mean_loss(model: Any, batches: Iterable[AnswerBatch]) -> HeldOutLoss:
    import torch

    was_training = model.training
    model.eval()
    losses: list[float] = []
    tokens = pairs = 0
    with torch.no_grad():
        for batch in batches:
            out = model(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                labels=batch.labels,
            )
            losses.append(float(out.loss))
            tokens += int((batch.labels[:, 1:] != -100).sum())
            pairs += batch.pairs
    model.train(was_training)
    if not losses or tokens == 0:
        raise ValueError("no answer tokens to count")
    return HeldOutLoss(loss=sum(losses) / len(losses), tokens=tokens, pairs=pairs)


def plain_qlora_oom_error(
    *, token_budget: int, max_tokens: int, peak_mb: float, cap_mb: float
) -> GpuOom:
    del max_tokens, peak_mb, cap_mb
    return GpuOom(
        f"Out of GPU memory: reduce token_budget from {token_budget} → {token_budget // 2}.",
        suggested_action=f"Set token_budget to {token_budget // 2} and start the run again.",
    )
