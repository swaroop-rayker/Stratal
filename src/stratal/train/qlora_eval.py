# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the worker images.
"""The held-out loss of a QLoRA run, base against adapter (LLM-5.1.AC1).

Owner unit (ADR-0012, ADR-0014 Addendum B rules 14 and 15): :func:`held_out_loss`, written
by the agent at the owner's request on 2026-12-03 ("You write them"), to its contract.

The stage renders each test-split pair with the model's own template, tokenizes it, and
masks every label outside the answer with ``IGNORE`` (rule 4). It then calls
:func:`held_out_loss` twice on the same batches: with the adapter disabled (the base)
before the first step, and with it after the last.

PyTorch is installed only in the worker images, so this module imports it inside the
function; tensors are typed ``Any``.

Tests: ``tests/unit/test_LLM_5_1_held_out_loss.py`` (marker ``torch``).
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

IGNORE = -100
"""A label that counts for nothing: the user's turn, the template, padding (HF's convention)."""


@dataclass(frozen=True)
class AnswerBatch:
    """Padded pairs, as the stage builds them (rule 4)."""

    input_ids: Any
    """``LongTensor`` [batch, length]."""
    attention_mask: Any
    """``LongTensor`` [batch, length]: 1 for a token, 0 for padding."""
    labels: Any
    """``LongTensor`` [batch, length]: the token itself where it is part of the answer
    (including the closing ``<|im_end|>``), ``IGNORE`` everywhere else."""
    pairs: int


@dataclass(frozen=True)
class HeldOutLoss:
    loss: float
    """Mean cross-entropy, in nats, per answer token."""
    tokens: int
    """Answer tokens counted."""
    pairs: int


def held_out_loss(model: Any, batches: Iterable[AnswerBatch]) -> HeldOutLoss:
    """The mean cross-entropy per answer token over every batch (rule 14).

    ``model(input_ids=..., attention_mask=...)`` returns an object whose ``logits`` are
    [batch, length, vocabulary].

    Must satisfy:

    1. Causal: the logits at position ``t`` predict the label at ``t + 1``. Position 0's
       label is never predicted, and the last position's logits predict nothing.
    2. Only labels other than ``IGNORE`` count.
    3. Sums the per-token cross-entropy (computed in float32) over every batch and divides
       once by the total of tokens counted: a long answer weighs more than a short one.
       It does **not** average the model's own per-batch ``loss``.
    4. Runs with the model in eval mode and without gradients; afterwards the model is in
       the mode it was in before.
    5. ``pairs`` is the sum of the batches' ``pairs``; ``tokens`` the number counted.
    6. Raises ``ValueError`` when no token counts (no batches, or every label ignored).
    """
    import torch
    import torch.nn.functional as functional

    was_training = model.training
    model.eval()  # rule 4: no dropout in LoRA while measuring
    total = 0.0
    tokens = pairs = 0
    try:
        with torch.no_grad():
            for batch in batches:
                pairs += batch.pairs
                logits = model(
                    input_ids=batch.input_ids, attention_mask=batch.attention_mask
                ).logits
                # Rule 1: position t's logits predict the label at t + 1.
                labels = batch.labels[:, 1:].to(logits.device)
                counted = labels != IGNORE  # rule 2
                n = int(counted.sum())
                if n == 0:
                    continue
                # Select the counted positions before going to float32: a full
                # [batch, length, 151,936] copy in fp32 would cost hundreds of MB.
                chosen = logits[:, :-1][counted].float()
                loss = functional.cross_entropy(chosen, labels[counted], reduction="sum")
                total += float(loss.double())  # rule 3: summed here, divided once below
                tokens += n
    finally:
        model.train(was_training)
    if tokens == 0:
        raise ValueError("no answer tokens to measure: every label is ignored, or no batches")
    return HeldOutLoss(loss=total / tokens, tokens=tokens, pairs=pairs)
