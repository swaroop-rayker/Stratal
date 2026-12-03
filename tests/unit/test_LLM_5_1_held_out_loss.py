# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the worker images, so the type checker cannot see it here.
"""LLM-5.1.AC1 (ADR-0014 Addendum B rule 14): the held-out loss is the mean cross-entropy
per answer token, checked against values computed by hand on planted logits.

Marker ``torch``: these run in ``worker-gpu`` (``check.ps1``'s torch step).

👤 ``held_out_loss`` is the owner's; strict expected failures until it is written.
"""

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from stratal.train.qlora_eval import IGNORE, AnswerBatch, held_out_loss  # noqa: E402

pytestmark = pytest.mark.torch
OWNER = pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="👤 ADR-0014 B")

# Three-word vocabulary. Each position's logits depend only on that position's token, so
# the expected values can be written out by hand.
LOGITS = {0: [2.0, 0.0, 0.0], 1: [0.0, 1.0, 0.0], 2: [0.0, 0.0, 3.0]}


def _nll(logits: list[float], target: int) -> float:
    return math.log(sum(math.exp(x) for x in logits)) - logits[target]


class PlantedModel(torch.nn.Module):
    """Logits from a fixed table; records the mode and gradient state it was called in."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.calls: list[tuple[bool, bool]] = []

    def forward(self, input_ids: object, attention_mask: object) -> SimpleNamespace:
        del attention_mask
        assert isinstance(input_ids, torch.Tensor)
        self.calls.append((self.training, torch.is_grad_enabled()))
        table = torch.tensor([LOGITS[i] for i in range(3)])
        return SimpleNamespace(logits=table[input_ids] + self.weight * 0)


def _batch(ids: list[list[int]], labels: list[list[int]]) -> AnswerBatch:
    return AnswerBatch(
        input_ids=torch.tensor(ids),
        attention_mask=torch.ones(len(ids), len(ids[0]), dtype=torch.long),
        labels=torch.tensor(labels),
        pairs=len(ids),
    )


@OWNER
def test_LLM_5_1_held_out_loss_is_causal_and_counts_answer_tokens_only() -> None:
    # Positions 0..3, tokens 0,1,2,1. Labels: only positions 2 and 3 are the answer.
    batch = _batch([[0, 1, 2, 1]], [[IGNORE, IGNORE, 2, 1]])
    expected = (_nll(LOGITS[1], 2) + _nll(LOGITS[2], 1)) / 2
    result = held_out_loss(PlantedModel(), [batch])
    assert result.loss == pytest.approx(expected, abs=1e-6)
    assert (result.tokens, result.pairs) == (2, 1)


@OWNER
def test_LLM_5_1_held_out_loss_weighs_every_token_once_across_batches() -> None:
    one = _batch([[0, 0]], [[IGNORE, 0]])  # one answer token
    three = _batch([[1, 2, 0, 1]], [[IGNORE, 2, 0, 1]])  # three answer tokens
    per_token = [_nll(LOGITS[0], 0), _nll(LOGITS[1], 2), _nll(LOGITS[2], 0), _nll(LOGITS[0], 1)]
    result = held_out_loss(PlantedModel(), [one, three])
    assert result.loss == pytest.approx(sum(per_token) / 4, abs=1e-6)
    mean_of_batches = (per_token[0] + sum(per_token[1:]) / 3) / 2
    assert result.loss != pytest.approx(mean_of_batches, abs=1e-6)
    assert (result.tokens, result.pairs) == (4, 2)


@OWNER
def test_LLM_5_1_held_out_loss_runs_in_eval_mode_without_gradients_and_restores_mode() -> None:
    model = PlantedModel()
    model.train()
    held_out_loss(model, [_batch([[0, 1]], [[IGNORE, 1]])])
    assert model.calls and all(call == (False, False) for call in model.calls)
    assert model.training


@OWNER
def test_LLM_5_1_held_out_loss_refuses_when_nothing_counts() -> None:
    with pytest.raises(ValueError):
        held_out_loss(PlantedModel(), [_batch([[0, 1]], [[IGNORE, IGNORE]])])
    with pytest.raises(ValueError):
        held_out_loss(PlantedModel(), [])
