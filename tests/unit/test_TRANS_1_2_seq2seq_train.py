# pyright: basic, reportMissingImports=false
"""TRANS-1.2: which pairs each step sees, and one training loop for both seq2seq kinds.

Owner units (ADR-0028 rule 41). :func:`step_pairs` is pure and runs everywhere; the loop
needs PyTorch and runs in the worker image on the CPU with a tiny model.
"""

import random
from typing import Any

import pytest

from stratal.translate.seq2seq_train import (
    Seq2SeqOutOfMemory,
    StepReport,
    step_pairs,
    train_seq2seq_lora_steps,
)

xfail_unit = pytest.mark.xfail(raises=NotImplementedError, strict=True)


@xfail_unit
def test_TRANS_1_2_step_pairs_epochs_and_seed() -> None:
    first = [step_pairs(s, batch_size=4, rows=10, seed=3) for s in range(2)]
    order = list(range(10))
    random.Random("seq2seq:3:0").shuffle(order)
    assert first == [order[0:4], order[4:8]]
    again = step_pairs(2, batch_size=4, rows=10, seed=3)  # epoch 1, two leftover rows dropped
    order1 = list(range(10))
    random.Random("seq2seq:3:1").shuffle(order1)
    assert again == order1[0:4]
    assert step_pairs(0, batch_size=4, rows=10, seed=4) != first[0]


@xfail_unit
def test_TRANS_1_2_step_pairs_refuses_bad_input() -> None:
    for kwargs in ({"batch_size": 0, "rows": 4}, {"batch_size": 5, "rows": 4}):
        with pytest.raises(ValueError):
            step_pairs(0, seed=1, **kwargs)
    with pytest.raises(ValueError):
        step_pairs(-1, batch_size=1, rows=4, seed=1)


def _tiny() -> tuple[Any, Any, Any]:
    torch = pytest.importorskip("torch")

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(20, 8)
            self.drop = torch.nn.Dropout(0.3)
            self.out = torch.nn.Linear(8, 20)

        def forward(self, input_ids: Any, attention_mask: Any, labels: Any) -> Any:
            logits = self.out(self.drop(self.emb(input_ids)))
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, 20), labels.reshape(-1), ignore_index=-100
            )
            return type("Out", (), {"loss": loss})()

    torch.manual_seed(0)
    model = Tiny()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    data = torch.randint(1, 20, (12, 6))

    def batch_of(indices: list[int]) -> dict[str, Any]:
        ids = data[indices]
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.flip(1)}

    return model, optimizer, batch_of


def _run(start: int = 0, stop: int = 6, **kw: Any) -> tuple[Any, list[StepReport], Any]:
    model, optimizer, batch_of = _tiny()
    reports: list[StepReport] = []
    done = train_seq2seq_lora_steps(
        model,
        optimizer,
        batch_of,
        start,
        stop,
        rows=12,
        batch_size=4,
        seed=7,
        lr_at=lambda s: 0.01 * (s + 1),
        on_step=reports.append,
        should_stop=kw.pop("should_stop", lambda: False),
        **kw,
    )
    return done, reports, optimizer


@pytest.mark.torch
@xfail_unit
def test_TRANS_1_2_loop_trains_reports_and_repeats() -> None:
    done, reports, optimizer = _run()
    assert done.next_step == 6 and not done.stopped and len(done.losses) == 6
    assert [r.step for r in reports] == list(range(6))
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.06)
    assert done.losses[-1] < done.losses[0]
    again, _, _ = _run()
    assert again.losses == pytest.approx(done.losses, abs=1e-6)


@pytest.mark.torch
@xfail_unit
def test_TRANS_1_2_loop_stops_after_a_step_and_resumes_the_same() -> None:
    calls = iter([False, False, True])
    done, _, _ = _run(should_stop=lambda: next(calls))
    assert done.stopped and done.next_step == 3 and len(done.losses) == 3
    whole, _, _ = _run()
    assert done.losses == pytest.approx(whole.losses[:3], abs=1e-6)


@pytest.mark.torch
@xfail_unit
def test_TRANS_1_2_loop_custom_loss_bad_loss_and_memory() -> None:
    torch = pytest.importorskip("torch")
    done, _, _ = _run(stop=2, loss_of=lambda m, b: m(**b).loss * 2)
    assert len(done.losses) == 2
    with pytest.raises(FloatingPointError):
        _run(stop=2, loss_of=lambda m, b: m(**b).loss * float("nan"))

    def oom(m: Any, b: Any) -> Any:
        raise torch.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(Seq2SeqOutOfMemory) as caught:
        _run(start=2, stop=4, loss_of=oom)
    assert caught.value.step == 2
    with pytest.raises(ValueError):
        _run(start=4, stop=2)
