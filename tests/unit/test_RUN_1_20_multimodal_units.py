"""RUN-1.20 owner unit contract tests: EOS pooling, clamped InfoNCE, and caption decoding."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch

from stratal.eval.multimodal_metrics import (  # noqa: E402
    clamped_contrastive_loss,
    eos_token_indices,
    generate_caption,
)

OWNER = pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="M19 owner unit stub")


@OWNER
def test_RUN_1_20_eos_token_indices_and_clamped_contrastive_loss() -> None:
    toks = torch.tensor([[2, 10, 11, 3, 0, 0], [2, 15, 16, 17, 18, 19]], dtype=torch.long)
    idx = eos_token_indices(toks, eos_id=3, pad_id=0)
    assert idx.tolist() == [3, 5]

    img = torch.eye(4, requires_grad=True)
    txt = torch.eye(4, requires_grad=True)
    huge_scale = torch.tensor(10.0, requires_grad=True)  # exceeds ln(100) ~= 4.6052
    loss, temp = clamped_contrastive_loss(img, txt, huge_scale)
    assert torch.isfinite(loss)
    assert temp == pytest.approx(0.01, rel=1e-4)  # exp(-ln(100)) = 0.01
    loss.backward()


@OWNER
def test_RUN_1_20_generate_caption_stops_at_eos() -> None:
    class _ToyCaptioner(torch.nn.Module):
        def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            cap = inputs["caption"]
            bsz, seq = cap.shape
            logits = torch.full((bsz, seq, 10), -10.0)
            # Predict 5 -> 6 -> 3 (EOS)
            seq_targets = [5, 6, 3, 3, 3, 3]
            for pos in range(seq):
                tgt = seq_targets[min(pos, len(seq_targets) - 1)]
                logits[:, pos, tgt] = 10.0
            return {"caption": logits}

    ids = generate_caption(
        _ToyCaptioner(),
        torch.zeros((3, 16, 16)),
        bos_id=2,
        eos_id=3,
        pad_id=0,
        max_len=8,
        temperature=0.0,
    )
    assert ids == [5, 6]
    assert math.isfinite(1.0)
