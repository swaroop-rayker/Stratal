# pyright: basic, reportMissingImports=false
"""Contract tests for owner unit ``adapter_train_and_head`` (RUN-1.12, RUN-1.13)."""

import pytest

pytestmark = [pytest.mark.torch, pytest.mark.xfail(strict=True, reason="owner unit stub")]


def test_RUN_1_13_builder_lora_refuses_small_model() -> None:
    import torch.nn as nn

    from stratal.train.adapter_core import attach_builder_lora

    tiny = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    with pytest.raises(ValueError, match=r"1,000,000|1 M"):
        attach_builder_lora(tiny, total_parameters=sum(p.numel() for p in tiny.parameters()))


def test_RUN_1_13_builder_lora_keeps_base_weights_unchanged() -> None:
    import torch
    import torch.nn as nn

    from stratal.train.adapter_core import (
        adapter_train_step,
        attach_builder_lora,
        verify_base_weights_unchanged,
    )

    class BigModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(1024, 1024)
            self.head = nn.Linear(1024, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(torch.relu(self.fc1(x)))

    model = BigModel()
    total = sum(p.numel() for p in model.parameters())
    assert total > 1_000_000

    attached = attach_builder_lora(model, total_parameters=total, rank=4, alpha=8, reset_head=False)
    assert attached.trainable_parameters < total * 0.1
    optimizer = torch.optim.AdamW(
        [p for p in attached.model.parameters() if p.requires_grad], lr=1e-2
    )
    x = torch.randn(4, 1024)
    y = torch.tensor([0, 1, 2, 3])
    loss, grad_norm = adapter_train_step(
        attached.model,
        optimizer,
        lambda m, b: nn.functional.cross_entropy(m(b[0]), b[1]),
        (x, y),
    )
    assert loss > 0.0
    assert grad_norm >= 0.0
    assert verify_base_weights_unchanged(attached.model, attached.base_fingerprint) is True
