# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the worker images, so the type checker cannot see it here.
"""LLM-5.1: the fakes the ``qlora`` stage calls until the owner's units exist
(``stratal.testing.fake_qlora``) work on a tiny Qwen3 built from a config, on the CPU or
the card. Plumbing, not the owner's units: these must pass.

Marker ``torch``: these run in ``worker-gpu`` (``check.ps1``'s torch step).
"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from stratal.testing.fake_qlora import (  # noqa: E402
    FakeQloraState,
    batch_mean_loss,
    one_pair_batches,
    plain_qlora_oom_error,
)
from stratal.train.config import QloraConfig  # noqa: E402
from stratal.train.qlora_eval import IGNORE, AnswerBatch  # noqa: E402

pytestmark = pytest.mark.torch


@pytest.fixture(scope="module")
def tiny_qwen3(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from transformers import AutoModelForCausalLM, Qwen3Config

    folder = tmp_path_factory.mktemp("tiny-qwen3")
    config = Qwen3Config(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=512,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).save_pretrained(folder)
    return folder


def test_LLM_5_1_fake_state_trains_only_lora_and_the_fake_loss_runs(tiny_qwen3: Path) -> None:
    state = FakeQloraState(model_dir=tiny_qwen3, config=QloraConfig(rank=4, alpha=8))
    opened = state.open()
    model = opened.model
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    device = next(model.parameters()).device
    ids = torch.randint(0, 512, (2, 16), device=device)
    labels = ids.clone()
    labels[:, :8] = IGNORE
    batch = AnswerBatch(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, pairs=2)
    before = batch_mean_loss(model, [batch])
    for _ in range(5):
        model(input_ids=ids, labels=labels).loss.backward()
        opened.optimizer.step()
        opened.optimizer.zero_grad(set_to_none=True)
    after = batch_mean_loss(model, [batch])
    assert (before.tokens, before.pairs) == (16, 2)
    assert after.loss < before.loss
    state.close()
    assert state.opened is None


def test_LLM_5_1_fake_batches_and_oom_error() -> None:
    batches = one_pair_batches([10, 20, 30], 512, seed=1, epoch=0)
    assert sorted(i for b in batches for i in b) == [0, 1, 2]
    assert batches == one_pair_batches([10, 20, 30], 512, seed=1, epoch=0)
    error = plain_qlora_oom_error(token_budget=512, max_tokens=512, peak_mb=1, cap_mb=1)
    assert "512 → 256" in error.detail
