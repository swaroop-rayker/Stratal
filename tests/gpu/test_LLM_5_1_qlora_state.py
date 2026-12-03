# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the GPU image, so the type checker cannot see it here.
"""LLM-5.1 and RUN-1.4 (ADR-0014 Addendum B rule 7) on the real card: the 4-bit base with
LoRA as S-12 measured it, and an unload back to the baseline.

A tiny Qwen3 is built from a config with random weights and saved to a temporary folder,
so nothing is downloaded. Strict expected failures until the owner writes
``QloraState.open`` and ``close`` (ADR-0012). Run in the GPU image:

    docker compose run --rm --no-deps worker-gpu pytest -q -m gpu tests/gpu
"""

from pathlib import Path

import pytest

from stratal.train.config import QloraConfig
from stratal.train.qlora_state import QloraState

pytestmark = pytest.mark.gpu
OWNER = pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="👤 ADR-0014 B")


@pytest.fixture(scope="module")
def tiny_qwen3(tmp_path_factory: pytest.TempPathFactory) -> Path:
    import torch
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


@OWNER
def test_LLM_5_1_open_loads_4bit_with_bf16_embeddings_and_fp32_lora(tiny_qwen3: Path) -> None:
    import bitsandbytes as bnb
    import torch

    from stratal.label.hf import set_vram_cap

    set_vram_cap(0.85)
    state = QloraState(model_dir=tiny_qwen3, config=QloraConfig(rank=4, alpha=8))
    opened = state.open()
    try:
        model = opened.model
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        assert trainable and all("lora_" in n for n, _ in trainable)
        assert all(p.dtype == torch.float32 for _, p in trainable)
        assert opened.trainable_parameters == sum(p.numel() for _, p in trainable)
        assert model.get_input_embeddings().weight.dtype == torch.bfloat16
        assert any(isinstance(m, bnb.nn.Linear4bit) for m in model.modules())
        assert isinstance(opened.optimizer, bnb.optim.AdamW8bit)
        assert model.is_gradient_checkpointing and model.config.use_cache is False
        targets = {n.split(".")[-1] for n, m in model.named_modules() if hasattr(m, "lora_A")}
        assert targets == set(state.targets)
    finally:
        state.close()


@OWNER
def test_LLM_5_1_same_seed_same_lora_weights(tiny_qwen3: Path) -> None:
    from peft.utils import get_peft_model_state_dict

    weights = []
    for _ in range(2):
        state = QloraState(model_dir=tiny_qwen3, config=QloraConfig(rank=4, alpha=8, seed=3))
        opened = state.open()
        weights.append({k: v.cpu() for k, v in get_peft_model_state_dict(opened.model).items()})
        state.close()
    assert weights[0].keys() == weights[1].keys()
    assert all((weights[0][k] == weights[1][k]).all() for k in weights[0])


@OWNER
def test_LLM_5_1_close_after_training_returns_to_baseline(tiny_qwen3: Path) -> None:
    import torch

    baseline = torch.cuda.memory_allocated()
    state = QloraState(model_dir=tiny_qwen3, config=QloraConfig(rank=4, alpha=8))
    opened = state.open()
    ids = torch.randint(0, 512, (2, 64), device="cuda")
    for _ in range(3):
        loss = opened.model(input_ids=ids, labels=ids).loss
        loss.backward()
        opened.optimizer.step()
        opened.optimizer.zero_grad(set_to_none=False)
    del opened, loss
    state.close()
    state.close()  # harmless twice
    assert state.opened is None
    assert abs(torch.cuda.memory_allocated() - baseline) <= 2**20
