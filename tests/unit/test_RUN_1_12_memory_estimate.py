"""Contract tests for owner unit ``adapter_memory_estimate`` (RUN-1.12.AC2, REG-1.6)."""

import pytest

from stratal.pretrained.memory_estimate import ConfigDims, estimate_adapter_memory

pytestmark = pytest.mark.xfail(strict=True, reason="owner unit stub")


def test_RUN_1_12_memory_estimate_distilbert_fits_nfr1() -> None:
    cfg = {
        "model_type": "distilbert",
        "dim": 768,
        "n_layers": 6,
        "hidden_dim": 3072,
        "n_heads": 12,
        "vocab_size": 30522,
    }
    dims = ConfigDims.from_config_json(cfg, weights_bytes=268_000_000)
    est = estimate_adapter_memory(
        dims,
        role="encoder_base",
        method="lora",
        rank=8,
        target_modules=("q_lin", "k_lin", "v_lin", "out_lin"),
        batch_size=16,
        max_tokens=128,
        num_labels=10,
    )
    assert est.fits_nfr1 is True
    assert est.trainable_parameters > 200_000
    assert 300.0 < est.vram_mb < 3500.0
    assert est.suggestions == ()


def test_RUN_1_12_memory_estimate_refuses_oversized_with_suggestions() -> None:
    cfg = {
        "model_type": "llama",
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "intermediate_size": 14336,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 128256,
    }
    dims = ConfigDims.from_config_json(cfg, weights_bytes=16_000_000_000)
    est = estimate_adapter_memory(
        dims,
        role="llm_base",
        method="qlora",
        rank=16,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        token_budget=1024,
    )
    assert est.fits_nfr1 is False
    assert est.vram_mb > est.cap_mb
    assert len(est.suggestions) >= 1


def test_RUN_1_12_memory_estimate_qwen3_matches_s12_ballpark() -> None:
    cfg = {
        "model_type": "qwen3",
        "hidden_size": 2048,
        "num_hidden_layers": 28,
        "intermediate_size": 6144,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "vocab_size": 151936,
    }
    dims = ConfigDims.from_config_json(cfg, weights_bytes=4_063_515_592)
    est = estimate_adapter_memory(
        dims,
        role="llm_base",
        method="qlora",
        rank=8,
        target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        token_budget=512,
        double_quant=True,
    )
    assert est.fits_nfr1 is True
    assert 4200.0 <= est.vram_mb <= 5000.0
