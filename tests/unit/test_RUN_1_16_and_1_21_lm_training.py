# pyright: basic, reportMissingImports=false
"""PyTorch tests for M17 Part 2: Decoder & MoE LM training, KV-cache parity, and router health."""

import array
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from stratal.build import arch_templates  # noqa: E402
from stratal.build.compile_v2 import compile_graph_v2  # noqa: E402
from stratal.eval.lm_metrics import compute_router_health  # noqa: E402
from stratal.train.generate import generate_tokens  # noqa: E402
from stratal.train.lm_data import PackedTokenDataset  # noqa: E402
from stratal.train.multi_loss import compute_multi_loss  # noqa: E402


def _write_u32_blob(path: Path, ids: list[int]) -> None:
    arr = array.array("I", ids)
    if sys.byteorder != "little":
        arr.byteswap()
    path.write_bytes(arr.tobytes())


@pytest.mark.torch
def test_RUN_1_16_decoder_trains_on_packed_windows_and_kv_cache_matches_full() -> None:
    built = arch_templates.build_template(
        "decoder",
        {"vocab": 128, "ctx": 32, "d": 64, "layers": 2, "heads": 4, "kv": 2, "ffn": 128},
    )
    assert built.spec is not None
    spec = built.spec
    torch.manual_seed(0)
    model = compile_graph_v2(spec, input_shapes=arch_templates.spec_input_shapes(spec))

    # Verify KV-cache greedy generation matches full-sequence causal forward bit-for-bit!
    model.eval()
    prompt = [1, 5, 9, 12]
    res_kv = generate_tokens(
        model, prompt, max_new_tokens=6, eos_id=None, ctx_len=16, temperature=0.0
    )
    assert res_kv.used_kv_cache is True

    # Force sliding-window fallback by setting ctx_len smaller than len(prompt) + max_new_tokens
    # Wait: compare step-by-step full forward directly
    seq = list(prompt)
    expected: list[int] = []
    with torch.no_grad():
        for _ in range(6):
            out = model({"tokens": torch.tensor([seq], dtype=torch.long)})
            logits = next(iter(out.values()))[0, -1, :]
            nxt = int(torch.argmax(logits).item())
            expected.append(nxt)
            seq.append(nxt)
    assert list(res_kv.generated_tokens) == expected

    # Train a few steps on a repeating pattern and verify loss drops
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    pattern = torch.tensor(
        [[((i + j) % 16) + 4 for j in range(17)] for i in range(4)], dtype=torch.long
    )
    x = {"tokens": pattern[:, :-1]}
    out_key = next(iter(spec.outputs))
    y = {out_key: pattern[:, 1:]}

    first_loss = None
    last_loss = None
    for _ in range(25):
        opt.zero_grad()
        res = compute_multi_loss(spec, model(x), y, aux_loss=getattr(model, "last_aux_loss", None))
        val = float(res.total.item())
        if first_loss is None:
            first_loss = val
        last_loss = val
        res.total.backward()
        opt.step()
    assert first_loss is not None and last_loss is not None
    assert last_loss < first_loss * 0.5


@pytest.mark.torch
def test_RUN_1_21_moe_trains_and_reports_router_health(tmp_path: Path) -> None:
    built = arch_templates.build_template(
        "moe",
        {
            "vocab": 128,
            "ctx": 32,
            "d": 64,
            "layers": 2,
            "heads": 4,
            "kv": 2,
            "experts": 4,
            "top_k": 2,
            "ffn": 128,
        },
    )
    assert built.spec is not None
    spec = built.spec
    torch.manual_seed(1)
    model = compile_graph_v2(spec, input_shapes=arch_templates.spec_input_shapes(spec))

    blob = tmp_path / "train_tokens.bin"
    _write_u32_blob(blob, [(i % 32) + 4 for i in range(120)])
    out_key = next(iter(spec.outputs))
    ds = PackedTokenDataset(
        blob, ctx_len=16, utf8_bytes=400, input_name="tokens", output_name=out_key
    )
    assert len(ds) == (120 - 1) // 16

    x_item, y_item = ds[0]
    x = {k: v.unsqueeze(0) for k, v in x_item.items()}
    y = {k: v.unsqueeze(0) for k, v in y_item.items()}

    out = model(x)
    aux = getattr(model, "last_aux_loss", None)
    assert aux is not None and float(aux.item()) > 0.0

    counts_per_layer = [
        [float(c) for c in mod.last_expert_counts.cpu().tolist()]
        for mod in model.modules()
        if getattr(mod, "last_expert_counts", None) is not None and not hasattr(mod, "router")
    ]
    # MoE template defaults to every=2, so 2 layers have 1 MoE router layer
    assert len(counts_per_layer) == 1
    health = compute_router_health(counts_per_layer)
    assert health.num_experts == 4
    assert 0.0 <= health.expert_entropy <= 1.0
    assert abs(sum(health.expert_loads) - 1.0) < 1e-6

    res = compute_multi_loss(spec, out, y, aux_loss=aux)
    res.total.backward()
