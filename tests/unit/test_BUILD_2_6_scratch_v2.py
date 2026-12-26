# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the worker images, so the type checker cannot see it here.
"""BUILD-2.6: parity and contract tests for the 9 M16 from-scratch owner units (ADR-0029 rule 12).

Delivered first as strict expected failures against the ``NotImplementedError``
stubs (ADR-0012), then enabled when the units are implemented. Runs in
``worker-gpu``.
"""

import inspect
import math

import pytest

torch = pytest.importorskip("torch")

from stratal.build import scratch_v2 as S  # noqa: E402

pytestmark = pytest.mark.torch
XFAIL_STUB = pytest.mark.xfail(
    strict=True, raises=NotImplementedError, reason="stub not implemented"
)


@XFAIL_STUB
def test_BUILD_2_6_rmsnorm_matches_pytorch() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 6, 32)
    ours = S.RMSNorm(32, eps=1e-6)
    ref = torch.nn.RMSNorm(32, eps=1e-6)
    with torch.no_grad():
        w = torch.randn(32)
        ours.weight.copy_(w)
        ref.weight.copy_(w)

    assert sum(p.numel() for p in ours.parameters()) == 32
    torch.testing.assert_close(ours(x), ref(x), atol=1e-5, rtol=1e-5)


@XFAIL_STUB
def test_BUILD_2_6_rope_preserves_norms_and_relative_dot_products() -> None:
    torch.manual_seed(1)
    rope = S.RotaryPositionEmbedding(16, theta=10_000.0)
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)

    q_rot = rope(q)
    k_rot = rope(k)
    assert q_rot.shape == q.shape
    torch.testing.assert_close(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5, rtol=1e-5)

    # Shifting both q and k by +5 positions must preserve every pairwise dot product
    q_shift = rope(q, offset=5)
    k_shift = rope(k, offset=5)
    torch.testing.assert_close(
        q_rot @ k_rot.transpose(-2, -1),
        q_shift @ k_shift.transpose(-2, -1),
        atol=1e-5,
        rtol=1e-5,
    )


@XFAIL_STUB
def test_BUILD_2_6_gqa_matches_expanded_multihead_attention() -> None:
    torch.manual_seed(2)
    d_model, heads, kv_heads = 32, 4, 2
    gqa = S.GroupedQueryAttention(
        d_model, heads, kv_heads, bias=True, causal=True, qk_norm=False, use_rope=False
    ).eval()
    ref = torch.nn.MultiheadAttention(d_model, heads, bias=True, batch_first=True).eval()

    # Copy GQA weights into standard MHA by repeating K/V heads
    hd = d_model // heads
    rep = heads // kv_heads
    with torch.no_grad():
        kw = (
            gqa.k_proj.weight.reshape(kv_heads, hd, d_model)
            .repeat_interleave(rep, dim=0)
            .reshape(d_model, d_model)
        )
        vw = (
            gqa.v_proj.weight.reshape(kv_heads, hd, d_model)
            .repeat_interleave(rep, dim=0)
            .reshape(d_model, d_model)
        )
        kb = gqa.k_proj.bias.reshape(kv_heads, hd).repeat_interleave(rep, dim=0).reshape(d_model)
        vb = gqa.v_proj.bias.reshape(kv_heads, hd).repeat_interleave(rep, dim=0).reshape(d_model)
        ref.in_proj_weight.copy_(torch.cat([gqa.q_proj.weight, kw, vw], dim=0))
        ref.in_proj_bias.copy_(torch.cat([gqa.q_proj.bias, kb, vb], dim=0))
        ref.out_proj.weight.copy_(gqa.o_proj.weight)
        ref.out_proj.bias.copy_(gqa.o_proj.bias)

    x = torch.randn(2, 7, d_model)
    mask = torch.triu(torch.full((7, 7), float("-inf")), diagonal=1)
    expected = ref(x, x, x, attn_mask=mask, need_weights=False)[0]
    torch.testing.assert_close(gqa(x), expected, atol=1e-5, rtol=1e-5)


@XFAIL_STUB
def test_BUILD_2_6_gqa_with_qk_norm_and_rope_runs_and_matches_param_count() -> None:
    torch.manual_seed(3)
    # Qwen3-style: d=64, heads=4, kv_heads=2, head_dim=16, qk_norm=True, use_rope=True, bias=False
    gqa = S.GroupedQueryAttention(
        64, 4, 2, head_dim=16, bias=False, qk_norm=True, use_rope=True, causal=True
    )
    expected_params = 64 * 64 + 2 * (64 * 32) + 64 * 64 + 2 * 16
    assert sum(p.numel() for p in gqa.parameters()) == expected_params
    x = torch.randn(2, 10, 64)
    out = gqa(x)
    assert out.shape == x.shape
    out.sum().backward()
    assert gqa.q_norm is not None and gqa.q_norm.weight.grad is not None


@XFAIL_STUB
def test_BUILD_2_6_swiglu_exact_formula_and_param_count() -> None:
    torch.manual_seed(4)
    mod = S.SwiGLU(16, 48, bias=False)
    assert sum(p.numel() for p in mod.parameters()) == 3 * 16 * 48
    x = torch.randn(2, 5, 16)
    expected = mod.w_down(torch.nn.functional.silu(mod.w_gate(x)) * mod.w_up(x))
    torch.testing.assert_close(mod(x), expected, atol=1e-6, rtol=1e-6)


@XFAIL_STUB
def test_BUILD_2_6_adaln_zero_starts_at_zero_gates_and_propagates_grad() -> None:
    torch.manual_seed(5)
    mod = S.AdaLNZero(24)
    assert sum(p.numel() for p in mod.parameters()) == 24 * (6 * 24) + 6 * 24
    x = torch.randn(2, 8, 24)
    c = torch.randn(2, 24)
    shifts = mod.modulate(c)
    assert len(shifts) == 6
    for t in shifts:
        assert torch.all(t == 0), "zero-init must start with zero shift, scale and gate"
    out = mod(x, c)
    assert out.shape == x.shape
    # At step 0, gate is 0 so residual AdaLNZero(x, c) == x
    torch.testing.assert_close(out, x, atol=1e-6, rtol=1e-6)
    out.sum().backward()
    assert mod.proj.weight.grad is not None


@XFAIL_STUB
def test_BUILD_2_6_topk_router_and_moe_ffn_route_and_balance() -> None:
    torch.manual_seed(6)
    moe = S.MoEFFN(
        d_model=16,
        hidden_dim=32,
        num_experts=4,
        top_k=2,
        mlp_kind="swiglu",
        bias=False,
        shared_expert=True,
        shared_hidden_dim=24,
        aux_weight=0.05,
    )
    expected_params = 16 * 4 + 4 * (3 * 16 * 32) + (3 * 16 * 24)
    assert sum(p.numel() for p in moe.parameters()) == expected_params

    x = torch.randn(2, 10, 16)
    out = moe(x)
    assert out.shape == x.shape
    assert moe.last_aux_loss is not None and moe.last_aux_loss.item() > 0
    assert moe.last_expert_shares is not None
    assert moe.last_expert_shares.shape == (4,)
    assert math.isclose(float(moe.last_expert_shares.sum().item()), 1.0, abs_tol=1e-5)

    (out.sum() + moe.last_aux_loss).backward()
    assert moe.router.gate.weight.grad is not None


@XFAIL_STUB
def test_BUILD_2_6_window_attention_isolates_windows() -> None:
    torch.manual_seed(7)
    wa = S.WindowAttention(dim=16, num_heads=4, window_size=2).eval()
    assert sum(p.numel() for p in wa.parameters()) == 4 * 16 * 16 + 4 * 16
    x = torch.randn(1, 16, 4, 4)
    y1 = wa(x)
    assert y1.shape == x.shape

    # Perturb bottom-right 2x2 window only -> top-left 2x2 window must be unchanged
    x2 = x.clone()
    x2[:, :, 2:, 2:] += 10.0
    y2 = wa(x2)
    torch.testing.assert_close(y1[:, :, :2, :2], y2[:, :, :2, :2], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(y1[:, :, 2:, 2:], y2[:, :, 2:, 2:])


@XFAIL_STUB
def test_BUILD_2_6_linear_attention_matches_naive_kernel_formula() -> None:
    torch.manual_seed(8)
    la = S.LinearAttention(dim=16, num_heads=4, eps=1e-6).eval()
    x = torch.randn(2, 12, 16)
    out = la(x)
    assert out.shape == x.shape

    # Compare against explicit L x L positive-kernel formula
    qkv = la.qkv(x).reshape(2, 12, 3, 4, 4).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    qf = torch.nn.functional.elu(q) + 1.0
    kf = torch.nn.functional.elu(k) + 1.0
    num = (qf @ kf.transpose(-2, -1)) @ v
    den = (qf @ kf.transpose(-2, -1)).sum(dim=-1, keepdim=True) + 1e-6
    expected = la.proj((num / den).transpose(1, 2).reshape(2, 12, 16))
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)


@XFAIL_STUB
def test_BUILD_2_6_alibi_slopes_and_causal_bias() -> None:
    alibi = S.ALiBi(num_heads=4, causal=True)
    bias = alibi.build_bias(5, device=torch.device("cpu"), dtype=torch.float32)
    assert bias.shape == (1, 4, 5, 5)
    # Upper triangle masked to -inf; diagonal is 0; strictly decreasing with distance
    assert torch.isinf(bias[0, 0, 0, 1]) and bias[0, 0, 0, 1] < 0
    assert bias[0, 0, 4, 4] == 0
    assert bias[0, 0, 4, 3] > bias[0, 0, 4, 2] > bias[0, 0, 4, 0]

    scores = torch.zeros(2, 4, 5, 5)
    biased = alibi(scores)
    torch.testing.assert_close(biased, bias.expand_as(scores))


def test_BUILD_2_6_scratch_v2_does_not_delegate_to_torch_primitives() -> None:
    """From-scratch units must not call PyTorch's built-in RMSNorm or MHA inside forward."""
    classes = (
        S.RMSNorm,
        S.RotaryPositionEmbedding,
        S.GroupedQueryAttention,
        S.SwiGLU,
        S.AdaLNZero,
        S.TopKRouter,
        S.MoEFFN,
        S.WindowAttention,
        S.LinearAttention,
        S.ALiBi,
    )
    for cls in classes:
        src = inspect.getsource(cls.forward)
        for forbidden in ("RMSNorm(", "MultiheadAttention", "scaled_dot_product_attention"):
            assert forbidden not in src, f"{cls.__name__}.forward must not call {forbidden}"
