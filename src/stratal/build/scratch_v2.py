# pyright: basic, reportMissingImports=false
# PyTorch exists only in the GPU and ML images, so this module is checked in
# basic mode (DECISIONS.md, "untyped libraries behind one module each").
"""From-scratch v2 layers for M16 (BUILD-2.6, ADR-0029 rule 12).

Owner units (ADR-0012), handed to the agent on 2026-12-26 ("you write them
fully"). Delivered first as typed stubs with strict expected-failure tests,
then implemented to the exact contracts below and explained in
``docs/learning/sys-design.md``.

Only textbook tensor operations are allowed in ``forward``: matrix products,
element-wise arithmetic, ``softmax``, ``silu``, ``elu``, ``rsqrt``, ``sin``,
``cos``, masking, indexing and dropout. Calling ``torch.nn.RMSNorm``,
``torch.nn.MultiheadAttention`` or ``scaled_dot_product_attention`` would
defeat the unit, and a test checks that ``forward`` does not.

Tests: ``tests/unit/test_BUILD_2_6_scratch_v2.py`` (in the torch image).
"""

import math

import torch
from torch import nn


class RMSNorm(nn.Module):
    """Root-mean-square normalisation over the last axis (no mean subtraction, no bias).

    Parameters: ``weight`` of shape ``(dim,)``, initialised to ones (``dim`` parameters).

    ``forward(x)`` must satisfy:

    1. ``x`` has shape ``(..., dim)``; output has identical shape and dtype.
    2. Computes ``rms = sqrt(mean(x**2, dim=-1, keepdim=True) + eps)`` in float32 for
       stability, returning ``(x / rms) * weight`` cast back to ``x.dtype``.
    3. Matches ``torch.nn.RMSNorm(dim, eps=eps)`` with the same ``weight`` within ``1e-5``.
    """

    def __init__(self, dim: int, *, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("owner unit: RMSNorm.forward (BUILD-2.6, ADR-0029 rule 12)")


class RotaryPositionEmbedding(nn.Module):
    """Rotary position embeddings (RoPE) rotating query/key pairs by ``theta**(-2i/d)``.

    Zero learnable parameters; inverse frequencies stored as a non-persistent buffer.

    ``forward(x, offset=0)`` must satisfy:

    1. ``x`` has shape ``(N, H, L, D)`` or ``(N, L, D)`` with even ``D == dim``.
    2. For position ``p = offset + t`` and pair index ``i in 0..D/2-1``,
       angle ``phi = p * theta**(-2*i / D)`` rotates ``(x_{2i}, x_{2i+1})`` (or half-split
       ``(x_i, x_{i+D/2})`` consistently across Q and K):
       ``[x1 * cos(phi) - x2 * sin(phi), x1 * sin(phi) + x2 * cos(phi)]``.
    3. Preserves vector norm (``||RoPE(x)|| == ||x||`` within ``1e-5``).
    4. Relative-position invariance: ``dot(RoPE(q, p1), RoPE(k, p2))`` depends only on
       ``p1 - p2`` (identical for ``(p1+s, p2+s)`` within ``1e-5``).
    """

    def __init__(self, dim: int, *, theta: float = 10_000.0) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head dimension, got {dim}")
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, *, offset: int = 0) -> torch.Tensor:
        raise NotImplementedError(
            "owner unit: RotaryPositionEmbedding.forward (BUILD-2.6, ADR-0029 rule 12)"
        )


class GroupedQueryAttention(nn.Module):
    """Multi-head / grouped-query / multi-query self-attention with optional qk-norm and RoPE.

    Parameters:
    - ``q_proj``: ``Linear(d_model, num_heads * head_dim, bias=bias)``
    - ``k_proj``: ``Linear(d_model, kv_heads * head_dim, bias=bias)``
    - ``v_proj``: ``Linear(d_model, kv_heads * head_dim, bias=bias)``
    - ``o_proj``: ``Linear(num_heads * head_dim, d_model, bias=bias)``
    - optional ``q_norm``, ``k_norm``: ``RMSNorm(head_dim)`` when ``qk_norm=True``

    ``forward(x, key_padding=None)`` must satisfy:

    1. ``x`` is ``(N, L, d_model)``; output has shape ``(N, L, d_model)``.
    2. Projects Q, K, V and splits into ``num_heads`` / ``kv_heads`` of width ``head_dim``.
    3. When ``qk_norm=True``, normalises Q and K per head along ``head_dim``.
    4. When ``use_rope=True``, applies :class:`RotaryPositionEmbedding` to Q and K.
    5. Expands K and V by ``num_heads // kv_heads`` along the head axis to match Q.
    6. Computes scaled dot-product ``softmax(Q Kᵀ / sqrt(head_dim)) V`` with optional
       ``causal`` mask and ``key_padding`` mask ``(N, L)``, applies dropout in training
       mode, rejoins heads, and projects through ``o_proj``.
    7. In eval mode without RoPE or qk-norm, matches ``torch.nn.MultiheadAttention`` with
       expanded K/V weights within ``1e-5``.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        kv_heads: int,
        *,
        head_dim: int | None = None,
        bias: bool = False,
        dropout: float = 0.0,
        causal: bool = True,
        qk_norm: bool = False,
        use_rope: bool = False,
        rope_theta: float = 10_000.0,
    ) -> None:
        super().__init__()
        if num_heads % kv_heads != 0:
            raise ValueError(f"num_heads ({num_heads}) must divide by kv_heads ({kv_heads})")
        hd = head_dim if head_dim is not None else d_model // num_heads
        if head_dim is None and d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must divide by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.kv_heads = kv_heads
        self.head_dim = hd
        self.dropout = dropout
        self.causal = causal
        self.q_proj = nn.Linear(d_model, num_heads * hd, bias=bias)
        self.k_proj = nn.Linear(d_model, kv_heads * hd, bias=bias)
        self.v_proj = nn.Linear(d_model, kv_heads * hd, bias=bias)
        self.o_proj = nn.Linear(num_heads * hd, d_model, bias=bias)
        self.q_norm = RMSNorm(hd) if qk_norm else None
        self.k_norm = RMSNorm(hd) if qk_norm else None
        self.rope = RotaryPositionEmbedding(hd, theta=rope_theta) if use_rope else None

    def forward(self, x: torch.Tensor, key_padding: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError(
            "owner unit: GroupedQueryAttention.forward (BUILD-2.6, ADR-0029 rule 12)"
        )


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward network: ``w_down(silu(w_gate(x)) * w_up(x))``.

    Parameters: ``w_gate`` (``d -> hidden``), ``w_up`` (``d -> hidden``), ``w_down``
    (``hidden -> d``). Total: ``3 * d * hidden + (2 * hidden + d if bias else 0)``.

    ``forward(x)`` must satisfy:

    1. ``x`` has shape ``(..., d)``; output has shape ``(..., d)``.
    2. Computes ``w_down(silu(w_gate(x)) * w_up(x))`` within ``1e-6``.
    """

    def __init__(self, d_model: int, hidden_dim: int, *, bias: bool = False) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=bias)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=bias)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("owner unit: SwiGLU.forward (BUILD-2.6, ADR-0029 rule 12)")


class AdaLNZero(nn.Module):
    """Adaptive LayerNorm-Zero conditioning modulation (Peebles & Xie, DiT).

    Parameters: ``proj`` is ``Linear(cond_dim, 6 * dim, bias=True)``, zero-initialised
    (weight and bias all zeros) so at step 0 the block starts as an identity residual.
    Uses affine-free LayerNorm (``elementwise_affine=False``).

    ``forward(x, cond)`` must satisfy:

    1. ``x`` is ``(N, L, D)`` (or ``(N, D)``); ``cond`` is ``(N, cond_dim)``.
    2. Applies ``silu(cond) -> proj -> chunk(6, dim=-1)`` yielding
       ``(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)``.
    3. Normalises ``x`` along the last axis without affine weights, modulates by
       ``norm(x) * (1 + scale_msa) + shift_msa``, and returns ``(modulated, gates)``
       or when called in single-output graph mode ``x + gate_msa * modulated`` where
       at zero initialisation ``modulated == norm(x)`` and every gate is ``0``.
    """

    def __init__(self, dim: int, cond_dim: int | None = None, *, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.cond_dim = cond_dim if cond_dim is not None else dim
        self.eps = eps
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.proj = nn.Linear(self.cond_dim, 6 * dim, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def modulate(
        self, cond: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError("owner unit: AdaLNZero.modulate (BUILD-2.6, ADR-0029 rule 12)")

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("owner unit: AdaLNZero.forward (BUILD-2.6, ADR-0029 rule 12)")


class TopKRouter(nn.Module):
    """Per-token top-k expert router with Switch/Mixtral load-balancing loss.

    Parameters: ``gate`` is ``Linear(d_model, num_experts, bias=False)``
    (``d_model * num_experts`` parameters).

    ``forward(x)`` must satisfy:

    1. ``x`` is ``(N, L, D)`` (or ``(N, D)``).
    2. Computes router logits ``gate(x)``, softmax probabilities ``probs``, selects top-``k``
       experts per token, and renormalises the top-``k`` weights so they sum to ``1``.
    3. Computes load-balancing auxiliary loss ``aux_loss = num_experts * sum(f_i * P_i)``
       where ``f_i`` is the fraction of tokens routed to expert ``i`` (by top-1 / top-k
       assignment) and ``P_i`` is the mean routing probability for expert ``i``.
    4. Stores ``self.last_aux_loss`` (scaled by ``aux_weight``) and
       ``self.last_expert_shares`` (length ``num_experts``, summing to 1).
    5. Returns ``(weights, indices, aux_loss)`` with shapes ``(..., top_k)``, ``(..., top_k)``,
       and scalar tensor.
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int = 2,
        *,
        aux_weight: float = 0.01,
    ) -> None:
        super().__init__()
        if top_k < 1 or top_k > num_experts:
            raise ValueError(f"top_k ({top_k}) must be in 1..{num_experts}")
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_weight = aux_weight
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.last_aux_loss: torch.Tensor | None = None
        self.last_expert_shares: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError("owner unit: TopKRouter.forward (BUILD-2.6, ADR-0029 rule 12)")


class MoEFFN(nn.Module):
    """Sparse Mixture-of-Experts FFN with top-k routing and optional shared expert.

    Parameters:
    - ``router``: :class:`TopKRouter`
    - ``experts``: ``nn.ModuleList`` of ``num_experts`` SwiGLU (or GELU/ReLU) MLPs
    - optional ``shared_expert``: one MLP executed for every token

    ``forward(x)`` must satisfy:

    1. ``x`` is ``(N, L, D)`` (or ``(N, D)``); output has identical shape.
    2. Routes each token to its top-``k`` experts, accumulates weighted expert outputs,
       and adds ``shared_expert(x)`` when configured.
    3. Propagates ``self.last_aux_loss = router.last_aux_loss`` and
       ``self.last_expert_shares = router.last_expert_shares`` for RUN-1.21 / GraphModuleV2.
    4. Gradients flow into both active experts and the router gate.
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        num_experts: int = 8,
        top_k: int = 2,
        *,
        mlp_kind: str = "swiglu",
        bias: bool = False,
        shared_expert: bool = False,
        shared_hidden_dim: int | None = None,
        aux_weight: float = 0.01,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = TopKRouter(d_model, num_experts, top_k, aux_weight=aux_weight)
        self.experts = nn.ModuleList(
            [_make_expert_mlp(d_model, hidden_dim, mlp_kind, bias) for _ in range(num_experts)]
        )
        self.shared_expert = (
            _make_expert_mlp(d_model, shared_hidden_dim or hidden_dim, mlp_kind, bias)
            if shared_expert
            else None
        )
        self.last_aux_loss: torch.Tensor | None = None
        self.last_expert_shares: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("owner unit: MoEFFN.forward (BUILD-2.6, ADR-0029 rule 12)")


class _StandardMLP(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, act: str, bias: bool) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim, bias=bias)
        self.fc2 = nn.Linear(hidden_dim, d_model, bias=bias)
        self.act = nn.GELU() if act == "gelu" else nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def _make_expert_mlp(d_model: int, hidden_dim: int, kind: str, bias: bool) -> nn.Module:
    if kind == "swiglu":
        return SwiGLU(d_model, hidden_dim, bias=bias)
    return _StandardMLP(d_model, hidden_dim, kind, bias)


class WindowAttention(nn.Module):
    """Non-overlapping 2-D local window multi-head self-attention (Swin-style).

    Parameters: ``qkv`` (``Linear(dim, 3 * dim, bias=bias)``) and ``proj``
    (``Linear(dim, dim, bias=bias)``). Total: ``4 * dim**2 + (4 * dim if bias else 0)``.

    ``forward(x)`` must satisfy:

    1. ``x`` is ``(N, C, H, W)`` (image) where ``H`` and ``W`` divide by ``window_size``,
       OR ``(N, L, C)`` where ``sqrt(L)`` is an integer dividing by ``window_size``.
    2. Partitions spatial grid into ``(H/ws) * (W/ws)`` non-overlapping windows of
       ``ws * ws`` tokens each, computes multi-head self-attention independently within
       each window, and restores the exact input shape.
    3. Tokens in different windows never attend to each other (perturbing window 1 leaves
       window 0's output bit-for-bit unchanged).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 4,
        *,
        bias: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must divide by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.dropout = dropout
        self.qkv = nn.Linear(dim, 3 * dim, bias=bias)
        self.proj = nn.Linear(dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "owner unit: WindowAttention.forward (BUILD-2.6, ADR-0029 rule 12)"
        )


class LinearAttention(nn.Module):
    """Kernelised O(L) linear multi-head attention using ``phi(u) = elu(u) + 1``.

    Parameters: ``qkv`` (``Linear(dim, 3 * dim, bias=bias)``) and ``proj``
    (``Linear(dim, dim, bias=bias)``). Total: ``4 * dim**2 + (4 * dim if bias else 0)``.

    ``forward(x)`` must satisfy:

    1. ``x`` is ``(N, L, D)``; output has shape ``(N, L, D)``.
    2. Maps ``Q' = elu(Q) + 1`` and ``K' = elu(K) + 1`` (strictly positive features).
    3. Computes ``KV = K'ᵀ V`` of shape ``(N, H, hd, hd)`` (never materialising ``L × L``),
       normaliser ``Z = Q' · sum_t(K'_t) + eps``, and returns ``proj((Q' @ KV) / Z)``.
    4. Exact algebraic equivalence to naive ``(Q' @ K'ᵀ @ V) / (Q' @ sum(K'))`` within ``1e-4``.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        bias: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must divide by num_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = eps
        self.qkv = nn.Linear(dim, 3 * dim, bias=bias)
        self.proj = nn.Linear(dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "owner unit: LinearAttention.forward (BUILD-2.6, ADR-0029 rule 12)"
        )


class ALiBi(nn.Module):
    """Attention with Linear Biases (Press et al.): geometric slopes per head.

    Zero learnable parameters; per-head slopes stored in non-persistent buffer ``slopes``.

    ``build_bias(seq_len, device, dtype)`` and ``forward(scores)`` must satisfy:

    1. For ``H`` heads (power of two), slopes are ``2**(-8/H), 2**(-16/H), ..., 2**(-8)``.
       For non-power-of-two ``H``, uses Press et al.'s closest-power-of-two interpolation.
    2. Bias matrix ``(1, H, L, L)`` has entry ``-m_h * |i - j|`` (or ``m_h * (j - i)`` for
       causal with future positions masked to ``-inf``).
    3. ``forward(x)`` accepts either an attention score tensor ``(N, H, L, L)`` (adding the
       bias directly) or a sequence ``(N, L, D)`` (pass-through returning ``x`` unchanged
       when used as a positional marker node).
    """

    def __init__(self, num_heads: int, *, causal: bool = True) -> None:
        super().__init__()
        if num_heads < 1:
            raise ValueError("num_heads must be at least 1")
        self.num_heads = num_heads
        self.causal = causal
        self.register_buffer("slopes", _alibi_slopes(num_heads), persistent=False)

    def build_bias(self, seq_len: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        raise NotImplementedError("owner unit: ALiBi.build_bias (BUILD-2.6, ADR-0029 rule 12)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("owner unit: ALiBi.forward (BUILD-2.6, ADR-0029 rule 12)")


def _alibi_slopes(num_heads: int) -> torch.Tensor:
    """Press et al. geometric slope schedule for arbitrary head counts."""

    def _pow2_slopes(n: int) -> list[float]:
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3.0)))
        return [start * (start**i) for i in range(n)]

    if math.log2(num_heads).is_integer():
        vals = _pow2_slopes(num_heads)
    else:
        closest = 2 ** math.floor(math.log2(num_heads))
        vals = _pow2_slopes(closest) + _pow2_slopes(2 * closest)[0::2][: num_heads - closest]
    return torch.tensor(vals, dtype=torch.float32)
