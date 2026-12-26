# pyright: basic, reportMissingImports=false
# PyTorch exists only in the GPU and ML images, so this module is checked in
# basic mode (DECISIONS.md, "untyped libraries behind one module each").
"""From-scratch v2 layers for M16 (BUILD-2.6, ADR-0029 rule 12).

Owner units (ADR-0012), handed to the agent on 2026-12-26 ("you write them
fully"). Delivered first as typed stubs with strict expected-failure tests
(``1b9f9ee``), now implemented to the contracts below and explained in
``docs/learning/sys-design.md``.

Only textbook tensor operations are allowed in ``forward``: matrix products,
element-wise arithmetic, ``softmax``, ``silu``, ``elu``, ``rsqrt``, ``sin``,
``cos``, masking, indexing and dropout.

Tests: ``tests/unit/test_BUILD_2_6_scratch_v2.py`` (in the torch image).
"""

import math

import torch
from torch import nn


class RMSNorm(nn.Module):
    """Root-mean-square normalisation over the last axis (no mean subtraction, no bias)."""

    def __init__(self, dim: int, *, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(orig_dtype) * self.weight


class RotaryPositionEmbedding(nn.Module):
    """Rotary position embeddings (RoPE) rotating query/key pairs by ``theta**(-2i/d)``."""

    def __init__(self, dim: int, *, theta: float = 10_000.0) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head dimension, got {dim}")
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, *, offset: int = 0) -> torch.Tensor:
        # Supports (N, H, L, D) or (N, L, D): sequence length is always axis -2
        seq_len = x.shape[-2]
        positions = torch.arange(offset, offset + seq_len, device=x.device, dtype=torch.float32)
        angles = torch.outer(positions, self.inv_freq.to(x.device))  # (L, D/2)
        cos = angles.cos().to(x.dtype)
        sin = angles.sin().to(x.dtype)
        while cos.ndim < x.ndim:
            cos = cos.unsqueeze(0)
            sin = sin.unsqueeze(0)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        rot_even = x_even * cos - x_odd * sin
        rot_odd = x_even * sin + x_odd * cos
        return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)


class GroupedQueryAttention(nn.Module):
    """Multi-head / grouped-query / multi-query self-attention with optional qk-norm and RoPE."""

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
        self._kv_enabled: bool = False
        self._kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None

    def set_kv_cache(self, enabled: bool) -> None:
        """Enable or disable incremental KV caching for autoregressive decoding (LLM-6.1)."""
        self._kv_enabled = enabled
        self._kv_cache = None

    def forward(self, x: torch.Tensor, key_padding: torch.Tensor | None = None) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        q = self.q_proj(x).reshape(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(batch, seq_len, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(batch, seq_len, self.kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        past_len = 0
        if self._kv_enabled and self._kv_cache is not None:
            past_len = int(self._kv_cache[0].shape[2])

        if self.rope is not None:
            q = self.rope(q, offset=past_len)
            k = self.rope(k, offset=past_len)

        if self._kv_enabled:
            if self._kv_cache is not None:
                k = torch.cat((self._kv_cache[0], k), dim=2)
                v = torch.cat((self._kv_cache[1], v), dim=2)
            self._kv_cache = (k, v)

        total_len = int(k.shape[2])
        if self.kv_heads != self.num_heads:
            repeat = self.num_heads // self.kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.causal and seq_len > 1:
            # Mask future positions relative to each query's absolute offset
            q_pos = torch.arange(past_len, past_len + seq_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        if key_padding is not None:
            scores = scores.masked_fill(key_padding[:, None, None, :], float("-inf"))

        weights = torch.softmax(scores, dim=-1)
        if self.training and self.dropout > 0:
            weights = nn.functional.dropout(weights, p=self.dropout)
        mixed = (
            (weights @ v).transpose(1, 2).reshape(batch, seq_len, self.num_heads * self.head_dim)
        )
        return self.o_proj(mixed)


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward network: ``w_down(silu(w_gate(x)) * w_up(x))``."""

    def __init__(self, d_model: int, hidden_dim: int, *, bias: bool = False) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=bias)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=bias)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(nn.functional.silu(self.w_gate(x)) * self.w_up(x))


class AdaLNZero(nn.Module):
    """Adaptive LayerNorm-Zero conditioning modulation (Peebles & Xie, DiT)."""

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
        parts = self.proj(nn.functional.silu(cond)).chunk(6, dim=-1)
        return parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, _shift_mlp, _scale_mlp, _gate_mlp = self.modulate(cond)
        if x.ndim == 3:
            shift_msa = shift_msa.unsqueeze(1)
            scale_msa = scale_msa.unsqueeze(1)
            gate_msa = gate_msa.unsqueeze(1)
        modulated = self.norm(x) * (1.0 + scale_msa) + shift_msa
        return x + gate_msa * modulated


class TopKRouter(nn.Module):
    """Per-token top-k expert router with Switch/Mixtral load-balancing loss."""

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
        self.last_expert_counts: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.gate(x)
        probs = torch.softmax(logits, dim=-1)
        top_vals, top_idx = torch.topk(probs, self.top_k, dim=-1)
        weights = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp(min=1e-9)

        # Load-balancing loss: E * sum_i(f_i * P_i) across all flattened tokens
        flat_probs = probs.reshape(-1, self.num_experts)
        flat_idx = top_idx.reshape(-1, self.top_k)
        one_hot = nn.functional.one_hot(flat_idx, num_classes=self.num_experts).to(probs.dtype)
        # f_i: fraction of expert assignments going to expert i (sums to 1)
        expert_counts = one_hot.sum(dim=(0, 1))
        shares = one_hot.sum(dim=1).mean(dim=0) / self.top_k
        mean_prob = flat_probs.mean(dim=0)
        aux_loss = self.aux_weight * self.num_experts * (shares * mean_prob).sum()

        self.last_aux_loss = aux_loss
        self.last_expert_shares = shares.detach()
        self.last_expert_counts = expert_counts.detach()
        return weights, top_idx, aux_loss


class MoEFFN(nn.Module):
    """Sparse Mixture-of-Experts FFN with top-k routing and optional shared expert."""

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
        self.last_expert_counts: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat_x = x.reshape(-1, self.d_model)
        weights, indices, aux_loss = self.router(flat_x)
        self.last_aux_loss = aux_loss
        self.last_expert_shares = self.router.last_expert_shares
        self.last_expert_counts = self.router.last_expert_counts

        out = torch.zeros_like(flat_x)
        for expert_idx, expert in enumerate(self.experts):
            token_pos, slot_pos = torch.where(indices == expert_idx)
            if token_pos.numel() == 0:
                continue
            routed_in = flat_x[token_pos]
            routed_out = expert(routed_in)
            w = weights[token_pos, slot_pos].unsqueeze(-1)
            out.index_add_(0, token_pos, routed_out * w)

        if self.shared_expert is not None:
            out = out + self.shared_expert(flat_x)
        return out.reshape(orig_shape)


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
    """Non-overlapping 2-D local window multi-head self-attention (Swin-style)."""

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
        ws = self.window_size
        is_image = x.ndim == 4
        if is_image:
            batch, channels, h, w = x.shape
            grid = x.permute(0, 2, 3, 1)  # (N, H, W, C)
        else:
            batch, length, channels = x.shape
            side = math.isqrt(length)
            if side * side != length:
                raise ValueError(f"WindowAttention sequence length {length} must be a square")
            h = w = side
            grid = x.reshape(batch, h, w, channels)

        if h % ws != 0 or w % ws != 0:
            raise ValueError(f"spatial grid {h}×{w} does not divide by window_size {ws}")

        nh, nw = h // ws, w // ws
        # Partition into (N * nh * nw, ws * ws, C)
        windows = (
            grid.reshape(batch, nh, ws, nw, ws, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(batch * nh * nw, ws * ws, channels)
        )
        n_win, win_tokens, _ = windows.shape
        qkv = self.qkv(windows).reshape(n_win, win_tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)
        if self.training and self.dropout > 0:
            attn = nn.functional.dropout(attn, p=self.dropout)
        out = (attn @ v).transpose(1, 2).reshape(n_win, win_tokens, channels)
        out = self.proj(out)

        # Unpartition back to (N, H, W, C)
        restored = (
            out.reshape(batch, nh, nw, ws, ws, channels)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(batch, h, w, channels)
        )
        if is_image:
            return restored.permute(0, 3, 1, 2)
        return restored.reshape(batch, h * w, channels)


class LinearAttention(nn.Module):
    """Kernelised O(L) linear multi-head attention using ``phi(u) = elu(u) + 1``."""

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
        batch, seq_len, channels = x.shape
        qkv = self.qkv(x).reshape(batch, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, N, H, L, hd)
        q = nn.functional.elu(qkv[0]) + 1.0
        k = nn.functional.elu(qkv[1]) + 1.0
        v = qkv[2]

        # O(L * hd^2): compute K^T V first without forming L x L matrix
        kv = k.transpose(-2, -1) @ v  # (N, H, hd, hd)
        k_sum = k.sum(dim=-2, keepdim=True)  # (N, H, 1, hd)
        denom = (q * k_sum).sum(dim=-1, keepdim=True) + self.eps  # (N, H, L, 1)
        mixed = (q @ kv) / denom  # (N, H, L, hd)
        out = mixed.transpose(1, 2).reshape(batch, seq_len, channels)
        return self.proj(out)


class ALiBi(nn.Module):
    """Attention with Linear Biases (Press et al.): geometric slopes per head."""

    def __init__(self, num_heads: int, *, causal: bool = True) -> None:
        super().__init__()
        if num_heads < 1:
            raise ValueError("num_heads must be at least 1")
        self.num_heads = num_heads
        self.causal = causal
        self.register_buffer("slopes", _alibi_slopes(num_heads), persistent=False)

    def build_bias(self, seq_len: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        rel = pos[None, :] - pos[:, None]  # j - i (negative for past, positive for future)
        dist = -rel.abs() if not self.causal else rel
        slopes = self.slopes.to(device=device, dtype=torch.float32)[:, None, None]  # (H, 1, 1)
        bias = slopes * dist[None, :, :]  # (H, L, L)
        if self.causal:
            future = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).triu(1)
            bias = bias.masked_fill(future[None, :, :], float("-inf"))
        return bias.unsqueeze(0).to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4 and x.shape[1] == self.num_heads and x.shape[2] == x.shape[3]:
            return x + self.build_bias(x.shape[2], device=x.device, dtype=x.dtype)
        return x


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
