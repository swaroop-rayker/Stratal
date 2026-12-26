# pyright: basic, reportMissingImports=false
# PyTorch exists only in the worker images, so this module is checked in basic mode.
"""PyTorch module builders for all 112 active v2 library entries (BUILD-2.6, ADR-0029 rule 10)."""

import math
from typing import Any

import torch
from torch import nn

from stratal.build import scratch, scratch_v2
from stratal.build.library import attn_rec_reg as A
from stratal.build.library import conv_norm_act as CNA
from stratal.build.library import generative_blocks_pretrained as G
from stratal.build.library import io_dense as IO
from stratal.build.library import routes as R
from stratal.build.library import transforms as T
from stratal.build.library.base import normalise_axis
from stratal.build.shapes import Shape


class _MultiInputBase(nn.Module):
    """Base for modules taking ``dict[str, list[Tensor]]`` in ``GraphModuleV2``."""


class _Identity(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _NoiseInput(nn.Module):
    def __init__(self, dims: tuple[int, ...]) -> None:
        super().__init__()
        self.dims = dims

    def forward(self, x: torch.Tensor | None = None, *, batch_size: int = 1) -> torch.Tensor:
        b = x.shape[0] if x is not None else batch_size
        dev = x.device if x is not None else torch.device("cpu")
        return torch.randn((b, *self.dims), device=dev)


class _ConstantTensor(nn.Module):
    def __init__(self, dims: tuple[int, ...], learnable: bool) -> None:
        super().__init__()
        if learnable:
            self.tensor = nn.Parameter(torch.zeros(1, *dims))
            nn.init.normal_(self.tensor, std=0.02)
        else:
            self.register_buffer("tensor", torch.zeros(1, *dims))

    def forward(self, x: torch.Tensor | None = None, *, batch_size: int = 1) -> torch.Tensor:
        b = x.shape[0] if x is not None else batch_size
        return self.tensor.expand(b, *self.tensor.shape[1:])


class _Bilinear(_MultiInputBase):
    def __init__(self, d1: int, d2: int, out_features: int, bias: bool) -> None:
        super().__init__()
        self.core = nn.Bilinear(d1, d2, out_features, bias=bias)

    def forward(self, inputs: dict[str, list[torch.Tensor]]) -> torch.Tensor:
        return self.core(inputs["a"][0], inputs["b"][0])


class _LowRankLinear(nn.Module):
    def __init__(self, in_features: int, rank: int, out_features: int, bias: bool) -> None:
        super().__init__()
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class _SeparableConv2d(nn.Module):
    def __init__(
        self, c_in: int, c_out: int, kernel_size: int, stride: int, padding: int, bias: bool
    ) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            c_in, c_in, kernel_size, stride=stride, padding=padding, groups=c_in, bias=False
        )
        self.pw = nn.Conv2d(c_in, c_out, 1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class _Unpatchify(nn.Module):
    def __init__(self, patch_size: int, out_channels: int) -> None:
        super().__init__()
        self.p = patch_size
        self.c = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        side = math.isqrt(n)
        x = x.reshape(b, side, side, self.p, self.p, self.c)
        return x.permute(0, 5, 1, 3, 2, 4).reshape(b, self.c, side * self.p, side * self.p)


class _AdaLNWrapper(_MultiInputBase):
    def __init__(self, dim: int, cond_dim: int, eps: float) -> None:
        super().__init__()
        self.core = scratch_v2.AdaLNZero(dim, cond_dim, eps=eps)

    def forward(self, inputs: dict[str, list[torch.Tensor]]) -> torch.Tensor:
        return self.core(inputs["x"][0], inputs["cond"][0])


class _GEGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, bias: bool) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, 2 * hidden_dim, bias=bias)
        self.out = nn.Linear(hidden_dim, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, gate = self.proj(x).chunk(2, dim=-1)
        return self.out(a * nn.functional.gelu(gate))


class _Positions2D(nn.Module):
    def __init__(self, n_tokens: int, dim: int) -> None:
        super().__init__()
        side = math.isqrt(n_tokens)
        half = dim // 2
        omega = 1.0 / (10_000.0 ** (torch.arange(0, half, 2, dtype=torch.float32) / half))
        grid = torch.arange(side, dtype=torch.float32)
        gy, gx = torch.meshgrid(grid, grid, indexing="ij")
        ey = torch.outer(gy.reshape(-1), omega)
        ex = torch.outer(gx.reshape(-1), omega)
        emb = torch.cat([ey.sin(), ey.cos(), ex.sin(), ex.cos()], dim=-1).unsqueeze(0)
        self.register_buffer("pos", emb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos.to(x.dtype)


class _Bidirectional(nn.Module):
    def __init__(self, cell: str, width: int, hidden: int, last: bool) -> None:
        super().__init__()
        cls = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[cell]
        self.core = cls(width, hidden, batch_first=True, bidirectional=True)
        self.last = last

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, state = self.core(x)
        if not self.last:
            return out
        h = state[0] if isinstance(state, tuple) else state
        return torch.cat([h[-2], h[-1]], dim=-1)


class _DropPath(nn.Module):
    def __init__(self, p: float) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, device=x.device, dtype=x.dtype).bernoulli_(keep)
        return x * mask / keep


class _GaussianNoise(nn.Module):
    def __init__(self, std: float) -> None:
        super().__init__()
        self.std = std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.randn_like(x) * self.std if self.training and self.std > 0 else x


class _TokenDropout(nn.Module):
    def __init__(self, p: float) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        mask = torch.empty(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype).bernoulli_(
            keep
        )
        return x * mask / keep


class _Reshape(nn.Module):
    def __init__(self, dims: list[int]) -> None:
        super().__init__()
        self.dims = dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], *self.dims)


class _Unflatten(nn.Module):
    def __init__(self, sample_axis: int, sizes: list[int]) -> None:
        super().__init__()
        self.dim = sample_axis + 1
        self.sizes = tuple(sizes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(self.dim, self.sizes)


class _Permute(nn.Module):
    def __init__(self, order: list[int]) -> None:
        super().__init__()
        self.order = (0, *(i + 1 for i in order))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(*self.order)


class _Transpose(nn.Module):
    def __init__(self, a: int, b: int) -> None:
        super().__init__()
        self.a, self.b = a + 1, b + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(self.a, self.b)


class _Chunk(nn.Module):
    def __init__(self, chunks: int, sample_axis: int) -> None:
        super().__init__()
        self.chunks = chunks
        self.dim = sample_axis + 1

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {f"out_{i}": p for i, p in enumerate(torch.chunk(x, self.chunks, dim=self.dim))}


class _Slice(nn.Module):
    def __init__(self, sample_axis: int, start: int, end: int | None) -> None:
        super().__init__()
        self.dim = sample_axis + 1
        self.start = start
        self.end = end

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stop = x.shape[self.dim] if self.end is None else min(self.end, x.shape[self.dim])
        return x.narrow(self.dim, self.start, stop - self.start)


class _GatherTokens(nn.Module):
    def __init__(self, indices: list[int]) -> None:
        super().__init__()
        self.indices = indices

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, self.indices, :]


class _Pad(nn.Module):
    def __init__(self, sample_axis: int, rank: int, left: int, right: int) -> None:
        super().__init__()
        # F.pad expects pairs from last dim backwards
        rev = rank - 1 - sample_axis
        pads = [0] * (2 * (rev + 1))
        pads[2 * rev] = left
        pads[2 * rev + 1] = right
        self.pads = tuple(pads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.pad(x, self.pads)


class _Crop(nn.Module):
    def __init__(self, height: int, width: int) -> None:
        super().__init__()
        self.h, self.w = height, width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        top = (h - self.h) // 2
        left = (w - self.w) // 2
        return x[:, :, top : top + self.h, left : left + self.w]


class _SqueezeUnsqueeze(nn.Module):
    def __init__(self, op: str, sample_axis: int) -> None:
        super().__init__()
        self.op = op
        self.dim = sample_axis + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(self.dim) if self.op == "unsqueeze" else x.squeeze(self.dim)


class _RepeatExpand(nn.Module):
    def __init__(self, sample_axis: int, rank: int, times: int) -> None:
        super().__init__()
        reps = [1] * (rank + 1)
        reps[sample_axis + 1] = times
        self.reps = tuple(reps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.repeat(*self.reps)


class _Scale(nn.Module):
    def __init__(self, factor: float, learnable: bool) -> None:
        super().__init__()
        if learnable:
            self.factor = nn.Parameter(torch.tensor(float(factor)))
        else:
            self.factor = float(factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.factor


class _CastPrecision(nn.Module):
    def __init__(self, dtype: str) -> None:
        super().__init__()
        mapping = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
        self.dtype = mapping[dtype]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(self.dtype)


class _TopKRouterOut(nn.Module):
    def __init__(self, d_model: int, num_experts: int, top_k: int, aux_weight: float) -> None:
        super().__init__()
        self.core = scratch_v2.TopKRouter(d_model, num_experts, top_k, aux_weight=aux_weight)
        self.last_aux_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights, _idx, aux = self.core(x)
        self.last_aux_loss = aux
        return weights


class _TimestepEmbedding(nn.Module):
    def __init__(self, freq_dim: int, out_dim: int) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.fc1 = nn.Linear(freq_dim, out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10_000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(1, half)
        )
        t_scalar = t.float().reshape(t.shape[0], -1)[:, 0:1]
        args = t_scalar * freqs[None, :]
        emb = torch.cat([args.cos(), args.sin()], dim=-1)
        if self.freq_dim % 2:
            emb = nn.functional.pad(emb, (0, 1))
        return self.fc2(nn.functional.silu(self.fc1(emb)))


class _ClassEmbedding(nn.Module):
    def __init__(self, total: int, dim: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(total, dim)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        return self.emb(y.long().reshape(y.shape[0]))


class _Reparameterise(_MultiInputBase):
    def forward(self, inputs: dict[str, list[torch.Tensor]]) -> torch.Tensor:
        mu, logvar = inputs["mu"][0], inputs["logvar"][0]
        if not self.training:
            return mu
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)


class _DiscriminatorHead(nn.Module):
    def __init__(self, in_features: int, bias: bool) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features, 1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.flatten(1))


class _TransformerLayerBlock(nn.Module):
    def __init__(self, d: int, layer: G.TransformerLayerBlock) -> None:
        super().__init__()
        kvh = layer.kv_heads if layer.kv_heads is not None else layer.num_heads
        hd = layer.head_dim if layer.head_dim > 0 else d // layer.num_heads
        norm_cls = scratch_v2.RMSNorm if layer.norm == "rms" else nn.LayerNorm
        self.norm1 = norm_cls(d)
        self.attn = scratch_v2.GroupedQueryAttention(
            d,
            layer.num_heads,
            kvh,
            head_dim=hd,
            bias=layer.bias,
            dropout=layer.dropout,
            causal=layer.causal,
            qk_norm=layer.qk_norm,
            use_rope=layer.use_rope,
        )
        self.norm2 = norm_cls(d)
        if layer.mlp == "swiglu":
            self.mlp: nn.Module = scratch_v2.SwiGLU(d, layer.ff_dim, bias=layer.bias)
        else:
            act: nn.Module = nn.GELU() if layer.mlp == "gelu" else nn.ReLU()
            self.mlp = nn.Sequential(
                nn.Linear(d, layer.ff_dim, bias=layer.bias),
                act,
                nn.Linear(layer.ff_dim, d, bias=layer.bias),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class _ResNetBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out)
            )
            if c_in != c_out or stride != 1
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = nn.functional.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        r = self.skip(x) if self.skip is not None else x
        return nn.functional.relu(h + r)


class _DiTBlock(_MultiInputBase):
    def __init__(self, d: int, cond_dim: int, num_heads: int, mlp_ratio: int) -> None:
        super().__init__()
        self.ada = scratch_v2.AdaLNZero(d, cond_dim)
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.qkv = nn.Linear(d, 3 * d, bias=True)
        self.out = nn.Linear(d, d, bias=True)
        self.num_heads = num_heads
        self.head_dim = d // num_heads
        ff = d * mlp_ratio
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, inputs: dict[str, list[torch.Tensor]]) -> torch.Tensor:
        x, c = inputs["x"][0], inputs["cond"][0]
        s1, sc1, g1, s2, sc2, g2 = self.ada.modulate(c)
        h = self.norm1(x) * (1 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        b, seq_len, d = h.shape
        qkv = (
            self.qkv(h).reshape(b, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim), dim=-1)
        x = x + g1.unsqueeze(1) * self.out((attn @ v).transpose(1, 2).reshape(b, seq_len, d))
        h2 = self.norm2(x) * (1 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        return x + g2.unsqueeze(1) * self.mlp(h2)


class _MoELayerBlock(nn.Module):
    def __init__(self, d: int, layer: G.MoELayerBlock) -> None:
        super().__init__()
        hd = layer.head_dim if layer.head_dim > 0 else d // layer.num_heads
        norm_cls = scratch_v2.RMSNorm if layer.norm == "rms" else nn.LayerNorm
        self.norm1 = norm_cls(d)
        self.attn = scratch_v2.GroupedQueryAttention(
            d,
            layer.num_heads,
            layer.kv_heads,
            head_dim=hd,
            bias=layer.bias,
            causal=True,
            qk_norm=layer.qk_norm,
            use_rope=layer.use_rope,
        )
        self.norm2 = norm_cls(d)
        self.moe = scratch_v2.MoEFFN(
            d,
            layer.expert_ff,
            layer.num_experts,
            layer.top_k,
            mlp_kind=layer.mlp,
            bias=layer.bias,
            shared_expert=layer.shared_expert,
            shared_hidden_dim=layer.shared_ff,
        )
        self.last_aux_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        out = x + self.moe(self.norm2(x))
        self.last_aux_loss = self.moe.last_aux_loss
        return out


class _SpatialTransformer(nn.Module):
    """Diffusers-style SpatialTransformer block used inside UNet levels (BUILD-2.1)."""

    def __init__(self, channels: int, num_heads: int, cross_dim: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.cross_dim = cross_dim
        self.norm = nn.GroupNorm(32, channels)
        self.proj_in = nn.Linear(channels, channels)
        self.norm1 = nn.LayerNorm(channels)
        self.to_q1 = nn.Linear(channels, channels, bias=False)
        self.to_k1 = nn.Linear(channels, channels, bias=False)
        self.to_v1 = nn.Linear(channels, channels, bias=False)
        self.to_out1 = nn.Linear(channels, channels)
        self.norm2 = nn.LayerNorm(channels)
        if cross_dim > 0:
            self.to_q2: nn.Linear | None = nn.Linear(channels, channels, bias=False)
            self.to_k2: nn.Linear | None = nn.Linear(cross_dim, channels, bias=False)
            self.to_v2: nn.Linear | None = nn.Linear(cross_dim, channels, bias=False)
            self.to_out2: nn.Linear | None = nn.Linear(channels, channels)
            self.norm3: nn.LayerNorm | None = nn.LayerNorm(channels)
        else:
            self.to_q2 = self.to_k2 = self.to_v2 = self.to_out2 = None
            self.norm3 = None
        self.ff_in = nn.Linear(channels, 8 * channels)
        self.ff_out = nn.Linear(4 * channels, channels)
        self.proj_out = nn.Linear(channels, channels)

    def _mha(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        b, lq, d = q.shape
        lk = k.shape[1]
        hd = d // self.num_heads
        qh = q.view(b, lq, self.num_heads, hd).transpose(1, 2)
        kh = k.view(b, lk, self.num_heads, hd).transpose(1, 2)
        vh = v.view(b, lk, self.num_heads, hd).transpose(1, 2)
        out = nn.functional.scaled_dot_product_attention(qh, kh, vh)
        return out.transpose(1, 2).contiguous().view(b, lq, d)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        b, c, h, w = x.shape
        residual = x
        seq = self.proj_in(self.norm(x).permute(0, 2, 3, 1).reshape(b, h * w, c))
        n1 = self.norm1(seq)
        seq = seq + self.to_out1(self._mha(self.to_q1(n1), self.to_k1(n1), self.to_v1(n1)))
        if (
            self.cross_dim > 0
            and self.to_q2 is not None
            and self.to_k2 is not None
            and self.to_v2 is not None
            and self.to_out2 is not None
            and self.norm3 is not None
        ):
            ctx = (
                context
                if context is not None
                else torch.zeros((b, 1, self.cross_dim), device=x.device, dtype=x.dtype)
            )
            n2 = self.norm2(seq)
            seq = seq + self.to_out2(self._mha(self.to_q2(n2), self.to_k2(ctx), self.to_v2(ctx)))
            ff_in = self.norm3(seq)
        else:
            ff_in = self.norm2(seq)
        a, gate = self.ff_in(ff_in).chunk(2, dim=-1)
        seq = seq + self.ff_out(a * nn.functional.gelu(gate))
        out = self.proj_out(seq).reshape(b, h, w, c).permute(0, 3, 1, 2)
        return residual + out


class _UNetLevelBlock(_MultiInputBase):
    def __init__(
        self,
        c_in: int,
        c_out: int,
        temb_dim: int,
        mode: str,
        *,
        has_attn: bool = False,
        num_heads: int = 4,
        cross_dim: int = 0,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.gn1 = nn.GroupNorm(32, c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.tproj = nn.Linear(temb_dim, c_out)
        self.gn2 = nn.GroupNorm(32, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else None
        self.attn: _SpatialTransformer | None = (
            _SpatialTransformer(c_out, num_heads, cross_dim) if has_attn else None
        )
        if mode == "down":
            self.sample: nn.Module | None = nn.Conv2d(c_out, c_out, 3, stride=2, padding=1)
        elif mode == "up":
            self.sample = nn.Conv2d(c_out, c_out, 3, padding=1)
        else:
            self.sample = None

    def forward(self, inputs: dict[str, list[torch.Tensor]]) -> torch.Tensor:
        x = inputs["x"][0]
        h = self.conv1(nn.functional.silu(self.gn1(x)))
        if inputs.get("temb"):
            h = h + self.tproj(nn.functional.silu(inputs["temb"][0]))[:, :, None, None]
        h = self.conv2(nn.functional.silu(self.gn2(h)))
        h = h + (self.skip(x) if self.skip is not None else x)
        if self.attn is not None:
            ctx = inputs["context"][0] if inputs.get("context") else None
            h = self.attn(h, ctx)
        if self.mode == "down" and self.sample is not None:
            return self.sample(h)
        if self.mode == "up" and self.sample is not None:
            return self.sample(nn.functional.interpolate(h, scale_factor=2, mode="nearest"))
        return h


class _FPNBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.lat = nn.Conv2d(c_in, c_out, 1)
        self.smooth = nn.Conv2d(c_out, c_out, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.smooth(self.lat(x))


class _EncDecPair(_MultiInputBase):
    def __init__(self, d: int, num_heads: int, ff_dim: int, bias: bool) -> None:
        super().__init__()
        self.en1, self.en2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.e_attn = scratch.MultiHeadSelfAttention(d, num_heads, bias=bias)
        self.e_mlp = nn.Sequential(
            nn.Linear(d, ff_dim, bias=bias), nn.ReLU(), nn.Linear(ff_dim, d, bias=bias)
        )
        self.dn1, self.dn2, self.dn3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.d_self = scratch.MultiHeadSelfAttention(d, num_heads, causal=True, bias=bias)
        self.d_cross = scratch.CrossAttention(d, num_heads, bias=bias)
        self.d_mlp = nn.Sequential(
            nn.Linear(d, ff_dim, bias=bias), nn.ReLU(), nn.Linear(ff_dim, d, bias=bias)
        )

    def forward(self, inputs: dict[str, list[torch.Tensor]]) -> torch.Tensor:
        src, tgt = inputs["src"][0], inputs["tgt"][0]
        mem = src + self.e_attn(self.en1(src))
        mem = mem + self.e_mlp(self.en2(mem))
        h = tgt + self.d_self(self.dn1(tgt))
        h = h + self.d_cross(self.dn2(h), mem)
        return h + self.d_mlp(self.dn3(h))


class _FrozenStub(nn.Module):
    """Shape-faithful frozen module placeholder when pretrained weights are not mounted."""

    def __init__(self, out_dims: tuple[int, ...]) -> None:
        super().__init__()
        self.out_dims = out_dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros((x.shape[0], *self.out_dims), device=x.device, dtype=torch.float32)


def build_extended_layer(layer: Any, inputs: dict[str, list[Shape]]) -> nn.Module | None:
    """Build a PyTorch module for any Part 2 library entry, or ``None`` if handled in compile_v2."""
    # Routes (owner units)
    if isinstance(layer, R.TopKRouterLayer):
        return _TopKRouterOut(
            inputs["in"][0].dims[-1], layer.num_experts, layer.top_k, layer.aux_weight
        )
    if isinstance(layer, R.MoEFFNLayer):
        return scratch_v2.MoEFFN(
            inputs["in"][0].dims[-1],
            layer.hidden_dim,
            layer.num_experts,
            layer.top_k,
            mlp_kind=layer.mlp_kind,
            bias=layer.bias,
            shared_expert=layer.shared_expert,
            shared_hidden_dim=layer.shared_hidden_dim,
            aux_weight=layer.aux_weight,
        )

    # IO & Dense
    if isinstance(layer, IO.DatasetInput | IO.ReconstructionHead | IO.DenoisingHead):
        return _Identity()
    if isinstance(layer, IO.NoiseInput):
        return _NoiseInput(tuple(layer.dims))
    if isinstance(layer, IO.ConstantTensor):
        return _ConstantTensor(tuple(layer.dims), layer.learnable)
    if isinstance(layer, IO.ClassifyHead):
        return nn.Linear(inputs["in"][0].dims[0], layer.num_classes, bias=layer.bias)
    if isinstance(layer, IO.RegressHead):
        return nn.Linear(inputs["in"][0].dims[0], layer.out_features, bias=layer.bias)
    if isinstance(layer, IO.NextTokenHead):
        return nn.Linear(inputs["in"][0].dims[1], layer.vocab_size, bias=layer.bias)
    if isinstance(layer, IO.BilinearLayer):
        return _Bilinear(
            inputs["a"][0].dims[-1], inputs["b"][0].dims[-1], layer.out_features, layer.bias
        )
    if isinstance(layer, IO.LowRankLinear):
        return _LowRankLinear(inputs["in"][0].dims[-1], layer.rank, layer.out_features, layer.bias)

    # Conv & Pool
    if isinstance(layer, CNA.Conv1dLayer):
        return nn.Conv1d(
            inputs["in"][0].dims[0],
            layer.out_channels,
            layer.kernel_size,
            stride=layer.stride,
            padding=layer.padding,
            dilation=layer.dilation,
            bias=layer.bias,
        )
    if isinstance(layer, CNA.ConvTransposeLayer):
        cls = nn.ConvTranspose2d if layer.dim == 2 else nn.ConvTranspose1d
        return cls(
            inputs["in"][0].dims[0],
            layer.out_channels,
            layer.kernel_size,
            stride=layer.stride,
            padding=layer.padding,
            output_padding=layer.output_padding,
            bias=layer.bias,
        )
    if isinstance(layer, CNA.DepthwiseConv2d):
        c = inputs["in"][0].dims[0]
        return nn.Conv2d(
            c,
            c,
            layer.kernel_size,
            stride=layer.stride,
            padding=layer.padding,
            groups=c,
            bias=layer.bias,
        )
    if isinstance(layer, CNA.SeparableConv2d):
        return _SeparableConv2d(
            inputs["in"][0].dims[0],
            layer.out_channels,
            layer.kernel_size,
            layer.stride,
            layer.padding,
            layer.bias,
        )
    if isinstance(layer, CNA.DilatedConv2d):
        return nn.Conv2d(
            inputs["in"][0].dims[0],
            layer.out_channels,
            layer.kernel_size,
            padding=layer.padding,
            dilation=layer.dilation,
            bias=layer.bias,
        )
    if isinstance(layer, CNA.PointwiseConv2d):
        return nn.Conv2d(inputs["in"][0].dims[0], layer.out_channels, 1, bias=layer.bias)
    if isinstance(layer, CNA.AdaptivePool2d):
        return (
            nn.AdaptiveAvgPool2d(layer.output_size)
            if layer.mode == "avg"
            else nn.AdaptiveMaxPool2d(layer.output_size)
        )
    if isinstance(layer, CNA.UpsampleLayer):
        return nn.Upsample(scale_factor=layer.scale_factor, mode=layer.mode)
    if isinstance(layer, CNA.PixelShuffleLayer):
        return nn.PixelShuffle(layer.upscale_factor)
    if isinstance(layer, CNA.Unpatchify):
        return _Unpatchify(layer.patch_size, layer.out_channels)

    # Normalisation
    if isinstance(layer, CNA.RMSNormLayer):
        return scratch_v2.RMSNorm(inputs["in"][0].dims[-1], eps=layer.eps)
    if isinstance(layer, CNA.GroupNormLayer):
        return nn.GroupNorm(
            layer.num_groups, inputs["in"][0].dims[0], eps=layer.eps, affine=layer.affine
        )
    if isinstance(layer, CNA.InstanceNormLayer):
        return nn.InstanceNorm2d(inputs["in"][0].dims[0], eps=layer.eps, affine=layer.affine)
    if isinstance(layer, CNA.AdaLNLayer):
        return _AdaLNWrapper(inputs["x"][0].dims[-1], inputs["cond"][0].dims[0], layer.eps)
    if isinstance(layer, CNA.SpectralNormLayer):
        s = inputs["in"][0]
        base: nn.Module = (
            nn.Conv2d(
                s.dims[0],
                layer.out_features,
                layer.kernel_size,
                stride=layer.stride,
                padding=layer.padding,
                bias=layer.bias,
            )
            if s.kind == "image"
            else nn.Linear(s.dims[-1], layer.out_features, bias=layer.bias)
        )
        return nn.utils.parametrizations.spectral_norm(base)
    if isinstance(layer, CNA.WeightNormLayer):
        return nn.utils.parametrizations.weight_norm(
            nn.Linear(inputs["in"][0].dims[-1], layer.out_features, bias=layer.bias)
        )

    # Activations
    if isinstance(layer, CNA.SiLU):
        return nn.SiLU()
    if isinstance(layer, CNA.Mish):
        return nn.Mish()
    if isinstance(layer, CNA.ELU):
        return nn.ELU(alpha=layer.alpha)
    if isinstance(layer, CNA.Softplus):
        return nn.Softplus(beta=layer.beta)
    if isinstance(layer, CNA.GLU):
        return nn.GLU(dim=-1)
    if isinstance(layer, CNA.SwiGLULayer):
        return scratch_v2.SwiGLU(inputs["in"][0].dims[-1], layer.hidden_dim, bias=layer.bias)
    if isinstance(layer, CNA.GEGLULayer):
        return _GEGLU(inputs["in"][0].dims[-1], layer.hidden_dim, layer.bias)

    # Attention, positions, recurrent, regularisation
    if isinstance(layer, A.CausalAttentionLayer):
        return scratch.MultiHeadSelfAttention(
            inputs["in"][0].dims[1],
            layer.num_heads,
            dropout=layer.dropout,
            causal=True,
            bias=layer.bias,
        )
    if isinstance(layer, A.GQALayer):
        d = inputs["in"][0].dims[1]
        hd = layer.head_dim if layer.head_dim > 0 else d // layer.num_heads
        return scratch_v2.GroupedQueryAttention(
            d,
            layer.num_heads,
            layer.kv_heads,
            head_dim=hd,
            bias=layer.bias,
            dropout=layer.dropout,
            causal=layer.causal,
            qk_norm=layer.qk_norm,
            use_rope=layer.use_rope,
            rope_theta=layer.rope_theta,
        )
    if isinstance(layer, A.WindowAttentionLayer):
        s = inputs["in"][0]
        dim = s.dims[0] if s.kind == "image" else s.dims[1]
        return scratch_v2.WindowAttention(
            dim, layer.num_heads, layer.window_size, bias=layer.bias, dropout=layer.dropout
        )
    if isinstance(layer, A.LinearAttentionLayer):
        return scratch_v2.LinearAttention(
            inputs["in"][0].dims[1], layer.num_heads, bias=layer.bias, eps=layer.eps
        )
    if isinstance(layer, A.RoPELayer):
        return scratch_v2.RotaryPositionEmbedding(inputs["in"][0].dims[1], theta=layer.theta)
    if isinstance(layer, A.ALiBiLayer):
        return scratch_v2.ALiBi(layer.num_heads, causal=layer.causal)
    if isinstance(layer, A.Positions2D):
        n, d = inputs["in"][0].dims
        return _Positions2D(n, d)
    if isinstance(layer, A.BidirectionalLayer):
        return _Bidirectional(
            layer.cell, inputs["in"][0].dims[1], layer.hidden_size, layer.output == "last"
        )
    if isinstance(layer, A.DropPathLayer):
        return _DropPath(layer.p)
    if isinstance(layer, A.GaussianNoiseLayer):
        return _GaussianNoise(layer.std)
    if isinstance(layer, A.TokenDropoutLayer):
        return _TokenDropout(layer.p)

    # Transformations
    if isinstance(layer, T.ReshapeLayer):
        return _Reshape(list(layer.dims))
    if isinstance(layer, T.UnflattenLayer):
        return _Unflatten(
            normalise_axis(layer.axis, inputs["in"][0].rank, "Unflatten"), list(layer.sizes)
        )
    if isinstance(layer, T.PermuteLayer):
        return _Permute(list(layer.order))
    if isinstance(layer, T.TransposeLayer):
        r = inputs["in"][0].rank
        return _Transpose(
            normalise_axis(layer.dim0, r, "Transpose"), normalise_axis(layer.dim1, r, "Transpose")
        )
    if isinstance(layer, T.ChunkLayer):
        return _Chunk(layer.chunks, normalise_axis(layer.axis, inputs["in"][0].rank, "Chunk"))
    if isinstance(layer, T.SliceLayer):
        return _Slice(
            normalise_axis(layer.axis, inputs["in"][0].rank, "Slice"), layer.start, layer.end
        )
    if isinstance(layer, T.GatherTokensLayer):
        return _GatherTokens(list(layer.indices))
    if isinstance(layer, T.PadLayer):
        r = inputs["in"][0].rank
        return _Pad(normalise_axis(layer.axis, r, "Pad"), r, layer.left, layer.right)
    if isinstance(layer, T.CropLayer):
        return _Crop(layer.height, layer.width)
    if isinstance(layer, T.SqueezeUnsqueezeLayer):
        r = inputs["in"][0].rank
        ax = normalise_axis(layer.axis, r + 1 if layer.op == "unsqueeze" else r, "SqueezeUnsqueeze")
        return _SqueezeUnsqueeze(layer.op, ax)
    if isinstance(layer, T.RepeatExpandLayer):
        r = inputs["in"][0].rank
        return _RepeatExpand(normalise_axis(layer.axis, r, "Repeat"), r, layer.times)
    if isinstance(layer, T.ScaleLayer):
        return _Scale(layer.factor, layer.learnable)
    if isinstance(layer, T.CastPrecisionLayer):
        return _CastPrecision(layer.dtype)

    # Generative parts, template blocks, frozen pretrained parts
    if isinstance(layer, G.TimestepEmbedding):
        return _TimestepEmbedding(layer.freq_dim, layer.out_dim)
    if isinstance(layer, G.ClassEmbedding):
        return _ClassEmbedding(
            layer.num_classes + (1 if layer.null_class else 0), layer.embedding_dim
        )
    if isinstance(layer, G.NoiseScheduleLayer):
        return _Identity()
    if isinstance(layer, G.ReparameteriseLayer):
        return _Reparameterise()
    if isinstance(layer, G.DiscriminatorHead):
        return _DiscriminatorHead(inputs["in"][0].elements, layer.bias)
    if isinstance(layer, G.TransformerLayerBlock):
        return _TransformerLayerBlock(inputs["in"][0].dims[1], layer)
    if isinstance(layer, G.ResNetBlock):
        return _ResNetBlock(inputs["in"][0].dims[0], layer.out_channels, layer.stride)
    if isinstance(layer, G.DiTBlockLayer):
        return _DiTBlock(
            inputs["x"][0].dims[1], inputs["cond"][0].dims[0], layer.num_heads, layer.mlp_ratio
        )
    if isinstance(layer, G.MoELayerBlock):
        return _MoELayerBlock(inputs["in"][0].dims[1], layer)
    if isinstance(layer, G.UNetLevelBlock):
        return _UNetLevelBlock(
            inputs["x"][0].dims[0],
            layer.out_channels,
            layer.temb_dim,
            layer.mode,
            has_attn=layer.has_attn,
            num_heads=layer.num_heads,
            cross_dim=layer.cross_dim,
        )
    if isinstance(layer, G.FPNBlock):
        return _FPNBlock(inputs["in"][0].dims[0], layer.out_channels)
    if isinstance(layer, G.EncDecPairBlock):
        return _EncDecPair(inputs["src"][0].dims[1], layer.num_heads, layer.ff_dim, layer.bias)
    if isinstance(layer, G.SD15VAELayer | G.CLIPB32TextLayer | G.CLIPB32ImageLayer):
        applied = layer.apply_ports(inputs)
        return _FrozenStub(applied.primary_shape.dims)

    return None
