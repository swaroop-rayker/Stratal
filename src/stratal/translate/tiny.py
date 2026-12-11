# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the worker images.
"""The small Transformer encoder–decoder trained from scratch (EVAL-1.4, ADR-0028 rules 25–28).

Owner unit (ADR-0012, ADR-0028 rule 41): :meth:`TinySeq2Seq.forward`. Handed to the agent
at the owner's request on 2026-12-11 ("You write them"), to the contract below. The
constructor and :meth:`TinySeq2Seq.greedy` are plumbing.

It is built only from Stratal's from-scratch layers (``build/scratch.py``): self-attention,
the new :class:`~stratal.build.scratch.CrossAttention`, layer norms and linear layers; no
``torch.nn.Transformer``. It uses a MarianMT tokenizer's vocabulary, so it and MarianMT see
the same tokens (rule 25).

Spike S-17's two failures, written into the contract (rule 26): tied embeddings left at
PyTorch's N(0, 1) made the first logits about 16 times too large and the model never
learned; masking the decoder's first position, MarianMT's start token, which is the pad
token, left the first step nothing to attend to and every output empty.

Tests: ``tests/unit/test_EVAL_1_4_scratch_seq2seq.py`` (PyTorch).
"""

import math
from dataclasses import dataclass

import torch
from torch import nn

from stratal.build.scratch import CrossAttention, MultiHeadSelfAttention

MAX_POSITIONS = 512


@dataclass(frozen=True)
class TinyConfig:
    vocab: int
    pad_id: int
    """Also the decoder's start token, as MarianMT's."""
    layers: int = 4
    width: int = 256
    heads: int = 4
    dropout: float = 0.1

    @property
    def feed_forward(self) -> int:
        return 4 * self.width


class _FeedForward(nn.Sequential):
    def __init__(self, width: int, inner: int, dropout: float) -> None:
        super().__init__(
            nn.Linear(width, inner), nn.ReLU(), nn.Dropout(dropout), nn.Linear(inner, width)
        )


class EncoderLayer(nn.Module):
    """Pre-norm: x + SelfAttention(LN(x)), then x + FeedForward(LN(x))."""

    def __init__(self, c: TinyConfig) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(c.width), nn.LayerNorm(c.width)
        self.attention = MultiHeadSelfAttention(c.width, c.heads, dropout=c.dropout)
        self.feed_forward = _FeedForward(c.width, c.feed_forward, c.dropout)
        self.drop = nn.Dropout(c.dropout)


class DecoderLayer(nn.Module):
    """Pre-norm: causal self-attention, then cross-attention on the encoder, then feed-forward."""

    def __init__(self, c: TinyConfig) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(c.width), nn.LayerNorm(c.width)
        self.norm3 = nn.LayerNorm(c.width)
        self.attention = MultiHeadSelfAttention(c.width, c.heads, dropout=c.dropout, causal=True)
        self.cross = CrossAttention(c.width, c.heads, dropout=c.dropout)
        self.feed_forward = _FeedForward(c.width, c.feed_forward, c.dropout)
        self.drop = nn.Dropout(c.dropout)


class TinySeq2Seq(nn.Module):
    """Embedding (tied with the output layer), learned positions, N encoder and N decoder layers.

    The constructor (plumbing) sets rule 26's initialisation: the embedding at
    N(0, 1/width) with the pad row zero, positions at N(0, 0.02).
    """

    def __init__(self, config: TinyConfig) -> None:
        super().__init__()
        c = self.config = config
        self.embed = nn.Embedding(c.vocab, c.width, padding_idx=c.pad_id)
        self.position = nn.Embedding(MAX_POSITIONS, c.width)
        self.encoder = nn.ModuleList(EncoderLayer(c) for _ in range(c.layers))
        self.decoder = nn.ModuleList(DecoderLayer(c) for _ in range(c.layers))
        self.encoder_norm, self.decoder_norm = nn.LayerNorm(c.width), nn.LayerNorm(c.width)
        self.drop = nn.Dropout(c.dropout)
        self.scale = math.sqrt(c.width)
        nn.init.normal_(self.embed.weight, std=c.width**-0.5)
        nn.init.normal_(self.position.weight, std=0.02)
        with torch.no_grad():
            self.embed.weight[c.pad_id].zero_()

    def forward(self, source: torch.Tensor, target_in: torch.Tensor) -> torch.Tensor:
        """Logits for each target position (EVAL-1.4; rules 25–27).

        Must satisfy:

        1. ``source`` is ``(N, Ls)`` and ``target_in`` ``(N, Lt)`` token IDs; the result is
           ``(N, Lt, vocab)``. Raises ``ValueError`` past ``MAX_POSITIONS``.
        2. Inputs are ``embed(ids) * √width + position(0 … L-1)``, then dropout.
        3. Source padding (``pad_id``) is masked as keys in the encoder's self-attention
           and in every cross-attention. In the decoder, target padding is masked as keys
           **except position 0**, the start token (rule 26), and attention is causal.
        4. Each encoder layer: ``x = x + drop(attention(norm1(x)))``, then
           ``x = x + drop(feed_forward(norm2(x)))``; then ``encoder_norm``.
        5. Each decoder layer: ``y = y + drop(attention(norm1(y)))``,
           ``y = y + drop(cross(norm2(y), memory))``, ``y = y + drop(feed_forward(norm3(y)))``;
           then ``decoder_norm``.
        6. Logits are ``y @ embed.weightᵀ`` (tied, no bias).
        7. Causal: changing ``target_in`` at position j does not change the logits before j.
        8. Padding: appending pad tokens to ``source`` does not change the logits (1e-5).
        9. Uses no ``torch.nn.Transformer``, ``torch.nn.MultiheadAttention`` or
           ``scaled_dot_product_attention``.
        """
        pad = self.config.pad_id
        for name, ids in (("source", source), ("target", target_in)):
            if ids.shape[1] > MAX_POSITIONS:
                raise ValueError(f"The {name} has {ids.shape[1]} tokens; at most {MAX_POSITIONS}.")
        source_padding = source == pad
        target_padding = target_in == pad
        target_padding[:, 0] = False  # rule 26: the start token is the pad token, never masked

        memory = self._embed(source)
        for layer in self.encoder:
            memory = memory + layer.drop(layer.attention(layer.norm1(memory), source_padding))
            memory = memory + layer.drop(layer.feed_forward(layer.norm2(memory)))
        memory = self.encoder_norm(memory)

        y = self._embed(target_in)
        for layer in self.decoder:
            y = y + layer.drop(layer.attention(layer.norm1(y), target_padding))
            y = y + layer.drop(layer.cross(layer.norm2(y), memory, source_padding))
            y = y + layer.drop(layer.feed_forward(layer.norm3(y)))
        return self.decoder_norm(y) @ self.embed.weight.T  # tied output layer

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(ids.shape[1], device=ids.device)
        return self.drop(self.embed(ids) * self.scale + self.position(positions))

    @torch.inference_mode()
    def greedy(self, source: torch.Tensor, eos_id: int, max_new_tokens: int) -> torch.Tensor:
        """Greedy decoding (rule 28): the generated IDs after the start token, ``(N, ≤ max)``.

        Finished rows are padded with ``pad_id`` and decoding ends when every row has
        produced ``eos_id``. Recomputes the whole prefix each step: slow, but the model is
        small and this is for the report only.
        """
        pad = self.config.pad_id
        out = torch.full((source.shape[0], 1), pad, dtype=torch.long, device=source.device)
        done = torch.zeros(source.shape[0], dtype=torch.bool, device=source.device)
        for _ in range(max_new_tokens):
            following = self(source, out)[:, -1].argmax(-1)
            following = torch.where(done, torch.full_like(following, pad), following)
            out = torch.cat([out, following[:, None]], dim=1)
            done |= following == eos_id
            if bool(done.all()):
                break
        return out[:, 1:]
