"""Builders for all 10 architecture templates: canonical ``GraphSpecV2`` + ``TemplateDiagram``.

Each builder returns ``(spec, diagram)`` from the same config so diagram parameter sums,
``validate_graph_v2(spec)`` counts and compiled PyTorch ``sum(p.numel())`` agree exactly
(BUILD-2.1.AC1, BUILD-2.3.AC1). When ``valid_config`` is ``False`` (e.g. a cross-field
error like ``patch=5`` on ``image=32``), the builder still returns the structured diagram
for SCR-08 Frame D while setting ``spec = None``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from stratal.build.arch_templates import (
    CLIP_B32_TEXT_PARAMS,
    SD_CLIP_TEXT_PARAMS,
    SD_VAE_DECODER_PARAMS,
    SD_VAE_ENCODER_PARAMS,
    SD_VAE_PARAMS,
    UNET_MULTS,
    DiagramColumn,
    DiagramGroup,
    DiagramItem,
    DiagramLink,
    DiagramNode,
    TemplateDiagram,
)
from stratal.build.library import parse_layer_v2
from stratal.build.spec_v2 import (
    BlockCall,
    BlockDef,
    BlockNodeV2,
    EdgeV2,
    GraphSpecV2,
    InputSpec,
    NodeAdvanced,
    NodeV2,
    OutputSpec,
    TemplateOrigin,
)


def _ln(
    nid: str,
    layer: dict[str, Any],
    *,
    advanced: NodeAdvanced | None = None,
) -> NodeV2:
    """Build a typed layer :class:`NodeV2` from a dict spec."""
    return NodeV2(
        id=nid,
        layer=parse_layer_v2(layer),
        advanced=advanced if advanced is not None else NodeAdvanced(),
    )


def _lin(i: int, o: int, bias: bool) -> int:
    return i * o + (o if bias else 0)


def _conv(i: int, o: int, k: int, bias: bool) -> int:
    return i * o * k * k + (o if bias else 0)


def _nrm(d: int, kind: str) -> int:
    return d if kind == "rms" else 2 * d


def _fmt(n: int) -> str:
    return f"{n:,}"


def _attn_p(
    d: int,
    h: int,
    kv: int,
    hd: int,
    *,
    bias: bool,
    qk: bool = False,
    kv_in: int | None = None,
) -> int:
    q_dim, kv_dim = h * hd, kv * hd
    src = kv_in if kv_in is not None else d
    return (
        _lin(d, q_dim, bias)
        + 2 * _lin(src, kv_dim, bias)
        + _lin(q_dim, d, bias)
        + (2 * hd if qk else 0)
    )


def _mlp_p(d: int, ff: int, kind: str, bias: bool) -> int:
    if kind == "swiglu":
        return 3 * d * ff + (2 * ff + d if bias else 0)
    return _lin(d, ff, bias) + _lin(ff, d, bias)


def _norm_layer(kind: str) -> dict[str, Any]:
    return {"type": "rms_norm"} if kind == "rms" else {"type": "layer_norm"}


def _tf_block_nodes(
    *,
    d: int,
    h: int,
    kv: int,
    hd: int,
    ff: int,
    mlp: str,
    bias: bool,
    norm: str,
    sec: str,
    causal: bool = False,
    qk: bool = False,
    cross: int = 0,
    cross_from: str = "the encoder",
    length: str = "L",
    moe: tuple[int, int, bool, int] | None = None,
) -> list[DiagramNode]:
    a = _attn_p(d, h, kv, hd, bias=bias, qk=qk)
    n = _nrm(d, norm)
    heads_txt = f"{h} heads" + (f" · {kv} kv" if kv != h else "")
    norm_ty = "RMSNorm" if norm == "rms" else "LayerNorm"
    nodes: list[DiagramNode] = [
        DiagramNode(id="norm1", ty=norm_ty, out=f"{length} × {d}", parameters=n, section=sec),
        DiagramNode(
            id="attn",
            ty="Causal attention" if causal else "Self-attention",
            kv=heads_txt + (" · qk-norm" if qk else ""),
            out=f"{length} × {d}",
            parameters=a,
            section=sec,
            res=True,
        ),
    ]
    if cross:
        nodes.append(DiagramNode(id="cnorm", ty=norm_ty, parameters=n, section=sec))
        nodes.append(
            DiagramNode(
                id="cross",
                ty="Cross-attention",
                kv=f"{h} heads",
                out=f"reads {cross_from}",
                parameters=_attn_p(d, h, h, hd, bias=bias, kv_in=cross),
                section=sec,
                res=True,
                link="cross",
            )
        )
    nodes.append(DiagramNode(id="norm2", ty=norm_ty, parameters=n, section=sec))
    if moe is not None:
        experts, topk, shared, sff = moe
        one = _mlp_p(d, ff, mlp, bias)
        nodes.append(
            DiagramNode(
                id="router",
                ty="Router",
                kv=f"{experts} experts · top-{topk}",
                out=f"scores {experts} experts",
                parameters=d * experts,
                section="moe",
            )
        )
        nodes.append(
            DiagramNode(
                id="experts",
                ty="Experts",
                kv=f"{experts} × {mlp} {ff}",
                out=f"{topk} of {experts} run per token",
                parameters=experts * one,
                section="moe",
                res=True,
            )
        )
        if shared:
            nodes.append(
                DiagramNode(
                    id="shared",
                    ty="Shared expert",
                    kv=f"{mlp} {sff}",
                    out="runs for every token",
                    parameters=_mlp_p(d, sff, mlp, bias),
                    section="moe",
                )
            )
    else:
        nodes.append(
            DiagramNode(
                id="mlp",
                ty="MLP",
                kv=f"{mlp} {d}→{ff}→{d}",
                out=f"{length} × {d}",
                parameters=_mlp_p(d, ff, mlp, bias),
                section=sec,
                res=True,
            )
        )
    return nodes


def _tpl_meta(tid: str, cfg: dict[str, Any], preset: str | None) -> TemplateOrigin:
    return TemplateOrigin(id=tid, params=dict(cfg), preset=preset)


# ---------------------------------------------------------------------------- 1 & 2. Decoder / MoE


def _build_decoder_or_moe(
    c: dict[str, Any], preset: str | None, valid: bool, *, moe: bool
) -> tuple[GraphSpecV2 | None, TemplateDiagram]:
    tid = "moe" if moe else "decoder"
    vocab, ctx, d = int(c["vocab"]), int(c["ctx"]), int(c["d"])
    pos, norm, tie = str(c["pos"]), str(c["norm"]), bool(c["tie"])
    layers, heads, kv, hd_raw = int(c["layers"]), int(c["heads"]), int(c["kv"]), int(c["hd"])
    ff, mlp, bias, qk = int(c["ff"]), str(c["mlp"]), bool(c["bias"]), bool(c["qk"])
    dropout = float(c["dropout"])
    hd = hd_raw if hd_raw > 0 else max(1, d // max(1, heads))

    n_moe = layers // int(c["every"]) if moe else 0
    dense = layers - n_moe
    experts = int(c["experts"]) if moe else 0
    topk = int(c["topk"]) if moe else 0
    eff = int(c["eff"]) if moe else ff
    shared = bool(c["shared"]) if moe else False
    sff = int(c["sff"]) if moe else 512

    items: list[DiagramItem] = [
        DiagramNode(id="tokens", kv=f"up to {_fmt(ctx)} tokens", out="token ids", lock=True),
        DiagramNode(
            id="embed",
            ty="Embedding",
            kv="tied with output" if tie else "",
            out=f"{_fmt(vocab)} × {d}",
            parameters=vocab * d,
            section="global",
        ),
        DiagramNode(
            id="pos",
            ty="Positions",
            kv=pos,
            out=(
                f"{_fmt(ctx)} × {d}"
                if pos == "learned"
                else "rotates q and k in every layer"
                if pos == "rope"
                else "fixed sin/cos"
            ),
            parameters=ctx * d if pos == "learned" else 0,
            section="global",
        ),
    ]
    if dense > 0:
        items.append(
            DiagramGroup(
                id="block",
                label="Dense layer" if moe else "Decoder layer",
                count=dense,
                nodes=_tf_block_nodes(
                    d=d,
                    h=heads,
                    kv=kv,
                    hd=hd,
                    ff=ff,
                    mlp=mlp,
                    bias=bias,
                    norm=norm,
                    sec="block",
                    causal=True,
                    qk=qk,
                ),
                section="block",
            )
        )
    inactive = 0
    if n_moe > 0:
        every = int(c["every"])
        note = "every layer" if every == 1 else f"every {every}{'nd' if every == 2 else 'th'} layer"
        items.append(
            DiagramGroup(
                id="moeblock",
                label="MoE layer",
                count=n_moe,
                nodes=_tf_block_nodes(
                    d=d,
                    h=heads,
                    kv=kv,
                    hd=hd,
                    ff=eff,
                    mlp=mlp,
                    bias=bias,
                    norm=norm,
                    sec="block",
                    causal=True,
                    qk=qk,
                    moe=(experts, topk, shared, sff),
                ),
                section="moe",
                note=note,
            )
        )
        inactive = n_moe * (experts - topk) * _mlp_p(d, eff, mlp, bias)
    items.append(
        DiagramNode(
            id="final_norm",
            ty="RMSNorm" if norm == "rms" else "LayerNorm",
            parameters=_nrm(d, norm),
            section="global",
        )
    )
    items.append(
        DiagramNode(
            id="output",
            ty="Linear",
            kv="tied to embed" if tie else "",
            out=f"{_fmt(vocab)} scores a token",
            parameters=0 if tie else vocab * d,
            lock=True,
            section="global",
        )
    )
    diagram = TemplateDiagram(
        cols=[
            DiagramColumn(
                key="dec", title="Decoder with experts" if moe else "Decoder", items=items
            )
        ],
        inactive=inactive,
    )
    if not valid:
        return None, diagram

    nodes: list[NodeV2] = [
        _ln("embed", {"type": "embedding", "embedding_dim": d}),
    ]
    edges: list[EdgeV2] = [EdgeV2(src="tokens", dst="embed")]
    prev = "embed"
    if pos == "learned":
        nodes.append(_ln("pos", {"type": "learned_positions", "max_len": ctx}))
        edges.append(EdgeV2(src=prev, dst="pos"))
        prev = "pos"
    elif pos == "sinusoidal":
        nodes.append(_ln("pos", {"type": "positional_encoding"}))
        edges.append(EdgeV2(src=prev, dst="pos"))
        prev = "pos"

    blocks: dict[str, BlockDef] = {}
    if dense > 0:
        blocks["DecoderBlock"] = BlockDef(
            nodes=[
                BlockNodeV2(
                    id="layer",
                    layer={
                        "type": "transformer_layer",
                        "num_heads": heads,
                        "kv_heads": kv,
                        "head_dim": hd_raw,
                        "ff_dim": ff,
                        "mlp": mlp,
                        "norm": norm,
                        "bias": bias,
                        "causal": True,
                        "qk_norm": qk,
                        "use_rope": pos == "rope",
                        "dropout": dropout,
                    },
                )
            ],
            edges=[EdgeV2(src="x", dst="layer")],
            output_sources={"y": ("layer", "out")},
        )
        nodes.append(NodeV2(id="block", block=BlockCall(name="DecoderBlock", repeat=dense)))
        edges.append(EdgeV2(src=prev, dst="block", dst_port="x"))
        prev = "block"

    if n_moe > 0:
        blocks["MoEBlock"] = BlockDef(
            nodes=[
                BlockNodeV2(
                    id="layer",
                    layer={
                        "type": "moe_layer",
                        "num_heads": heads,
                        "kv_heads": kv,
                        "head_dim": hd_raw,
                        "expert_ff": eff,
                        "num_experts": experts,
                        "top_k": topk,
                        "mlp": mlp,
                        "norm": norm,
                        "bias": bias,
                        "shared_expert": shared,
                        "shared_ff": sff,
                        "qk_norm": qk,
                        "use_rope": pos == "rope",
                    },
                )
            ],
            edges=[EdgeV2(src="x", dst="layer")],
            output_sources={"y": ("layer", "out")},
        )
        nodes.append(NodeV2(id="moeblock", block=BlockCall(name="MoEBlock", repeat=n_moe)))
        edges.append(EdgeV2(src=prev, dst="moeblock", dst_port="x"))
        prev = "moeblock"

    nodes.append(_ln("final_norm", _norm_layer(norm)))
    edges.append(EdgeV2(src=prev, dst="final_norm"))
    if tie:
        nodes.append(
            _ln(
                "output",
                {"type": "tied_linear", "out_features": vocab, "bias": False},
                advanced=NodeAdvanced(share_weights_with="embed"),
            )
        )
    else:
        nodes.append(_ln("output", {"type": "linear", "out_features": vocab, "bias": False}))
    edges.append(EdgeV2(src="final_norm", dst="output"))

    spec = GraphSpecV2(
        label=preset or tid,
        inputs={"tokens": InputSpec(kind="tokens", dims=(ctx,), vocab=vocab, source="tokens")},
        outputs={
            "logits": OutputSpec(
                source="output", loss="next_token", target="tokens", weight=1.0, metric="perplexity"
            )
        },
        blocks=blocks,
        nodes=nodes,
        edges=edges,
        template=_tpl_meta(tid, c, preset),
    )
    return spec, diagram


def build_decoder(
    c: dict[str, Any], preset: str | None, valid: bool
) -> tuple[GraphSpecV2 | None, TemplateDiagram]:
    return _build_decoder_or_moe(c, preset, valid, moe=False)


def build_moe(
    c: dict[str, Any], preset: str | None, valid: bool
) -> tuple[GraphSpecV2 | None, TemplateDiagram]:
    return _build_decoder_or_moe(c, preset, valid, moe=True)


# ---------------------------------------------------------------------------- 3. Encoder-only


def build_encoder(
    c: dict[str, Any], preset: str | None, valid: bool
) -> tuple[GraphSpecV2 | None, TemplateDiagram]:
    vocab, ctx, d = int(c["vocab"]), int(c["ctx"]), int(c["d"])
    pos, norm, types, embnorm = str(c["pos"]), str(c["norm"]), int(c["types"]), bool(c["embnorm"])
    layers, heads, ff, mlp = int(c["layers"]), int(c["heads"]), int(c["ff"]), str(c["mlp"])
    bias, prenorm, pooler = bool(c["bias"]), bool(c["prenorm"]), bool(c["pooler"])
    head, classes = str(c["head"]), int(c["classes"])
    hd = max(1, d // max(1, heads))
    norm_ty = "RMSNorm" if norm == "rms" else "LayerNorm"

    items: list[DiagramItem] = [
        DiagramNode(id="tokens", kv=f"up to {_fmt(ctx)} tokens", out="token ids", lock=True),
        DiagramNode(
            id="embed",
            ty="Embedding",
            out=f"{_fmt(vocab)} × {d}",
            parameters=vocab * d,
            section="global",
        ),
        DiagramNode(
            id="pos",
            ty="Positions",
            kv=pos,
            out=f"{_fmt(ctx)} × {d}" if pos == "learned" else "no table",
            parameters=ctx * d if pos == "learned" else 0,
            section="global",
        ),
    ]
    if types:
        items.append(
            DiagramNode(
                id="types",
                ty="Segments",
                kv=f"{types} types",
                out=f"{types} × {d}",
                parameters=types * d,
                section="global",
            )
        )
    if embnorm:
        items.append(
            DiagramNode(id="emb_norm", ty=norm_ty, parameters=_nrm(d, norm), section="global")
        )
    items.append(
        DiagramGroup(
            id="block",
            label="Encoder layer",
            count=layers,
            nodes=_tf_block_nodes(
                d=d, h=heads, kv=heads, hd=hd, ff=ff, mlp=mlp, bias=bias, norm=norm, sec="block"
            ),
            section="block",
            note="pre-norm" if prenorm else "post-norm",
        )
    )
    if prenorm:
        items.append(
            DiagramNode(id="final_norm", ty=norm_ty, parameters=_nrm(d, norm), section="block")
        )
    if pooler:
        items.append(
            DiagramNode(
                id="pooler",
                ty="Pooler",
                kv="first token · tanh",
                out=f"1 × {d}",
                parameters=_lin(d, d, True),
                section="head",
            )
        )
    if head == "classify":
        items.append(
            DiagramNode(
                id="classifier",
                ty="Linear",
                out=f"{classes} classes",
                parameters=_lin(d, classes, True),
                lock=True,
                section="head",
            )
        )
    elif head == "mlm":
        items.append(
            DiagramNode(
                id="mlm",
                ty="MLM head",
                kv="dense, norm, tied decoder",
                out=f"{_fmt(vocab)} scores a token",
                parameters=_lin(d, d, True) + _nrm(d, norm) + vocab,
                lock=True,
                section="head",
            )
        )
    diagram = TemplateDiagram(cols=[DiagramColumn(key="enc", title="Encoder", items=items)])
    if not valid:
        return None, diagram

    nodes: list[NodeV2] = [_ln("embed", {"type": "embedding", "embedding_dim": d})]
    edges: list[EdgeV2] = [EdgeV2(src="tokens", dst="embed")]
    prev = "embed"
    if pos == "learned":
        nodes.append(_ln("pos", {"type": "learned_positions", "max_len": ctx}))
        edges.append(EdgeV2(src=prev, dst="pos"))
        prev = "pos"
    elif pos == "sinusoidal":
        nodes.append(_ln("pos", {"type": "positional_encoding"}))
        edges.append(EdgeV2(src=prev, dst="pos"))
        prev = "pos"
    if types:
        nodes.append(
            _ln(
                "seg_table",
                {"type": "constant_tensor", "dims": [types, d], "learnable": True},
            )
        )
        nodes.append(_ln("seg_zero", {"type": "slice", "axis": 0, "start": 0, "end": 1}))
        nodes.append(_ln("seg_rep", {"type": "repeat_expand", "axis": 0, "times": ctx}))
        nodes.append(_ln("add_seg", {"type": "add"}))
        edges.extend(
            [
                EdgeV2(src="seg_table", dst="seg_zero"),
                EdgeV2(src="seg_zero", dst="seg_rep"),
                EdgeV2(src=prev, dst="add_seg", dst_port="a"),
                EdgeV2(src="seg_rep", dst="add_seg", dst_port="b"),
            ]
        )
        prev = "add_seg"
    if embnorm:
        nodes.append(_ln("emb_norm", _norm_layer(norm)))
        edges.append(EdgeV2(src=prev, dst="emb_norm"))
        prev = "emb_norm"

    blocks = {
        "EncoderBlock": BlockDef(
            nodes=[
                BlockNodeV2(
                    id="layer",
                    layer={
                        "type": "transformer_layer",
                        "num_heads": heads,
                        "kv_heads": heads,
                        "ff_dim": ff,
                        "mlp": mlp,
                        "norm": norm,
                        "bias": bias,
                        "causal": False,
                        "use_rope": pos == "rope",
                    },
                )
            ],
            edges=[EdgeV2(src="x", dst="layer")],
            output_sources={"y": ("layer", "out")},
        )
    }
    nodes.append(NodeV2(id="block", block=BlockCall(name="EncoderBlock", repeat=layers)))
    edges.append(EdgeV2(src=prev, dst="block", dst_port="x"))
    prev = "block"
    if prenorm:
        nodes.append(_ln("final_norm", _norm_layer(norm)))
        edges.append(EdgeV2(src=prev, dst="final_norm"))
        prev = "final_norm"
    if pooler:
        nodes.append(_ln("cls_pool", {"type": "pool_tokens", "mode": "cls"}))
        nodes.append(_ln("pooler_fc", {"type": "linear", "out_features": d, "bias": True}))
        nodes.append(_ln("pooler_act", {"type": "tanh"}))
        edges.extend(
            [
                EdgeV2(src=prev, dst="cls_pool"),
                EdgeV2(src="cls_pool", dst="pooler_fc"),
                EdgeV2(src="pooler_fc", dst="pooler_act"),
            ]
        )
        prev = "pooler_act"

    if head == "classify":
        if not pooler:
            nodes.append(_ln("pool", {"type": "pool_tokens", "mode": "cls"}))
            edges.append(EdgeV2(src=prev, dst="pool"))
            prev = "pool"
        nodes.append(_ln("classifier", {"type": "linear", "out_features": classes, "bias": True}))
        edges.append(EdgeV2(src=prev, dst="classifier"))
        out_spec = {
            "logits": OutputSpec(
                source="classifier", loss="cross_entropy", target="label", metric="accuracy"
            )
        }
    elif head == "mlm":
        nodes.append(_ln("mlm_fc", {"type": "linear", "out_features": d, "bias": True}))
        nodes.append(_ln("mlm_norm", _norm_layer(norm)))
        nodes.append(
            _ln(
                "mlm_out",
                {"type": "tied_linear", "out_features": vocab, "bias": True},
                advanced=NodeAdvanced(share_weights_with="embed"),
            )
        )
        edges.extend(
            [
                EdgeV2(src=prev, dst="mlm_fc"),
                EdgeV2(src="mlm_fc", dst="mlm_norm"),
                EdgeV2(src="mlm_norm", dst="mlm_out"),
            ]
        )
        out_spec = {
            "logits": OutputSpec(
                source="mlm_out", loss="next_token", target="tokens", metric="perplexity"
            )
        }
    else:
        out_spec = {"features": OutputSpec(source=prev, loss="none", target="label", metric="none")}

    spec = GraphSpecV2(
        label=preset or "encoder",
        inputs={"tokens": InputSpec(kind="tokens", dims=(ctx,), vocab=vocab, source="tokens")},
        outputs=out_spec,
        blocks=blocks,
        nodes=nodes,
        edges=edges,
        template=_tpl_meta("encoder", c, preset),
    )
    return spec, diagram


# ---------------------------------------------------------------------------- 4. Encoder-decoder


def _decoder_cross_block_def(
    *, d: int, heads: int, ff: int, mlp: str, norm: str, bias: bool, use_rope: bool
) -> BlockDef:
    norm_l = _norm_layer(norm)
    mlp_nodes: list[BlockNodeV2]
    mlp_edges: list[EdgeV2]
    if mlp == "swiglu":
        mlp_nodes = [
            BlockNodeV2(id="mlp", layer={"type": "swiglu", "hidden_dim": ff, "bias": bias})
        ]
        mlp_edges = [EdgeV2(src="norm2", dst="mlp")]
        mlp_out = "mlp"
    else:
        act = "gelu" if mlp == "gelu" else "relu"
        mlp_nodes = [
            BlockNodeV2(id="fc1", layer={"type": "linear", "out_features": ff, "bias": bias}),
            BlockNodeV2(id="act", layer={"type": act}),
            BlockNodeV2(id="fc2", layer={"type": "linear", "out_features": d, "bias": bias}),
        ]
        mlp_edges = [
            EdgeV2(src="norm2", dst="fc1"),
            EdgeV2(src="fc1", dst="act"),
            EdgeV2(src="act", dst="fc2"),
        ]
        mlp_out = "fc2"

    return BlockDef(
        inputs=["x", "memory"],
        output_sources={"y": ("add3", "out")},
        nodes=[
            BlockNodeV2(id="norm1", layer=norm_l),
            BlockNodeV2(
                id="self_attn",
                layer={
                    "type": "gqa",
                    "num_heads": heads,
                    "kv_heads": heads,
                    "bias": bias,
                    "causal": True,
                    "use_rope": use_rope,
                },
            ),
            BlockNodeV2(id="add1", layer={"type": "add"}),
            BlockNodeV2(id="cnorm", layer=norm_l),
            BlockNodeV2(
                id="cross_attn",
                layer={"type": "cross_attention", "num_heads": heads, "bias": bias},
            ),
            BlockNodeV2(id="add2", layer={"type": "add"}),
            BlockNodeV2(id="norm2", layer=norm_l),
            *mlp_nodes,
            BlockNodeV2(id="add3", layer={"type": "add"}),
        ],
        edges=[
            EdgeV2(src="x", dst="norm1"),
            EdgeV2(src="norm1", dst="self_attn"),
            EdgeV2(src="x", dst="add1", dst_port="a"),
            EdgeV2(src="self_attn", dst="add1", dst_port="b"),
            EdgeV2(src="add1", dst="cnorm"),
            EdgeV2(src="cnorm", dst="cross_attn", dst_port="q"),
            EdgeV2(src="memory", dst="cross_attn", dst_port="kv"),
            EdgeV2(src="add1", dst="add2", dst_port="a"),
            EdgeV2(src="cross_attn", dst="add2", dst_port="b"),
            EdgeV2(src="add2", dst="norm2"),
            *mlp_edges,
            EdgeV2(src="add2", dst="add3", dst_port="a"),
            EdgeV2(src=mlp_out, dst="add3", dst_port="b"),
        ],
    )


def build_encdec(
    c: dict[str, Any], preset: str | None, valid: bool
) -> tuple[GraphSpecV2 | None, TemplateDiagram]:
    vocab, ctx, d = int(c["vocab"]), int(c["ctx"]), int(c["d"])
    pos, norm, tie = str(c["pos"]), str(c["norm"]), bool(c["tie"])
    enc_n, dec_n, heads = int(c["enc"]), int(c["dec"]), int(c["heads"])
    ff, mlp, bias = int(c["ff"]), str(c["mlp"]), bool(c["bias"])
    hd = max(1, d // max(1, heads))
    pos_p = ctx * d if pos == "learned" else 0
    norm_ty = "RMSNorm" if norm == "rms" else "LayerNorm"

    e_items: list[DiagramItem] = [
        DiagramNode(id="source", kv=f"up to {ctx} tokens", out="token ids", lock=True),
        DiagramNode(
            id="embed",
            ty="Embedding",
            kv="shared",
            out=f"{_fmt(vocab)} × {d}",
            parameters=vocab * d,
            section="global",
        ),
        DiagramNode(
            id="pos",
            ty="Positions",
            kv=f"{pos} · shared",
            out=f"{ctx} × {d}" if pos == "learned" else "no table",
            parameters=pos_p,
            section="global",
        ),
        DiagramGroup(
            id="enc",
            label="Encoder layer",
            count=enc_n,
            nodes=_tf_block_nodes(
                d=d, h=heads, kv=heads, hd=hd, ff=ff, mlp=mlp, bias=bias, norm=norm, sec="encoder"
            ),
            section="encoder",
        ),
        DiagramNode(
            id="enc_norm",
            ty=norm_ty,
            out=f"memory · L × {d}",
            parameters=_nrm(d, norm),
            section="encoder",
        ),
    ]
    d_items: list[DiagramItem] = [
        DiagramNode(id="target", kv="shifted right", out="token ids", lock=True),
        DiagramNode(
            id="embed2", ty="Embedding", kv="the same weights", parameters=0, section="global"
        ),
        DiagramNode(id="pos2", ty="Positions", kv="the same table", parameters=0, section="global"),
        DiagramGroup(
            id="dec",
            label="Decoder layer",
            count=dec_n,
            nodes=_tf_block_nodes(
                d=d,
                h=heads,
                kv=heads,
                hd=hd,
                ff=ff,
                mlp=mlp,
                bias=bias,
                norm=norm,
                sec="decoder",
                causal=True,
                cross=d,
            ),
            section="decoder",
        ),
        DiagramNode(id="dec_norm", ty=norm_ty, parameters=_nrm(d, norm), section="decoder"),
        DiagramNode(
            id="output",
            ty="Linear",
            kv="tied to embed" if tie else "",
            out=f"{_fmt(vocab)} scores a token",
            parameters=0 if tie else vocab * d,
            lock=True,
            section="global",
        ),
    ]
    diagram = TemplateDiagram(
        cols=[
            DiagramColumn(key="e", title="Encoder", items=e_items),
            DiagramColumn(key="d", title="Decoder", items=d_items),
        ],
        links=[DiagramLink(from_ref=("e", "enc_norm"), to_ref=("d", "dec"), label="memory")],
    )
    if not valid:
        return None, diagram

    blocks: dict[str, BlockDef] = {
        "EncBlock": BlockDef(
            nodes=[
                BlockNodeV2(
                    id="layer",
                    layer={
                        "type": "transformer_layer",
                        "num_heads": heads,
                        "kv_heads": heads,
                        "ff_dim": ff,
                        "mlp": mlp,
                        "norm": norm,
                        "bias": bias,
                        "causal": False,
                        "use_rope": pos == "rope",
                    },
                )
            ],
            edges=[EdgeV2(src="x", dst="layer")],
            output_sources={"y": ("layer", "out")},
        ),
        "DecBlock": _decoder_cross_block_def(
            d=d, heads=heads, ff=ff, mlp=mlp, norm=norm, bias=bias, use_rope=(pos == "rope")
        ),
    }
    nodes: list[NodeV2] = [
        _ln("embed", {"type": "embedding", "embedding_dim": d}),
        _ln(
            "embed2",
            {"type": "embedding", "embedding_dim": d},
            advanced=NodeAdvanced(share_weights_with="embed"),
        ),
    ]
    edges: list[EdgeV2] = [
        EdgeV2(src="source", dst="embed"),
        EdgeV2(src="target", dst="embed2"),
    ]
    e_prev, d_prev = "embed", "embed2"
    if pos == "learned":
        nodes.append(_ln("pos", {"type": "learned_positions", "max_len": ctx}))
        nodes.append(
            _ln(
                "pos2",
                {"type": "learned_positions", "max_len": ctx},
                advanced=NodeAdvanced(share_weights_with="pos"),
            )
        )
        edges.extend([EdgeV2(src=e_prev, dst="pos"), EdgeV2(src=d_prev, dst="pos2")])
        e_prev, d_prev = "pos", "pos2"
    elif pos == "sinusoidal":
        nodes.append(_ln("pos", {"type": "positional_encoding"}))
        nodes.append(_ln("pos2", {"type": "positional_encoding"}))
        edges.extend([EdgeV2(src=e_prev, dst="pos"), EdgeV2(src=d_prev, dst="pos2")])
        e_prev, d_prev = "pos", "pos2"

    nodes.extend(
        [
            NodeV2(id="enc", block=BlockCall(name="EncBlock", repeat=enc_n)),
            _ln("enc_norm", _norm_layer(norm)),
            NodeV2(id="dec", block=BlockCall(name="DecBlock", repeat=dec_n)),
            _ln("dec_norm", _norm_layer(norm)),
            _ln(
                "output",
                (
                    {"type": "tied_linear", "out_features": vocab, "bias": False}
                    if tie
                    else {"type": "linear", "out_features": vocab, "bias": False}
                ),
                advanced=NodeAdvanced(share_weights_with="embed") if tie else NodeAdvanced(),
            ),
        ]
    )
    edges.extend(
        [
            EdgeV2(src=e_prev, dst="enc", dst_port="x"),
            EdgeV2(src="enc", dst="enc_norm"),
            EdgeV2(src=d_prev, dst="dec", dst_port="x"),
            EdgeV2(src="enc_norm", dst="dec", dst_port="memory"),
            EdgeV2(src="dec", dst="dec_norm"),
            EdgeV2(src="dec_norm", dst="output"),
        ]
    )
    spec = GraphSpecV2(
        label=preset or "encdec",
        inputs={
            "source": InputSpec(kind="tokens", dims=(ctx,), vocab=vocab, source="source"),
            "target": InputSpec(kind="tokens", dims=(ctx,), vocab=vocab, source="target"),
        },
        outputs={
            "logits": OutputSpec(
                source="output", loss="next_token", target="target", metric="perplexity"
            )
        },
        blocks=blocks,
        nodes=nodes,
        edges=edges,
        template=_tpl_meta("encdec", c, preset),
    )
    return spec, diagram


# ---------------------------------------------------------------------------- 5. ViT


def _vit_tower_diagram(
    *,
    image: int,
    patch: int,
    pool: str,
    vpos: str,
    d: int,
    layers: int,
    heads: int,
    ff: int,
    sec: str,
    block_sec: str,
    block_label: str = "Encoder layer",
    prenorm_emb: bool = False,
    patch_bias: bool = True,
) -> list[DiagramItem]:
    n = (image // max(1, patch)) ** 2
    tok = n + (1 if pool == "cls" else 0)
    hd = max(1, d // max(1, heads))
    items: list[DiagramItem] = [
        DiagramNode(id="image", kv=f"3 × {image} × {image}", out="pixels", lock=True),
        DiagramNode(
            id="patch",
            ty="Patch embedding",
            kv=f"{patch}×{patch} conv",
            out=f"{n} patches × {d}",
            parameters=_conv(3, d, patch, patch_bias),
            section=sec,
        ),
    ]
    if pool == "cls":
        items.append(
            DiagramNode(
                id="cls", ty="Class token", kv="learned", out=f"1 × {d}", parameters=d, section=sec
            )
        )
    items.append(
        DiagramNode(
            id="pos",
            ty="Positions",
            kv=vpos,
            out=f"{tok} × {d}",
            parameters=tok * d if vpos == "learned" else 0,
            section=sec,
        )
    )
    if prenorm_emb:
        items.append(DiagramNode(id="pre_norm", ty="LayerNorm", parameters=2 * d, section=sec))
    items.append(
        DiagramGroup(
            id="vblock",
            label=block_label,
            count=layers,
            nodes=_tf_block_nodes(
                d=d,
                h=heads,
                kv=heads,
                hd=hd,
                ff=ff,
                mlp="gelu",
                bias=True,
                norm="layer",
                sec=block_sec,
                length=str(tok),
            ),
            section=block_sec,
        )
    )
    items.append(
        DiagramNode(
            id="final_norm",
            ty="LayerNorm",
            kv="on the class token" if pool == "cls" else "after mean pool",
            out=f"1 × {d}",
            parameters=2 * d,
            section=sec,
        )
    )
    return items


def build_vit(
    c: dict[str, Any], preset: str | None, valid: bool
) -> tuple[GraphSpecV2 | None, TemplateDiagram]:
    image, patch = int(c["image"]), int(c["patch"])
    pool, vpos = str(c["pool"]), str(c["vpos"])
    d, layers, heads, ff = int(c["d"]), int(c["layers"]), int(c["heads"]), int(c["ff"])
    dropout, classes = float(c["dropout"]), int(c["classes"])

    items = _vit_tower_diagram(
        image=image,
        patch=patch,
        pool=pool,
        vpos=vpos,
        d=d,
        layers=layers,
        heads=heads,
        ff=ff,
        sec="global",
        block_sec="block",
    )
    items.append(
        DiagramNode(
            id="head",
            ty="Linear",
            out=f"{classes} classes",
            parameters=_lin(d, classes, True),
            lock=True,
            section="head",
        )
    )
    diagram = TemplateDiagram(cols=[DiagramColumn(key="v", title="ViT", items=items)])
    if not valid:
        return None, diagram

    nodes: list[NodeV2] = [
        _ln(
            "patch",
            {"type": "patchify", "patch_size": patch, "out_channels": d, "bias": True},
        ),
    ]
    edges: list[EdgeV2] = [EdgeV2(src="image", dst="patch")]
    prev = "patch"
    if pool == "cls":
        nodes.append(_ln("cls_tok", {"type": "constant_tensor", "dims": [1, d], "learnable": True}))
        nodes.append(_ln("add_cls", {"type": "concat", "axis": 0}))
        edges.extend(
            [
                EdgeV2(src="cls_tok", dst="add_cls", dst_port="a"),
                EdgeV2(src="patch", dst="add_cls", dst_port="b"),
            ]
        )
        prev = "add_cls"
    if vpos == "learned":
        nodes.append(_ln("pos", {"type": "learned_positions"}))
    else:
        nodes.append(_ln("pos", {"type": "positional_encoding"}))
    edges.append(EdgeV2(src=prev, dst="pos"))
    prev = "pos"

    blocks = {
        "ViTBlock": BlockDef(
            nodes=[
                BlockNodeV2(
                    id="layer",
                    layer={
                        "type": "transformer_layer",
                        "num_heads": heads,
                        "kv_heads": heads,
                        "ff_dim": ff,
                        "mlp": "gelu",
                        "norm": "layer",
                        "bias": True,
                        "causal": False,
                        "dropout": dropout,
                    },
                )
            ],
            edges=[EdgeV2(src="x", dst="layer")],
            output_sources={"y": ("layer", "out")},
        )
    }
    nodes.extend(
        [
            NodeV2(id="vblock", block=BlockCall(name="ViTBlock", repeat=layers)),
            _ln(
                "pool_tok",
                {"type": "pool_tokens", "mode": "cls" if pool == "cls" else "mean"},
            ),
            _ln("final_norm", {"type": "layer_norm"}),
            _ln("head", {"type": "linear", "out_features": classes, "bias": True}),
        ]
    )
    edges.extend(
        [
            EdgeV2(src=prev, dst="vblock", dst_port="x"),
            EdgeV2(src="vblock", dst="pool_tok"),
            EdgeV2(src="pool_tok", dst="final_norm"),
            EdgeV2(src="final_norm", dst="head"),
        ]
    )
    spec = GraphSpecV2(
        label=preset or "vit",
        inputs={"image": InputSpec(kind="image", dims=(3, image, image), source="image")},
        outputs={
            "logits": OutputSpec(
                source="head", loss="cross_entropy", target="label", metric="accuracy"
            )
        },
        blocks=blocks,
        nodes=nodes,
        edges=edges,
        template=_tpl_meta("vit", c, preset),
    )
    return spec, diagram


# ---------------------------------------------------------------------------- 6. Multimodal


def build_multimodal(
    c: dict[str, Any], preset: str | None, valid: bool
) -> tuple[GraphSpecV2 | None, TemplateDiagram]:
    variant, proj = str(c["variant"]), int(c["proj"])
    image, patch = int(c["image"]), int(c["patch"])
    vd, vl, vh, vff = int(c["vd"]), int(c["vl"]), int(c["vh"]), int(c["vff"])
    vocab, ctx = int(c["vocab"]), int(c["ctx"])
    td, tl, th, tff = int(c["td"]), int(c["tl"]), int(c["th"]), int(c["tff"])
    thd = max(1, td // max(1, th))

    v_items = _vit_tower_diagram(
        image=image,
        patch=patch,
        pool="cls",
        vpos="learned",
        d=vd,
        layers=vl,
        heads=vh,
        ff=vff,
        sec="vision",
        block_sec="vision",
        block_label="Image layer",
        prenorm_emb=(variant == "dual"),
        patch_bias=False,
    )
    n_vis_tokens = (image // max(1, patch)) ** 2 + 1
    total_hybrid_len = n_vis_tokens + ctx
    t_items: list[DiagramItem] = [
        DiagramNode(id="caption", kv=f"up to {ctx} tokens", out="token ids", lock=True),
        DiagramNode(
            id="tembed",
            ty="Embedding",
            out=f"{_fmt(vocab)} × {td}",
            parameters=vocab * td,
            section="text",
        ),
        DiagramNode(
            id="tpos",
            ty="Positions",
            kv="learned",
            out=f"{total_hybrid_len if variant == 'hybrid' else ctx} × {td}",
            parameters=(total_hybrid_len if variant == "hybrid" else ctx) * td,
            section="text",
        ),
    ]
    links: list[DiagramLink] = []
    if variant == "dual":
        v_items.append(
            DiagramNode(
                id="vproj",
                ty="Projection",
                kv="no bias",
                out=f"1 × {proj}",
                parameters=vd * proj,
                section="global",
            )
        )
        t_items.extend(
            [
                DiagramGroup(
                    id="tblock",
                    label="Text layer",
                    count=tl,
                    nodes=_tf_block_nodes(
                        d=td,
                        h=th,
                        kv=th,
                        hd=thd,
                        ff=tff,
                        mlp="gelu",
                        bias=True,
                        norm="layer",
                        sec="text",
                        causal=True,
                    ),
                    section="text",
                ),
                DiagramNode(id="tnorm", ty="LayerNorm", parameters=2 * td, section="text"),
                DiagramNode(
                    id="tproj",
                    ty="Projection",
                    kv="no bias",
                    out=f"1 × {proj}",
                    parameters=td * proj,
                    section="global",
                ),
                DiagramNode(
                    id="scale",
                    ty="Temperature",
                    kv="learned log-scale",
                    out="image–text similarities",
                    parameters=1,
                    lock=True,
                    section="global",
                ),
            ]
        )
        links.append(
            DiagramLink(from_ref=("v", "vproj"), to_ref=("t", "scale"), label="image vector")
        )
    elif variant == "hybrid":
        v_items.extend(
            [
                DiagramNode(
                    id="vproj1",
                    ty="MLP projector (1)",
                    kv="GELU",
                    out=f"{n_vis_tokens} × {td}",
                    parameters=_lin(vd, td, True),
                    section="global",
                ),
                DiagramNode(
                    id="vproj2",
                    ty="MLP projector (2)",
                    kv="into decoder width",
                    out=f"{n_vis_tokens} × {td}",
                    parameters=_lin(td, td, True),
                    section="global",
                ),
            ]
        )
        t_items.extend(
            [
                DiagramGroup(
                    id="tblock",
                    label="Hybrid VLM decoder layer",
                    count=tl,
                    nodes=_tf_block_nodes(
                        d=td,
                        h=th,
                        kv=th,
                        hd=thd,
                        ff=tff,
                        mlp="gelu",
                        bias=True,
                        norm="layer",
                        sec="text",
                        causal=True,
                    ),
                    section="text",
                ),
                DiagramNode(id="tnorm", ty="LayerNorm", parameters=2 * td, section="text"),
                DiagramNode(
                    id="lm",
                    ty="Linear",
                    kv="tied to embed",
                    out=f"{_fmt(vocab)} scores a token",
                    parameters=0,
                    lock=True,
                    section="text",
                ),
            ]
        )
        links.append(
            DiagramLink(
                from_ref=("v", "vproj2"),
                to_ref=("t", "tpos"),
                label="visual prefix tokens",
            )
        )
    else:
        v_items.append(
            DiagramNode(
                id="vproj",
                ty="Linear",
                kv="into the text width",
                out=f"tokens × {td}",
                parameters=_lin(vd, td, True),
                section="global",
            )
        )
        t_items.extend(
            [
                DiagramGroup(
                    id="tblock",
                    label="Text decoder layer",
                    count=tl,
                    nodes=_tf_block_nodes(
                        d=td,
                        h=th,
                        kv=th,
                        hd=thd,
                        ff=tff,
                        mlp="gelu",
                        bias=True,
                        norm="layer",
                        sec="text",
                        causal=True,
                        cross=td,
                        cross_from="the image",
                    ),
                    section="text",
                ),
                DiagramNode(id="tnorm", ty="LayerNorm", parameters=2 * td, section="text"),
                DiagramNode(
                    id="lm",
                    ty="Linear",
                    kv="tied to embed",
                    out=f"{_fmt(vocab)} scores a token",
                    parameters=0,
                    lock=True,
                    section="text",
                ),
            ]
        )
        links.append(
            DiagramLink(from_ref=("v", "vproj"), to_ref=("t", "tblock"), label="image tokens")
        )

    diagram = TemplateDiagram(
        cols=[
            DiagramColumn(key="v", title="Image tower", items=v_items),
            DiagramColumn(
                key="t",
                title=(
                    "Text tower"
                    if variant == "dual"
                    else ("Hybrid VLM decoder" if variant == "hybrid" else "Caption decoder")
                ),
                items=t_items,
            ),
        ],
        links=links,
    )
    if not valid:
        return None, diagram

    blocks: dict[str, BlockDef] = {
        "ImageBlock": BlockDef(
            nodes=[
                BlockNodeV2(
                    id="layer",
                    layer={
                        "type": "transformer_layer",
                        "num_heads": vh,
                        "kv_heads": vh,
                        "ff_dim": vff,
                        "mlp": "gelu",
                        "norm": "layer",
                        "bias": True,
                        "causal": False,
                    },
                )
            ],
            edges=[EdgeV2(src="x", dst="layer")],
            output_sources={"y": ("layer", "out")},
        )
    }
    nodes: list[NodeV2] = [
        _ln(
            "patch",
            {"type": "patchify", "patch_size": patch, "out_channels": vd, "bias": False},
        ),
        _ln("cls_tok", {"type": "constant_tensor", "dims": [1, vd], "learnable": True}),
        _ln("add_cls", {"type": "concat", "axis": 0}),
        _ln("vpos", {"type": "learned_positions"}),
    ]
    edges: list[EdgeV2] = [
        EdgeV2(src="image", dst="patch"),
        EdgeV2(src="cls_tok", dst="add_cls", dst_port="a"),
        EdgeV2(src="patch", dst="add_cls", dst_port="b"),
        EdgeV2(src="add_cls", dst="vpos"),
    ]
    v_prev = "vpos"
    if variant == "dual":
        nodes.append(_ln("pre_norm", {"type": "layer_norm"}))
        edges.append(EdgeV2(src=v_prev, dst="pre_norm"))
        v_prev = "pre_norm"
    nodes.append(NodeV2(id="vblock", block=BlockCall(name="ImageBlock", repeat=vl)))
    edges.append(EdgeV2(src=v_prev, dst="vblock", dst_port="x"))

    nodes.append(_ln("tembed", {"type": "embedding", "embedding_dim": td}))
    edges.append(EdgeV2(src="caption", dst="tembed"))
    if variant != "hybrid":
        nodes.append(_ln("tpos", {"type": "learned_positions", "max_len": ctx}))
        edges.append(EdgeV2(src="tembed", dst="tpos"))

    if variant == "dual":
        blocks["TextBlock"] = BlockDef(
            nodes=[
                BlockNodeV2(
                    id="layer",
                    layer={
                        "type": "transformer_layer",
                        "num_heads": th,
                        "kv_heads": th,
                        "ff_dim": tff,
                        "mlp": "gelu",
                        "norm": "layer",
                        "bias": True,
                        "causal": True,
                    },
                )
            ],
            edges=[EdgeV2(src="x", dst="layer")],
            output_sources={"y": ("layer", "out")},
        )
        nodes.extend(
            [
                _ln("vpool", {"type": "pool_tokens", "mode": "cls"}),
                _ln("vnorm", {"type": "layer_norm"}),
                _ln("vproj", {"type": "linear", "out_features": proj, "bias": False}),
                NodeV2(id="tblock", block=BlockCall(name="TextBlock", repeat=tl)),
                _ln("tpool", {"type": "pool_tokens", "mode": "last"}),
                _ln("tnorm", {"type": "layer_norm"}),
                _ln("tproj", {"type": "linear", "out_features": proj, "bias": False}),
                _ln("match", {"type": "contrastive_head"}),
            ]
        )
        edges.extend(
            [
                EdgeV2(src="vblock", dst="vpool"),
                EdgeV2(src="vpool", dst="vnorm"),
                EdgeV2(src="vnorm", dst="vproj"),
                EdgeV2(src="tpos", dst="tblock", dst_port="x"),
                EdgeV2(src="tblock", dst="tpool"),
                EdgeV2(src="tpool", dst="tnorm"),
                EdgeV2(src="tnorm", dst="tproj"),
                EdgeV2(src="vproj", dst="match", dst_port="image"),
                EdgeV2(src="tproj", dst="match", dst_port="text"),
            ]
        )
        outputs = {
            "match": OutputSpec(
                source="match", loss="contrastive", target="pair", weight=1.0, metric="recall_at_5"
            )
        }
    elif variant == "hybrid":
        blocks["HybridDecBlock"] = BlockDef(
            nodes=[
                BlockNodeV2(
                    id="layer",
                    layer={
                        "type": "transformer_layer",
                        "num_heads": th,
                        "kv_heads": th,
                        "ff_dim": tff,
                        "mlp": "gelu",
                        "norm": "layer",
                        "bias": True,
                        "causal": True,
                    },
                )
            ],
            edges=[EdgeV2(src="x", dst="layer")],
            output_sources={"y": ("layer", "out")},
        )
        nodes.extend(
            [
                _ln("vnorm", {"type": "layer_norm"}),
                _ln("vproj1", {"type": "linear", "out_features": td, "bias": True}),
                _ln("vproj_act", {"type": "gelu"}),
                _ln("vproj2", {"type": "linear", "out_features": td, "bias": True}),
                _ln("vconcat", {"type": "concat", "axis": 0}),
                _ln("tpos", {"type": "learned_positions", "max_len": total_hybrid_len}),
                NodeV2(id="tblock", block=BlockCall(name="HybridDecBlock", repeat=tl)),
                _ln("tnorm", {"type": "layer_norm"}),
                _ln(
                    "lm",
                    {"type": "tied_linear", "out_features": vocab, "bias": False},
                    advanced=NodeAdvanced(share_weights_with="tembed"),
                ),
            ]
        )
        edges.extend(
            [
                EdgeV2(src="vblock", dst="vnorm"),
                EdgeV2(src="vnorm", dst="vproj1"),
                EdgeV2(src="vproj1", dst="vproj_act"),
                EdgeV2(src="vproj_act", dst="vproj2"),
                EdgeV2(src="vproj2", dst="vconcat", dst_port="a"),
                EdgeV2(src="tembed", dst="vconcat", dst_port="b"),
                EdgeV2(src="vconcat", dst="tpos"),
                EdgeV2(src="tpos", dst="tblock", dst_port="x"),
                EdgeV2(src="tblock", dst="tnorm"),
                EdgeV2(src="tnorm", dst="lm"),
            ]
        )
        outputs = {
            "caption": OutputSpec(
                source="lm", loss="next_token", target="caption", weight=1.0, metric="perplexity"
            )
        }
    else:
        blocks["CaptionDecBlock"] = _decoder_cross_block_def(
            d=td, heads=th, ff=tff, mlp="gelu", norm="layer", bias=True, use_rope=False
        )
        nodes.extend(
            [
                _ln("vnorm", {"type": "layer_norm"}),
                _ln("vproj", {"type": "linear", "out_features": td, "bias": True}),
                NodeV2(id="tblock", block=BlockCall(name="CaptionDecBlock", repeat=tl)),
                _ln("tnorm", {"type": "layer_norm"}),
                _ln(
                    "lm",
                    {"type": "tied_linear", "out_features": vocab, "bias": False},
                    advanced=NodeAdvanced(share_weights_with="tembed"),
                ),
            ]
        )
        edges.extend(
            [
                EdgeV2(src="vblock", dst="vnorm"),
                EdgeV2(src="vnorm", dst="vproj"),
                EdgeV2(src="tpos", dst="tblock", dst_port="x"),
                EdgeV2(src="vproj", dst="tblock", dst_port="memory"),
                EdgeV2(src="tblock", dst="tnorm"),
                EdgeV2(src="tnorm", dst="lm"),
            ]
        )
        outputs = {
            "caption": OutputSpec(
                source="lm", loss="next_token", target="caption", weight=1.0, metric="perplexity"
            )
        }

    spec = GraphSpecV2(
        label=preset or "multimodal",
        inputs={
            "image": InputSpec(kind="image", dims=(3, image, image), source="image"),
            "caption": InputSpec(kind="tokens", dims=(ctx,), vocab=vocab, source="caption"),
        },
        outputs=outputs,
        blocks=blocks,
        nodes=nodes,
        edges=edges,
        template=_tpl_meta("multimodal", c, preset),
    )
    return spec, diagram


# ---------------------------------------------------------------------------- 7. GAN (DCGAN)


def build_gan(
    c: dict[str, Any], preset: str | None, valid: bool
) -> tuple[GraphSpecV2 | None, TemplateDiagram]:
    size, nz, ngf = int(c["size"]), int(c["nz"]), int(c["ngf"])
    gnorm, ndf, dnorm = str(c["gnorm"]), int(c["ndf"]), str(c["dnorm"])
    cond, classes = str(c["cond"]), int(c["classes"])

    m = int(math.log2(size)) - 2
    top = ngf * (2 ** (m - 1))
    nz_in = nz * (2 if cond == "class" else 1)

    def _bn_g(ch: int) -> int:
        return 2 * ch if gnorm == "batch" else 0

    def _bn_d(ch: int) -> int:
        return 2 * ch if dnorm == "batch" else 0

    g_items: list[DiagramItem] = [DiagramNode(id="z", kv=f"{nz} numbers", out="noise", lock=True)]
    if cond == "class":
        g_items.append(
            DiagramNode(
                id="gclass",
                ty="Class embedding",
                kv="joined to z",
                out=f"{classes} × {nz}",
                parameters=classes * nz,
                section="global",
            )
        )
    g_in_p = _conv(nz_in, top, 4, False) + _bn_g(top)
    g_items.append(
        DiagramNode(
            id="g_in",
            ty="ConvTranspose",
            kv=f"4×4 · {top} ch",
            out=f"4 × 4 × {top}",
            parameters=g_in_p,
            section="gen",
        )
    )
    up_p, ch = 0, top
    kv_g: list[str] = []
    for _ in range(1, m):
        up_p += _conv(ch, ch // 2, 4, False) + _bn_g(ch // 2)
        kv_g.append(f"{ch}→{ch // 2}")
        ch //= 2
    g_items.append(
        DiagramGroup(
            id="g_up",
            label="Up block",
            count=m - 1,
            nodes=[
                DiagramNode(
                    id="convT",
                    ty="ConvTranspose",
                    kv="4×4 · stride 2",
                    out="size doubles, channels halve",
                    section="gen",
                ),
                DiagramNode(
                    id="gbn",
                    ty="BatchNorm · ReLU" if gnorm == "batch" else "ReLU",
                    out=" · ".join(kv_g),
                    section="gen",
                ),
            ],
            section="gen",
            ptotal=up_p,
        )
    )
    g_out_p = _conv(ngf, 3, 4, False)
    g_items.append(
        DiagramNode(
            id="g_out",
            ty="ConvTranspose",
            kv="4×4 · tanh",
            out=f"3 × {size} × {size}",
            parameters=g_out_p,
            lock=True,
            section="gen",
        )
    )

    d_in_p = _conv(3, ndf, 4, False)
    d_items: list[DiagramItem] = [
        DiagramNode(id="img", kv="real or generated", out=f"3 × {size} × {size}", lock=True),
        DiagramNode(
            id="d_in",
            ty="Conv",
            kv="4×4 · stride 2 · LeakyReLU",
            out=f"{size // 2} × {size // 2} × {ndf}",
            parameters=d_in_p,
            section="disc",
        ),
    ]
    down_p, ch_d = 0, ndf
    kv_d: list[str] = []
    for _ in range(1, m):
        down_p += _conv(ch_d, ch_d * 2, 4, False) + _bn_d(ch_d * 2)
        kv_d.append(f"{ch_d}→{ch_d * 2}")
        ch_d *= 2
    d_norm_prefix = (
        "" if dnorm == "none" else "Spectral norm · " if dnorm == "spectral" else "BatchNorm · "
    )
    d_items.append(
        DiagramGroup(
            id="d_down",
            label="Down block",
            count=m - 1,
            nodes=[
                DiagramNode(
                    id="dconv",
                    ty="Conv",
                    kv="4×4 · stride 2",
                    out="size halves, channels double",
                    section="disc",
                ),
                DiagramNode(
                    id="dbn", ty=f"{d_norm_prefix}LeakyReLU", out=" · ".join(kv_d), section="disc"
                ),
            ],
            section="disc",
            ptotal=down_p,
        )
    )
    if cond == "class":
        d_items.append(
            DiagramNode(
                id="dproj",
                ty="Class projection",
                kv="projection discriminator",
                out=f"{classes} × {ch_d}",
                parameters=classes * ch_d,
                section="global",
            )
        )
    d_items.append(
        DiagramNode(
            id="d_out",
            ty="Conv",
            kv="4×4 → 1",
            out="real or fake score",
            parameters=_conv(ch_d, 1, 4, False),
            lock=True,
            section="disc",
        )
    )
    gp = g_in_p + up_p + g_out_p + (classes * nz if cond == "class" else 0)
    diagram = TemplateDiagram(
        cols=[
            DiagramColumn(key="g", title="Generator", items=g_items),
            DiagramColumn(key="d", title="Discriminator", items=d_items),
        ],
        links=[DiagramLink(from_ref=("g", "g_out"), to_ref=("d", "img"), label="generated images")],
        parts=[("generator", gp)],
    )
    if not valid:
        return None, diagram

    inputs: dict[str, InputSpec] = {"z": InputSpec(kind="vector", dims=(nz,), source="z")}
    nodes: list[NodeV2] = []
    edges: list[EdgeV2] = []
    g_prev = "z"
    if cond == "class":
        inputs["label"] = InputSpec(kind="vector", dims=(1,), source="label")
        nodes.append(
            _ln(
                "gclass",
                {
                    "type": "class_embedding",
                    "num_classes": classes,
                    "embedding_dim": nz,
                    "null_class": False,
                },
            )
        )
        nodes.append(_ln("g_cat", {"type": "concat", "axis": -1}))
        edges.extend(
            [
                EdgeV2(src="label", dst="gclass"),
                EdgeV2(src="z", dst="g_cat", dst_port="a"),
                EdgeV2(src="gclass", dst="g_cat", dst_port="b"),
            ]
        )
        g_prev = "g_cat"

    nodes.append(_ln("g_unf", {"type": "unflatten", "axis": 0, "sizes": [nz_in, 1, 1]}))
    edges.append(EdgeV2(src=g_prev, dst="g_unf"))
    nodes.append(
        _ln(
            "g_in",
            {
                "type": "conv_transpose",
                "dim": 2,
                "out_channels": top,
                "kernel_size": 4,
                "stride": 1,
                "padding": 0,
                "bias": False,
            },
        )
    )
    edges.append(EdgeV2(src="g_unf", dst="g_in"))
    g_prev = "g_in"
    if gnorm == "batch":
        nodes.append(_ln("g_in_bn", {"type": "batch_norm"}))
        edges.append(EdgeV2(src=g_prev, dst="g_in_bn"))
        g_prev = "g_in_bn"
    nodes.append(_ln("g_in_act", {"type": "relu"}))
    edges.append(EdgeV2(src=g_prev, dst="g_in_act"))
    g_prev = "g_in_act"

    ch_cur = top
    for i in range(1, m):
        ch_next = ch_cur // 2
        cid = f"g_up_{i}"
        nodes.append(
            _ln(
                cid,
                {
                    "type": "conv_transpose",
                    "dim": 2,
                    "out_channels": ch_next,
                    "kernel_size": 4,
                    "stride": 2,
                    "padding": 1,
                    "bias": False,
                },
            )
        )
        edges.append(EdgeV2(src=g_prev, dst=cid))
        g_prev = cid
        if gnorm == "batch":
            bid = f"g_up_bn_{i}"
            nodes.append(_ln(bid, {"type": "batch_norm"}))
            edges.append(EdgeV2(src=g_prev, dst=bid))
            g_prev = bid
        aid = f"g_up_act_{i}"
        nodes.append(_ln(aid, {"type": "relu"}))
        edges.append(EdgeV2(src=g_prev, dst=aid))
        g_prev = aid
        ch_cur = ch_next

    nodes.append(
        _ln(
            "g_out",
            {
                "type": "conv_transpose",
                "dim": 2,
                "out_channels": 3,
                "kernel_size": 4,
                "stride": 2,
                "padding": 1,
                "bias": False,
            },
        )
    )
    nodes.append(_ln("g_tanh", {"type": "tanh"}))
    edges.extend([EdgeV2(src=g_prev, dst="g_out"), EdgeV2(src="g_out", dst="g_tanh")])

    # Discriminator reads generated image
    nodes.append(
        _ln(
            "d_in",
            {
                "type": "conv2d",
                "out_channels": ndf,
                "kernel_size": 4,
                "stride": 2,
                "padding": 1,
                "bias": False,
            },
        )
    )
    nodes.append(_ln("d_in_act", {"type": "leaky_relu", "negative_slope": 0.2}))
    edges.extend([EdgeV2(src="g_tanh", dst="d_in"), EdgeV2(src="d_in", dst="d_in_act")])
    d_prev = "d_in_act"

    ch_cur = ndf
    for j in range(1, m):
        ch_next = ch_cur * 2
        cid = f"d_dn_{j}"
        nodes.append(
            _ln(
                cid,
                {
                    "type": "conv2d",
                    "out_channels": ch_next,
                    "kernel_size": 4,
                    "stride": 2,
                    "padding": 1,
                    "bias": False,
                },
            )
        )
        edges.append(EdgeV2(src=d_prev, dst=cid))
        d_prev = cid
        if dnorm == "batch":
            bid = f"d_dn_bn_{j}"
            nodes.append(_ln(bid, {"type": "batch_norm"}))
            edges.append(EdgeV2(src=d_prev, dst=bid))
            d_prev = bid
        aid = f"d_dn_act_{j}"
        nodes.append(_ln(aid, {"type": "leaky_relu", "negative_slope": 0.2}))
        edges.append(EdgeV2(src=d_prev, dst=aid))
        d_prev = aid
        ch_cur = ch_next

    nodes.append(
        _ln(
            "d_out",
            {
                "type": "conv2d",
                "out_channels": 1,
                "kernel_size": 4,
                "stride": 1,
                "padding": 0,
                "bias": False,
            },
        )
    )
    nodes.append(_ln("d_flat", {"type": "flatten"}))
    edges.extend([EdgeV2(src=d_prev, dst="d_out"), EdgeV2(src="d_out", dst="d_flat")])
    d_score = "d_flat"

    if cond == "class":
        nodes.append(
            _ln(
                "dproj",
                {
                    "type": "class_embedding",
                    "num_classes": classes,
                    "embedding_dim": ch_cur,
                    "null_class": False,
                },
            )
        )
        nodes.append(_ln("d_gap", {"type": "global_avg_pool"}))
        nodes.append(_ln("d_mul", {"type": "multiply"}))
        nodes.append(_ln("d_sum", {"type": "slice", "axis": 0, "start": 0, "end": 1}))
        nodes.append(_ln("d_score", {"type": "add"}))
        edges.extend(
            [
                EdgeV2(src="label", dst="dproj"),
                EdgeV2(src=d_prev, dst="d_gap"),
                EdgeV2(src="d_gap", dst="d_mul", dst_port="a"),
                EdgeV2(src="dproj", dst="d_mul", dst_port="b"),
                EdgeV2(src="d_mul", dst="d_sum"),
                EdgeV2(src="d_flat", dst="d_score", dst_port="a"),
                EdgeV2(src="d_sum", dst="d_score", dst_port="b"),
            ]
        )
        d_score = "d_score"

    spec = GraphSpecV2(
        label=preset or "gan",
        inputs=inputs,
        outputs={
            "generated": OutputSpec(source="g_tanh", loss="none", target="image", metric="none"),
            "score": OutputSpec(source=d_score, loss="bce", target="real", metric="none"),
        },
        nodes=nodes,
        edges=edges,
        template=_tpl_meta("gan", c, preset),
    )
    return spec, diagram


# ---------------------------------------------------------------------------- 8. DiT


def build_dit(
    c: dict[str, Any], preset: str | None, valid: bool
) -> tuple[GraphSpecV2 | None, TemplateDiagram]:
    lat = str(c["space"]) == "latent"
    image, patch = int(c["image"]), int(c["patch"])
    d, layers, heads, ratio = int(c["d"]), int(c["layers"]), int(c["heads"]), int(c["ratio"])
    cond, classes, sigma = str(c["cond"]), int(c["classes"]), bool(c["sigma"])

    ch = 4 if lat else 3
    side = image // 8 if lat else image
    n = (side // max(1, patch)) ** 2
    out_ch = ch * (2 if sigma else 1)
    out_dim = patch * patch * out_ch
    ff = ratio * d
    attn = _lin(d, 3 * d, True) + _lin(d, d, True)

    items: list[DiagramItem] = [
        DiagramNode(
            id="x",
            kv=f"noisy latent {ch} × {side} × {side}" if lat else "noisy image",
            lock=True,
        ),
        DiagramNode(
            id="patchify",
            ty="Patch embedding",
            kv=f"{patch}×{patch}",
            out=f"{n} tokens × {d}",
            parameters=_conv(ch, d, patch, True),
            section="global",
        ),
        DiagramNode(
            id="pos",
            ty="Positions",
            kv="fixed 2-D sin/cos",
            out=f"{n} × {d}",
            parameters=0,
            fixed=n * d,
            section="global",
        ),
        DiagramNode(
            id="time",
            ty="Timestep MLP",
            kv=f"256 → {d} → {d}",
            out="conditioning vector",
            parameters=_lin(256, d, True) + _lin(d, d, True),
            section="global",
        ),
    ]
    if cond == "class":
        items.append(
            DiagramNode(
                id="label",
                ty="Class embedding",
                kv=f"{classes + 1} incl. null",
                out="added to the timestep",
                parameters=(classes + 1) * d,
                section="global",
            )
        )
    items.append(
        DiagramGroup(
            id="block",
            label="DiT block",
            count=layers,
            nodes=[
                DiagramNode(
                    id="ada",
                    ty="adaLN-Zero",
                    kv=f"6 × {d} from the condition",
                    out="scale, shift, gate",
                    parameters=_lin(d, 6 * d, True),
                    section="block",
                ),
                DiagramNode(
                    id="attn",
                    ty="Self-attention",
                    kv=f"{heads} heads",
                    out=f"{n} × {d}",
                    parameters=attn,
                    section="block",
                    res=True,
                ),
                DiagramNode(
                    id="mlp",
                    ty="MLP",
                    kv=f"gelu {d}→{ff}",
                    out=f"{n} × {d}",
                    parameters=_mlp_p(d, ff, "gelu", True),
                    section="block",
                    res=True,
                ),
            ],
            section="block",
        )
    )
    items.append(
        DiagramNode(
            id="final",
            ty="Final layer",
            kv="adaLN, then linear",
            out=f"patches of {out_ch} ch",
            parameters=_lin(d, 2 * d, True) + _lin(d, out_dim, True),
            section="head",
        )
    )
    items.append(
        DiagramNode(
            id="unpatch",
            ty="Unpatchify",
            kv="noise and variance" if sigma else "noise",
            out=f"{ch} × {side} × {side}",
            lock=True,
            section="head",
        )
    )
    cols: list[DiagramColumn] = [DiagramColumn(key="m", title="DiT", items=items)]
    links: list[DiagramLink] = []
    if lat:
        cols.insert(
            0,
            DiagramColumn(
                key="vae",
                title="VAE (frozen)",
                items=[
                    DiagramNode(id="img", kv=f"3 × {image} × {image}", out="image", lock=True),
                    DiagramNode(
                        id="venc",
                        ty="VAE encoder",
                        kv="SD 1.5 · frozen",
                        out=f"4 × {side} × {side}",
                        parameters=SD_VAE_ENCODER_PARAMS,
                        frozen=True,
                        section="global",
                    ),
                    DiagramNode(
                        id="vdec",
                        ty="VAE decoder",
                        kv="SD 1.5 · frozen",
                        out="back to pixels when sampling",
                        parameters=SD_VAE_DECODER_PARAMS,
                        frozen=True,
                        section="global",
                    ),
                ],
            ),
        )
        links.append(
            DiagramLink(from_ref=("vae", "venc"), to_ref=("m", "x"), label="latent + noise")
        )
    diagram = TemplateDiagram(cols=cols, links=links)
    if not valid:
        return None, diagram

    inputs: dict[str, InputSpec] = {
        "image": InputSpec(kind="image", dims=(3, image, image), source="image")
        if lat
        else InputSpec(kind="image", dims=(3, side, side), source="image"),
        "timestep": InputSpec(kind="vector", dims=(1,), source="timestep"),
    }
    nodes: list[NodeV2] = []
    edges: list[EdgeV2] = []
    x_src = "image"
    if lat:
        nodes.append(_ln("venc", {"type": "sd15_vae", "mode": "encode"}))
        edges.append(EdgeV2(src="image", dst="venc"))
        x_src = "venc"
    nodes.extend(
        [
            _ln(
                "patchify",
                {"type": "patchify", "patch_size": patch, "out_channels": d, "bias": True},
            ),
            _ln("pos", {"type": "positions_2d"}),
            _ln("time", {"type": "timestep_embedding", "freq_dim": 256, "out_dim": d}),
        ]
    )
    edges.extend(
        [
            EdgeV2(src=x_src, dst="patchify"),
            EdgeV2(src="patchify", dst="pos"),
            EdgeV2(src="timestep", dst="time"),
        ]
    )
    cond_node = "time"
    if cond == "class":
        inputs["label"] = InputSpec(kind="vector", dims=(1,), source="label")
        nodes.append(
            _ln(
                "label_emb",
                {
                    "type": "class_embedding",
                    "num_classes": classes,
                    "embedding_dim": d,
                    "null_class": True,
                },
            )
        )
        nodes.append(_ln("cond_add", {"type": "add"}))
        edges.extend(
            [
                EdgeV2(src="label", dst="label_emb"),
                EdgeV2(src="time", dst="cond_add", dst_port="a"),
                EdgeV2(src="label_emb", dst="cond_add", dst_port="b"),
            ]
        )
        cond_node = "cond_add"

    blocks = {
        "DiTBlock": BlockDef(
            inputs=["x", "cond"],
            output_sources={"y": ("layer", "out")},
            nodes=[
                BlockNodeV2(
                    id="layer",
                    layer={"type": "dit_block", "num_heads": heads, "mlp_ratio": ratio},
                )
            ],
            edges=[
                EdgeV2(src="x", dst="layer", dst_port="x"),
                EdgeV2(src="cond", dst="layer", dst_port="cond"),
            ],
        )
    }
    nodes.extend(
        [
            NodeV2(id="block", block=BlockCall(name="DiTBlock", repeat=layers)),
            _ln(
                "final_ada",
                {"type": "linear", "out_features": 2 * d, "bias": True},
            ),
            _ln("final_shift", {"type": "slice", "axis": 0, "start": 0, "end": d}),
            _ln("final_scale", {"type": "slice", "axis": 0, "start": d, "end": 2 * d}),
            _ln(
                "final_shift_u",
                {"type": "squeeze_unsqueeze", "op": "unsqueeze", "axis": 0},
            ),
            _ln(
                "final_scale_u",
                {"type": "squeeze_unsqueeze", "op": "unsqueeze", "axis": 0},
            ),
            _ln("final_shift_r", {"type": "repeat_expand", "axis": 0, "times": n}),
            _ln("final_scale_r", {"type": "repeat_expand", "axis": 0, "times": n}),
            _ln("final_mul", {"type": "multiply"}),
            _ln("final_add", {"type": "add"}),
            _ln("final_lin", {"type": "linear", "out_features": out_dim, "bias": True}),
            _ln(
                "unpatch",
                {"type": "unpatchify", "patch_size": patch, "out_channels": out_ch},
            ),
        ]
    )
    edges.extend(
        [
            EdgeV2(src="pos", dst="block", dst_port="x"),
            EdgeV2(src=cond_node, dst="block", dst_port="cond"),
            EdgeV2(src=cond_node, dst="final_ada"),
            EdgeV2(src="final_ada", dst="final_shift"),
            EdgeV2(src="final_ada", dst="final_scale"),
            EdgeV2(src="final_shift", dst="final_shift_u"),
            EdgeV2(src="final_scale", dst="final_scale_u"),
            EdgeV2(src="final_shift_u", dst="final_shift_r"),
            EdgeV2(src="final_scale_u", dst="final_scale_r"),
            EdgeV2(src="block", dst="final_mul", dst_port="a"),
            EdgeV2(src="final_scale_r", dst="final_mul", dst_port="b"),
            EdgeV2(src="final_mul", dst="final_add", dst_port="a"),
            EdgeV2(src="final_shift_r", dst="final_add", dst_port="b"),
            EdgeV2(src="final_add", dst="final_lin"),
            EdgeV2(src="final_lin", dst="unpatch"),
        ]
    )
    outputs = {
        "noise": OutputSpec(source="unpatch", loss="mse", target="noise", metric="rmse"),
    }
    if lat:
        # Include frozen VAE decoder so frozen_parameters == 83,653,863 (encoder + decoder)
        nodes.append(
            _ln(
                "vdec_slice",
                {"type": "slice", "axis": 0, "start": 0, "end": 4},
            )
        )
        nodes.append(_ln("vdec", {"type": "sd15_vae", "mode": "decode"}))
        edges.extend(
            [EdgeV2(src="unpatch", dst="vdec_slice"), EdgeV2(src="vdec_slice", dst="vdec")]
        )
        outputs["decoded"] = OutputSpec(source="vdec", loss="none", target="image", metric="none")

    spec = GraphSpecV2(
        label=preset or "dit",
        inputs=inputs,
        outputs=outputs,
        blocks=blocks,
        nodes=nodes,
        edges=edges,
        template=_tpl_meta("dit", c, preset),
    )
    return spec, diagram


# ------------------------------------------------------------------ 9. Latent diffusion (UNet)


def _attn_levels(mode: str, n: int) -> list[bool]:
    if mode == "all levels":
        return [True] * n
    if mode == "all but the last":
        return [i < n - 1 for i in range(n)]
    if mode == "all but the first":
        return [i > 0 for i in range(n)]
    if mode == "the last two":
        return [i >= n - 2 for i in range(n)]
    return [False] * n


def build_unet(
    c: dict[str, Any], preset: str | None, valid: bool
) -> tuple[GraphSpecV2 | None, TemplateDiagram]:
    lat = str(c["space"]) == "latent"
    in_c = 4 if lat else 3
    image, base, lpb = int(c["image"]), int(c["base"]), int(c["lpb"])
    mults = UNET_MULTS[str(c["mults"])]
    ch = [m * base for m in mults]
    nl = len(ch)
    temb = 4 * base
    side = image // 8 if lat else image
    at = _attn_levels(str(c["attn"]), nl)
    heads = int(c["heads"])
    cond, xdim, classes = str(c["cond"]), int(c["xdim"]), int(c["classes"])
    cross = xdim if cond == "text" else 0

    def _res_p(i: int, o: int) -> int:
        return (
            2 * i
            + _conv(i, o, 3, True)
            + _lin(temb, o, True)
            + 2 * o
            + _conv(o, o, 3, True)
            + (_lin(i, o, True) if i != o else 0)
        )

    def _tr_p(c_val: int) -> int:
        cross_p = (
            (c_val * c_val + 2 * cross * c_val + _lin(c_val, c_val, True) + 2 * c_val)
            if cross
            else 0
        )
        return (
            2 * c_val
            + _lin(c_val, c_val, True)
            + 2 * c_val
            + (3 * c_val * c_val + _lin(c_val, c_val, True))
            + 2 * c_val
            + cross_p
            + _lin(c_val, 8 * c_val, True)
            + _lin(4 * c_val, c_val, True)
            + _lin(c_val, c_val, True)
        )

    down_items: list[DiagramItem] = [
        DiagramNode(
            id="x",
            kv=f"noisy latent 4 × {side} × {side}" if lat else "noisy image",
            lock=True,
            row=0,
        ),
        DiagramNode(
            id="conv_in",
            ty="Conv",
            kv="3×3",
            out=f"{ch[0]} ch",
            parameters=_conv(in_c, ch[0], 3, True),
            section="levels",
            row=1,
        ),
    ]
    up_items: list[DiagramItem] = [
        DiagramNode(
            id="out", kv="predicted noise", out=f"{in_c} × {side} × {side}", lock=True, row=0
        ),
        DiagramNode(
            id="conv_out",
            ty="GroupNorm · Conv",
            kv="3×3",
            out=f"{in_c} ch",
            parameters=2 * ch[0] + _conv(ch[0], in_c, 3, True),
            section="levels",
            row=1,
        ),
    ]

    oc = ch[0]
    skips: list[int] = [ch[0]]
    for i in range(nl):
        ic, oc = oc, ch[i]
        p = 0
        for j in range(lpb):
            p += _res_p(oc if j else ic, oc) + (_tr_p(oc) if at[i] else 0)
            skips.append(oc)
        if i < nl - 1:
            p += _conv(oc, oc, 3, True)
            skips.append(oc)
        s = side // (2**i)
        grp_nodes: list[DiagramNode] = [
            DiagramNode(
                id="res", ty="ResNet block", kv=f"{oc} ch", out=f"{s} × {s}", section="levels"
            )
        ]
        if at[i]:
            grp_nodes.append(
                DiagramNode(
                    id="tr",
                    ty="Transformer",
                    kv=f"{heads} heads" + (" · cross-attn" if cross else ""),
                    section="attn",
                    link="text" if cross else "",
                )
            )
        if i < nl - 1:
            grp_nodes.append(
                DiagramNode(
                    id="ds",
                    ty="Downsample",
                    kv="conv stride 2",
                    out=f"{s // 2} × {s // 2}",
                    section="levels",
                    once=True,
                )
            )
        down_items.append(
            DiagramGroup(
                id=f"down{i}",
                label=f"Down level {i + 1}",
                count=lpb,
                nodes=grp_nodes,
                section="levels",
                ptotal=p,
                row=2 + i,
            )
        )

    last = ch[-1]
    mid_p = 2 * _res_p(last, last) + _tr_p(last)
    mid_s = side // (2 ** (nl - 1))
    mid_items: list[DiagramItem] = [
        DiagramGroup(
            id="mid",
            label="Middle",
            count=1,
            nodes=[
                DiagramNode(
                    id="res1",
                    ty="ResNet block",
                    kv=f"{last} ch",
                    out=f"{mid_s} × {mid_s}",
                    section="levels",
                ),
                DiagramNode(id="tr", ty="Transformer", kv=f"{heads} heads", section="attn"),
                DiagramNode(id="res2", ty="ResNet block", kv=f"{last} ch", section="levels"),
            ],
            section="levels",
            ptotal=mid_p,
            row=2 + nl,
        )
    ]

    rev = list(reversed(ch))
    ups_items: list[DiagramItem] = []
    o2 = rev[0]
    for u in range(nl):
        prev_c, o2 = o2, rev[u]
        pu = 0
        lvl = nl - u - 1
        for k in range(lpb + 1):
            skip_c = skips.pop()
            pu += _res_p((o2 if k else prev_c) + skip_c, o2) + (_tr_p(o2) if at[lvl] else 0)
        if u < nl - 1:
            pu += _conv(o2, o2, 3, True)
        s2 = side // (2**lvl)
        u_nodes: list[DiagramNode] = [
            DiagramNode(
                id="res",
                ty="ResNet block",
                kv=f"+ skip · {o2} ch",
                out=f"{s2} × {s2}",
                section="levels",
            )
        ]
        if at[lvl]:
            u_nodes.append(
                DiagramNode(
                    id="tr",
                    ty="Transformer",
                    kv=f"{heads} heads" + (" · cross-attn" if cross else ""),
                    section="attn",
                )
            )
        if u < nl - 1:
            u_nodes.append(
                DiagramNode(id="us", ty="Upsample", kv="nearest, conv", section="levels", once=True)
            )
        ups_items.insert(
            0,
            DiagramGroup(
                id=f"up{lvl}",
                label=f"Up level {lvl + 1}",
                count=lpb + 1,
                nodes=u_nodes,
                section="levels",
                ptotal=pu,
                row=2 + lvl,
            ),
        )
    up_items.extend(ups_items)

    cond_items: list[DiagramItem] = [
        DiagramNode(
            id="time",
            ty="Timestep MLP",
            kv=f"{ch[0]} → {temb} → {temb}",
            out="added in every ResNet",
            parameters=_lin(ch[0], temb, True) + _lin(temb, temb, True),
            section="global",
            row=0,
        )
    ]
    if cond == "class":
        cond_items.append(
            DiagramNode(
                id="label",
                ty="Class embedding",
                kv=f"{classes} classes",
                out="added to the timestep",
                parameters=classes * temb,
                section="global",
                row=1,
            )
        )
    elif cond == "text":
        cond_items.append(
            DiagramNode(
                id="text",
                ty="Text encoder",
                kv="SD 1.5's CLIP · frozen" if xdim == 768 else "CLIP B/32 text · frozen",
                out=f"77 tokens × {xdim}",
                parameters=SD_CLIP_TEXT_PARAMS if xdim == 768 else CLIP_B32_TEXT_PARAMS,
                frozen=True,
                section="attn",
                row=1,
            )
        )
    if lat:
        cond_items.insert(
            0,
            DiagramNode(
                id="vae",
                ty="VAE",
                kv="SD 1.5 · frozen",
                out=f"image ⇄ 4 × {side} × {side}",
                parameters=SD_VAE_PARAMS,
                frozen=True,
                section="global",
                row=0,
            ),
        )

    links = [
        DiagramLink(
            from_ref=("down", f"down{q}"),
            to_ref=("up", f"up{q}"),
            label="skips" if q == 0 else "",
            skip=True,
        )
        for q in range(nl)
    ]
    links.extend(
        [
            DiagramLink(from_ref=("down", f"down{nl - 1}"), to_ref=("mid", "mid")),
            DiagramLink(from_ref=("mid", "mid"), to_ref=("up", f"up{nl - 1}")),
        ]
    )
    diagram = TemplateDiagram(
        cols=[
            DiagramColumn(key="down", title="Down path", items=down_items),
            DiagramColumn(
                key="mid", title="Conditioning and middle", items=[*cond_items, *mid_items]
            ),
            DiagramColumn(key="up", title="Up path (read upward)", items=up_items),
        ],
        links=links,
    )
    if not valid:
        return None, diagram

    # Build the exact compilable GraphSpecV2 matching diffusers UNet2DConditionModel
    inputs: dict[str, InputSpec] = {
        "x": InputSpec(kind="image", dims=(in_c, side, side), source="x"),
        "timestep": InputSpec(kind="vector", dims=(1,), source="timestep"),
    }
    nodes: list[NodeV2] = [
        _ln("time", {"type": "timestep_embedding", "freq_dim": ch[0], "out_dim": temb}),
        _ln(
            "conv_in",
            {
                "type": "conv2d",
                "out_channels": ch[0],
                "kernel_size": 3,
                "stride": 1,
                "padding": 1,
                "bias": True,
            },
        ),
    ]
    edges: list[EdgeV2] = [
        EdgeV2(src="timestep", dst="time"),
        EdgeV2(src="x", dst="conv_in"),
    ]
    temb_node = "time"
    if cond == "class":
        inputs["label"] = InputSpec(kind="vector", dims=(1,), source="label")
        nodes.append(
            _ln(
                "label_emb",
                {
                    "type": "class_embedding",
                    "num_classes": classes,
                    "embedding_dim": temb,
                    "null_class": False,
                },
            )
        )
        nodes.append(_ln("temb_add", {"type": "add"}))
        edges.extend(
            [
                EdgeV2(src="label", dst="label_emb"),
                EdgeV2(src="time", dst="temb_add", dst_port="a"),
                EdgeV2(src="label_emb", dst="temb_add", dst_port="b"),
            ]
        )
        temb_node = "temb_add"

    ctx_node: str | None = None
    if cond == "text":
        inputs["context"] = InputSpec(kind="sequence", dims=(77, xdim), source="context")
        ctx_node = "context"

    cur = "conv_in"
    skip_nodes: list[str] = ["conv_in"]
    for i in range(nl):
        oc_i = ch[i]
        for j in range(lpb):
            nid = f"d{i}_r{j}"
            is_last_in_down = i < nl - 1 and j == lpb - 1
            nodes.append(
                _ln(
                    nid,
                    {
                        "type": "unet_level",
                        "out_channels": oc_i,
                        "temb_dim": temb,
                        "mode": "keep",
                        "has_attn": at[i],
                        "num_heads": heads,
                        "cross_dim": cross,
                    },
                )
            )
            edges.append(EdgeV2(src=cur, dst=nid, dst_port="x"))
            edges.append(EdgeV2(src=temb_node, dst=nid, dst_port="temb"))
            if at[i] and ctx_node:
                edges.append(EdgeV2(src=ctx_node, dst=nid, dst_port="context"))
            cur = nid
            skip_nodes.append(nid)
            if is_last_in_down:
                ds_id = f"d{i}_ds"
                nodes.append(
                    _ln(
                        ds_id,
                        {
                            "type": "conv2d",
                            "out_channels": oc_i,
                            "kernel_size": 3,
                            "stride": 2,
                            "padding": 1,
                            "bias": True,
                        },
                    )
                )
                edges.append(EdgeV2(src=cur, dst=ds_id))
                cur = ds_id
                skip_nodes.append(ds_id)

    # Middle: res1 + attn, then res2
    nodes.append(
        _ln(
            "mid_r1",
            {
                "type": "unet_level",
                "out_channels": last,
                "temb_dim": temb,
                "mode": "keep",
                "has_attn": True,
                "num_heads": heads,
                "cross_dim": cross,
            },
        )
    )
    edges.extend(
        [
            EdgeV2(src=cur, dst="mid_r1", dst_port="x"),
            EdgeV2(src=temb_node, dst="mid_r1", dst_port="temb"),
        ]
    )
    if ctx_node:
        edges.append(EdgeV2(src=ctx_node, dst="mid_r1", dst_port="context"))
    nodes.append(
        _ln(
            "mid_r2",
            {"type": "unet_level", "out_channels": last, "temb_dim": temb, "mode": "keep"},
        )
    )
    edges.extend(
        [
            EdgeV2(src="mid_r1", dst="mid_r2", dst_port="x"),
            EdgeV2(src=temb_node, dst="mid_r2", dst_port="temb"),
        ]
    )
    cur = "mid_r2"

    for u in range(nl):
        lvl = nl - u - 1
        oc_u = ch[lvl]
        for k in range(lpb + 1):
            skip_src = skip_nodes.pop()
            cat_id = f"u{lvl}_cat{k}"
            nid = f"u{lvl}_r{k}"
            mode_u = "up" if (u < nl - 1 and k == lpb) else "keep"
            nodes.append(_ln(cat_id, {"type": "concat", "axis": 0}))
            edges.extend(
                [
                    EdgeV2(src=cur, dst=cat_id, dst_port="a"),
                    EdgeV2(src=skip_src, dst=cat_id, dst_port="b"),
                ]
            )
            nodes.append(
                _ln(
                    nid,
                    {
                        "type": "unet_level",
                        "out_channels": oc_u,
                        "temb_dim": temb,
                        "mode": mode_u,
                        "has_attn": at[lvl],
                        "num_heads": heads,
                        "cross_dim": cross,
                    },
                )
            )
            edges.extend(
                [
                    EdgeV2(src=cat_id, dst=nid, dst_port="x"),
                    EdgeV2(src=temb_node, dst=nid, dst_port="temb"),
                ]
            )
            if at[lvl] and ctx_node:
                edges.append(EdgeV2(src=ctx_node, dst=nid, dst_port="context"))
            cur = nid

    nodes.extend(
        [
            _ln("out_gn", {"type": "group_norm", "num_groups": 32}),
            _ln("out_act", {"type": "silu"}),
            _ln(
                "conv_out",
                {
                    "type": "conv2d",
                    "out_channels": in_c,
                    "kernel_size": 3,
                    "stride": 1,
                    "padding": 1,
                    "bias": True,
                },
            ),
        ]
    )
    edges.extend(
        [
            EdgeV2(src=cur, dst="out_gn"),
            EdgeV2(src="out_gn", dst="out_act"),
            EdgeV2(src="out_act", dst="conv_out"),
        ]
    )
    spec = GraphSpecV2(
        label=preset or "unet",
        inputs=inputs,
        outputs={"noise": OutputSpec(source="conv_out", loss="mse", target="noise", metric="rmse")},
        nodes=nodes,
        edges=edges,
        template=_tpl_meta("unet", c, preset),
    )
    return spec, diagram


# ------------------------------------------------------------------ 10. Detection & dense heads


_RESNET_DEPTHS: dict[str, tuple[int, int, int, int]] = {
    "resnet18": (2, 2, 2, 2),
    "resnet34": (3, 4, 6, 3),
}


def build_detect(
    c: dict[str, Any], preset: str | None, valid: bool
) -> tuple[GraphSpecV2 | None, TemplateDiagram]:
    task, backbone = str(c["task"]), str(c["backbone"])
    image, fpn_c = int(c["image"]), int(c["fpn"])
    head, tower, classes = str(c["head"]), int(c["tower"]), int(c["classes"])
    depths = _RESNET_DEPTHS[backbone]
    widths = (64, 128, 256, 512)

    stem_p = _conv(3, 64, 7, False) + 128
    b_items: list[DiagramItem] = [
        DiagramNode(id="image", kv=f"3 × {image} × {image}", out="pixels", lock=True),
        DiagramNode(
            id="stem",
            ty="Conv 7×7 · BN · pool",
            kv="stride 4",
            out=f"{image // 4} × {image // 4} × 64",
            parameters=stem_p,
            section="backbone",
        ),
    ]
    in_c = 64
    for s_idx, w in enumerate(widths):
        stage_p = 0
        for b_idx in range(depths[s_idx]):
            ic = w if b_idx else in_c
            stage_p += (
                _conv(ic, w, 3, False)
                + 2 * w
                + _conv(w, w, 3, False)
                + 2 * w
                + (ic * w + 2 * w if ic != w else 0)
            )
        in_c = w
        side = image // (2 ** (s_idx + 2))
        b_items.append(
            DiagramGroup(
                id=f"c{s_idx + 2}",
                label=f"Stage C{s_idx + 2}",
                count=depths[s_idx],
                nodes=[
                    DiagramNode(
                        id="blk",
                        ty="Basic block",
                        kv="two 3×3 convs · BN · skip",
                        out=f"{side} × {side} × {w}",
                        section="backbone",
                        res=True,
                    )
                ],
                section="backbone",
                ptotal=stage_p,
            )
        )

    if task == "classify":
        b_items.extend(
            [
                DiagramNode(id="pool", ty="Global avg pool", out="512", section="backbone"),
                DiagramNode(
                    id="fc",
                    ty="Linear",
                    out=f"{classes} classes",
                    parameters=_lin(512, classes, True),
                    lock=True,
                    section="head",
                ),
            ]
        )
    cols: list[DiagramColumn] = [
        DiagramColumn(key="b", title=f"Backbone ({backbone})", items=b_items)
    ]
    links: list[DiagramLink] = []
    if task != "classify":
        lat_p = sum(_lin(ci, fpn_c, True) for ci in (128, 256, 512))
        out_p = 3 * _conv(fpn_c, fpn_c, 3, True)
        cols.append(
            DiagramColumn(
                key="n",
                title="Feature pyramid",
                items=[
                    DiagramNode(
                        id="lat",
                        ty="Lateral 1×1 convs",
                        kv=f"C3, C4, C5 → {fpn_c}",
                        parameters=lat_p,
                        section="neck",
                    ),
                    DiagramNode(
                        id="topdown", ty="Top-down sum", kv="upsample and add", section="neck"
                    ),
                    DiagramNode(
                        id="smooth",
                        ty="3×3 convs",
                        kv="one per level",
                        out=f"P3 · P4 · P5 × {fpn_c}",
                        parameters=out_p,
                        section="neck",
                    ),
                ],
            )
        )
        links.append(DiagramLink(from_ref=("b", "c3"), to_ref=("n", "lat"), label="C3–C5"))
        tw_p = tower * (_conv(fpn_c, fpn_c, 3, True) + 2 * fpn_c)
        if task == "segment":
            h_items: list[DiagramItem] = [
                DiagramNode(
                    id="seg_tower",
                    ty="Conv tower",
                    kv=f"{tower} × 3×3 · GroupNorm",
                    parameters=tw_p,
                    section="head",
                ),
                DiagramNode(
                    id="seg",
                    ty="Conv 1×1",
                    out=f"{classes + 1} classes a pixel",
                    parameters=_lin(fpn_c, classes + 1, True),
                    lock=True,
                    section="head",
                ),
            ]
            h_title = "Segmentation head"
        elif head == "fcos":
            h_items = [
                DiagramNode(
                    id="cls_tower",
                    ty="Class tower",
                    kv=f"{tower} × 3×3 · GroupNorm",
                    out="shared by P3–P5",
                    parameters=tw_p,
                    section="head",
                ),
                DiagramNode(
                    id="cls",
                    ty="Class scores",
                    kv="3×3",
                    out=f"{classes} a location",
                    parameters=_conv(fpn_c, classes, 3, True),
                    lock=True,
                    section="head",
                ),
                DiagramNode(
                    id="box_tower",
                    ty="Box tower",
                    kv=f"{tower} × 3×3 · GroupNorm",
                    parameters=tw_p,
                    section="head",
                ),
                DiagramNode(
                    id="box",
                    ty="Box and centerness",
                    kv="3×3",
                    out="4 distances + 1",
                    parameters=_conv(fpn_c, 4, 3, True) + _conv(fpn_c, 1, 3, True),
                    lock=True,
                    section="head",
                ),
            ]
            h_title = "FCOS head"
        else:
            h_items = [
                DiagramNode(
                    id="heat",
                    ty="Heatmap",
                    kv="3×3 then 1×1",
                    out=f"{classes} centres",
                    parameters=_conv(fpn_c, fpn_c, 3, True) + _lin(fpn_c, classes, True),
                    lock=True,
                    section="head",
                ),
                DiagramNode(
                    id="wh",
                    ty="Size",
                    kv="3×3 then 1×1",
                    out="width, height",
                    parameters=_conv(fpn_c, fpn_c, 3, True) + _lin(fpn_c, 2, True),
                    lock=True,
                    section="head",
                ),
                DiagramNode(
                    id="off",
                    ty="Offset",
                    kv="3×3 then 1×1",
                    out="sub-pixel shift",
                    parameters=_conv(fpn_c, fpn_c, 3, True) + _lin(fpn_c, 2, True),
                    lock=True,
                    section="head",
                ),
            ]
            h_title = "CenterNet head"
        cols.append(DiagramColumn(key="h", title=h_title, items=h_items))
        first_h = h_items[0].id
        links.append(
            DiagramLink(
                from_ref=("n", "smooth"),
                to_ref=("h", first_h),
                label="P3" if (head == "centernet" and task == "detect") else "P3–P5",
            )
        )
    diagram = TemplateDiagram(cols=cols, links=links)
    if not valid:
        return None, diagram

    nodes: list[NodeV2] = [
        _ln(
            "stem_conv",
            {
                "type": "conv2d",
                "out_channels": 64,
                "kernel_size": 7,
                "stride": 2,
                "padding": 3,
                "bias": False,
            },
        ),
        _ln("stem_bn", {"type": "batch_norm"}),
        _ln("stem_act", {"type": "relu"}),
        _ln(
            "stem_pool",
            {"type": "max_pool2d", "kernel_size": 3, "stride": 2, "padding": 1},
        ),
    ]
    edges: list[EdgeV2] = [
        EdgeV2(src="image", dst="stem_conv"),
        EdgeV2(src="stem_conv", dst="stem_bn"),
        EdgeV2(src="stem_bn", dst="stem_act"),
        EdgeV2(src="stem_act", dst="stem_pool"),
    ]
    cur = "stem_pool"
    stage_outs: dict[int, str] = {}
    for s_idx, w in enumerate(widths):
        for b_idx in range(depths[s_idx]):
            nid = f"c{s_idx + 2}_b{b_idx}"
            stride = 2 if (s_idx > 0 and b_idx == 0) else 1
            nodes.append(_ln(nid, {"type": "resnet_block", "out_channels": w, "stride": stride}))
            edges.append(EdgeV2(src=cur, dst=nid))
            cur = nid
        stage_outs[s_idx + 2] = cur

    if task == "classify":
        nodes.extend(
            [
                _ln("pool", {"type": "global_avg_pool"}),
                _ln("fc", {"type": "linear", "out_features": classes, "bias": True}),
            ]
        )
        edges.extend([EdgeV2(src=cur, dst="pool"), EdgeV2(src="pool", dst="fc")])
        outputs = {
            "logits": OutputSpec(
                source="fc", loss="cross_entropy", target="label", metric="accuracy"
            )
        }
    else:
        # FPN lateral 1x1 + top-down + 3x3 smooth on C3, C4, C5
        for lvl in (5, 4, 3):
            nodes.append(
                _ln(
                    f"lat_c{lvl}",
                    {"type": "pointwise_conv2d", "out_channels": fpn_c, "bias": True},
                )
            )
            edges.append(EdgeV2(src=stage_outs[lvl], dst=f"lat_c{lvl}"))
        nodes.extend(
            [
                _ln("up_p5", {"type": "upsample", "scale_factor": 2, "mode": "nearest"}),
                _ln("td_p4", {"type": "add"}),
                _ln("up_p4", {"type": "upsample", "scale_factor": 2, "mode": "nearest"}),
                _ln("td_p3", {"type": "add"}),
            ]
        )
        edges.extend(
            [
                EdgeV2(src="lat_c5", dst="up_p5"),
                EdgeV2(src="lat_c4", dst="td_p4", dst_port="a"),
                EdgeV2(src="up_p5", dst="td_p4", dst_port="b"),
                EdgeV2(src="td_p4", dst="up_p4"),
                EdgeV2(src="lat_c3", dst="td_p3", dst_port="a"),
                EdgeV2(src="up_p4", dst="td_p3", dst_port="b"),
            ]
        )
        for lvl, src_td in ((5, "lat_c5"), (4, "td_p4"), (3, "td_p3")):
            nodes.append(
                _ln(
                    f"p{lvl}",
                    {
                        "type": "conv2d",
                        "out_channels": fpn_c,
                        "kernel_size": 3,
                        "stride": 1,
                        "padding": 1,
                        "bias": True,
                    },
                )
            )
            edges.append(EdgeV2(src=src_td, dst=f"p{lvl}"))

        def _add_tower(prefix: str, src_node: str) -> str:
            t_cur = src_node
            gn_groups = (
                32 if fpn_c % 32 == 0 else (16 if fpn_c % 16 == 0 else 8 if fpn_c % 8 == 0 else 1)
            )
            for ti in range(tower):
                cn = f"{prefix}_c{ti}"
                gn = f"{prefix}_g{ti}"
                ac = f"{prefix}_a{ti}"
                nodes.extend(
                    [
                        _ln(
                            cn,
                            {
                                "type": "conv2d",
                                "out_channels": fpn_c,
                                "kernel_size": 3,
                                "stride": 1,
                                "padding": 1,
                                "bias": True,
                            },
                        ),
                        _ln(gn, {"type": "group_norm", "num_groups": gn_groups}),
                        _ln(ac, {"type": "relu"}),
                    ]
                )
                edges.extend(
                    [EdgeV2(src=t_cur, dst=cn), EdgeV2(src=cn, dst=gn), EdgeV2(src=gn, dst=ac)]
                )
                t_cur = ac
            return t_cur

        outputs = {
            "p4_feat": OutputSpec(source="p4", loss="none", target="boxes", metric="none"),
            "p5_feat": OutputSpec(source="p5", loss="none", target="boxes", metric="none"),
        }
        if task == "segment":
            t_end = _add_tower("seg", "p3")
            nodes.append(
                _ln(
                    "seg_out",
                    {"type": "pointwise_conv2d", "out_channels": classes + 1, "bias": True},
                )
            )
            edges.append(EdgeV2(src=t_end, dst="seg_out"))
            outputs["masks"] = OutputSpec(
                source="seg_out", loss="cross_entropy", target="masks", metric="none"
            )
        elif head == "fcos":
            c_end = _add_tower("cls", "p3")
            b_end = _add_tower("box", "p3")
            nodes.extend(
                [
                    _ln(
                        "cls_out",
                        {
                            "type": "conv2d",
                            "out_channels": classes,
                            "kernel_size": 3,
                            "stride": 1,
                            "padding": 1,
                            "bias": True,
                        },
                    ),
                    _ln(
                        "box_out",
                        {
                            "type": "conv2d",
                            "out_channels": 4,
                            "kernel_size": 3,
                            "stride": 1,
                            "padding": 1,
                            "bias": True,
                        },
                    ),
                    _ln(
                        "ctr_out",
                        {
                            "type": "conv2d",
                            "out_channels": 1,
                            "kernel_size": 3,
                            "stride": 1,
                            "padding": 1,
                            "bias": True,
                        },
                    ),
                ]
            )
            edges.extend(
                [
                    EdgeV2(src=c_end, dst="cls_out"),
                    EdgeV2(src=b_end, dst="box_out"),
                    EdgeV2(src=b_end, dst="ctr_out"),
                ]
            )
            outputs["cls"] = OutputSpec(source="cls_out", loss="bce", target="cls", metric="none")
            outputs["boxes"] = OutputSpec(
                source="box_out", loss="l1", target="boxes", metric="none"
            )
            outputs["centerness"] = OutputSpec(
                source="ctr_out", loss="bce", target="ctr", metric="none"
            )
        else:
            for name, out_c in (("heat", classes), ("wh", 2), ("off", 2)):
                nodes.extend(
                    [
                        _ln(
                            f"{name}_c",
                            {
                                "type": "conv2d",
                                "out_channels": fpn_c,
                                "kernel_size": 3,
                                "stride": 1,
                                "padding": 1,
                                "bias": True,
                            },
                        ),
                        _ln(f"{name}_a", {"type": "relu"}),
                        _ln(
                            f"{name}_out",
                            {"type": "pointwise_conv2d", "out_channels": out_c, "bias": True},
                        ),
                    ]
                )
                edges.extend(
                    [
                        EdgeV2(src="p3", dst=f"{name}_c"),
                        EdgeV2(src=f"{name}_c", dst=f"{name}_a"),
                        EdgeV2(src=f"{name}_a", dst=f"{name}_out"),
                    ]
                )
                outputs[name] = OutputSpec(
                    source=f"{name}_out", loss="mse", target=name, metric="none"
                )

    spec = GraphSpecV2(
        label=preset or "detect",
        inputs={"image": InputSpec(kind="image", dims=(3, image, image), source="image")},
        outputs=outputs,
        nodes=nodes,
        edges=edges,
        template=_tpl_meta("detect", c, preset),
    )
    return spec, diagram


BuilderFn = Callable[[dict[str, Any], str | None, bool], tuple[GraphSpecV2 | None, TemplateDiagram]]

BUILDERS: dict[str, BuilderFn] = {
    "decoder": build_decoder,
    "moe": build_moe,
    "encoder": build_encoder,
    "encdec": build_encdec,
    "vit": build_vit,
    "multimodal": build_multimodal,
    "gan": build_gan,
    "dit": build_dit,
    "unet": build_unet,
    "detect": build_detect,
}
