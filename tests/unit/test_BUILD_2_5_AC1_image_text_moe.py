# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the worker images.
"""BUILD-2.5.AC1 & BUILD-2.9.AC1: mockup frame A (`image_text_moe`) compiles, matches
exact parameter count, and trains on an `image_caption` split emitting per-output losses."""

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from stratal.build.compile_v2 import compile_graph_v2  # noqa: E402
from stratal.build.library import parse_layer_v2  # noqa: E402
from stratal.build.shapes import Shape  # noqa: E402
from stratal.build.spec_v2 import (  # noqa: E402
    BlockCall,
    BlockDef,
    EdgeV2,
    GraphSpecV2,
    InputSpec,
    NodeAdvanced,
    NodeV2,
    OutputSpec,
    validate_graph_v2,
)
from stratal.train.multi_loss import (  # noqa: E402
    CaptionVocab,
    ImageCaptionDataset,
    compute_multi_loss,
)

pytestmark = pytest.mark.torch


def _node(nid: str, layer: dict[str, Any], *, advanced: NodeAdvanced | None = None) -> NodeV2:
    return NodeV2(id=nid, layer=parse_layer_v2(layer), advanced=advanced or NodeAdvanced())


def build_frame_a_spec(*, d: int = 256, vocab: int = 16_000, repeat: int = 4) -> GraphSpecV2:
    """Mockup SCR-08freeform_v1 frame A (`image_text_moe`): two inputs, repeated own blocks,
    cross-attention fusion through a tanh(alpha) gate, MoE FFN, tied lm_head & contrastive head."""
    img_block = BlockDef.model_validate(
        {
            "params": [
                {"name": "heads", "type": "int", "default": 4},
                {"name": "ff", "type": "int", "default": d * 4},
                {"name": "width", "type": "int", "default": d},
            ],
            "inputs": ["x"],
            "outputs": ["y"],
            "nodes": [
                {"id": "norm1", "layer": {"type": "layer_norm"}},
                {"id": "attn", "layer": {"type": "attention", "num_heads": {"$param": "heads"}}},
                {"id": "add1", "layer": {"type": "add"}},
                {"id": "norm2", "layer": {"type": "layer_norm"}},
                {"id": "fc1", "layer": {"type": "linear", "out_features": {"$param": "ff"}}},
                {"id": "act", "layer": {"type": "gelu"}},
                {"id": "fc2", "layer": {"type": "linear", "out_features": {"$param": "width"}}},
                {"id": "add2", "layer": {"type": "add"}},
            ],
            "edges": [
                ["x", "norm1"],
                ["norm1", "attn"],
                ["x", "add1.a"],
                ["attn", "add1.b"],
                ["add1", "norm2"],
                ["norm2", "fc1"],
                ["fc1", "act"],
                ["act", "fc2"],
                ["add1", "add2.a"],
                ["fc2", "add2.b"],
                ["add2", "y"],
            ],
        }
    )
    txt_block = BlockDef.model_validate(
        {
            **img_block.model_dump(mode="json"),
            "nodes": [
                {
                    "id": "attn",
                    "layer": {"type": "causal_attention", "num_heads": {"$param": "heads"}},
                }
                if n["id"] == "attn"
                else n
                for n in img_block.model_dump(mode="json")["nodes"]
            ],
        }
    )
    return GraphSpecV2(
        label="image_text_moe",
        inputs={
            "image": InputSpec(kind="image", dims=(3, 64, 64), source="image"),
            "caption": InputSpec(kind="tokens", dims=(48,), vocab=vocab, source="caption"),
        },
        blocks={"ImgBlock": img_block, "TextBlock": txt_block},
        nodes=[
            _node("patchify", {"type": "patchify", "patch_size": 8, "out_channels": d}),
            _node("img_pos", {"type": "learned_positions"}),
            NodeV2(id="img_enc", block=BlockCall(name="ImgBlock", repeat=repeat)),
            _node("img_pool", {"type": "pool_tokens", "mode": "mean"}),
            _node("img_proj", {"type": "linear", "out_features": d // 2, "bias": False}),
            _node("embed", {"type": "embedding", "embedding_dim": d}),
            NodeV2(id="txt_enc", block=BlockCall(name="TextBlock", repeat=repeat)),
            _node("fuse", {"type": "cross_attention", "num_heads": 4, "norm": "pre_layer"}),
            _node("gate", {"type": "gate", "mode": "tanh_alpha", "init_value": 0.0}),
            _node("residual", {"type": "add"}),
            _node(
                "experts",
                {"type": "moe_ffn", "num_experts": 4, "top_k": 1, "hidden_dim": d * 2},
            ),
            _node(
                "lm_head",
                {"type": "linear", "out_features": vocab, "bias": False},
                advanced=NodeAdvanced(share_weights_with="embed"),
            ),
            _node("txt_pool", {"type": "pool_tokens", "mode": "last"}),
            _node("txt_proj", {"type": "linear", "out_features": d // 2, "bias": False}),
            _node("match", {"type": "contrastive_head"}),
        ],
        edges=[
            EdgeV2.model_validate(["image", "patchify"]),
            EdgeV2.model_validate(["patchify", "img_pos"]),
            EdgeV2.model_validate(["img_pos", "img_enc"]),
            EdgeV2.model_validate(["img_enc", "fuse.kv"]),
            EdgeV2.model_validate(["img_enc", "img_pool"]),
            EdgeV2.model_validate(["img_pool", "img_proj"]),
            EdgeV2.model_validate(["caption", "embed"]),
            EdgeV2.model_validate(["embed", "txt_enc"]),
            EdgeV2.model_validate(["txt_enc", "fuse.q"]),
            EdgeV2.model_validate(["fuse", "gate"]),
            EdgeV2.model_validate(["txt_enc", "residual.a"]),
            EdgeV2.model_validate(["gate", "residual.b"]),
            EdgeV2.model_validate(["residual", "experts"]),
            EdgeV2.model_validate(["experts", "lm_head"]),
            EdgeV2.model_validate(["experts", "txt_pool"]),
            EdgeV2.model_validate(["txt_pool", "txt_proj"]),
            EdgeV2.model_validate(["img_proj", "match.image"]),
            EdgeV2.model_validate(["txt_proj", "match.text"]),
        ],
        outputs={
            "lm_head": OutputSpec(
                source="lm_head",
                loss="next_token",
                target="caption",
                weight=0.5,
                metric="perplexity",
            ),
            "match": OutputSpec(
                source="match",
                loss="contrastive",
                target="pair",
                weight=1.0,
                metric="recall_at_5",
            ),
        },
    )


def test_BUILD_2_5_AC1_frame_a_image_text_moe_compiles_matches_numel_and_trains(
    tmp_path: Path,
) -> None:
    """BUILD-2.5.AC1: full-size frame A compiles with exact sum(p.numel()) parity, and a
    compact copy trains on an image-caption dataset with both losses + MoE aux_loss."""
    # 1. Exact parameter parity at full mockup dimensions (d=256, vocab=16000, repeat=4)
    full_spec = build_frame_a_spec(d=256, vocab=16_000, repeat=4)
    full_shapes = {
        "image": Shape("image", (3, 64, 64)),
        "caption": Shape("tokens", (48,), vocab=16_000),
    }
    report = validate_graph_v2(full_spec, input_shapes=full_shapes)
    assert report.valid, report.problems
    assert report.trainable_parameters is not None
    with torch.device("meta"):
        meta_model = compile_graph_v2(full_spec, full_shapes)
    assert sum(p.numel() for p in meta_model.parameters()) == report.trainable_parameters

    # 2. Compact copy trains on real image-caption files (resized on the fly + word vocab)
    captions = [
        "a red dog running on grass",
        "a blue boat on calm water",
        "a small cat sleeping on sofa",
        "a green bus driving downtown",
    ]
    paths: list[Path] = []
    for i, color in enumerate([(220, 40, 40), (40, 80, 220), (200, 160, 60), (40, 180, 60)]):
        p = tmp_path / f"img_{i}.png"
        Image.new("RGB", (80 + i * 8, 72), color=color).save(p)
        paths.append(p)

    vocab = CaptionVocab.fit(captions, max_vocab=64)
    ds = ImageCaptionDataset(
        list(zip(paths, captions, strict=True)),
        image_size=(64, 64),
        max_len=16,
        vocab=vocab,
    )
    small_spec = build_frame_a_spec(d=32, vocab=vocab.size, repeat=1).model_copy(
        update={
            "inputs": {
                "image": InputSpec(kind="image", dims=(3, 64, 64), source="image"),
                "caption": InputSpec(kind="tokens", dims=(16,), vocab=vocab.size, source="caption"),
            }
        }
    )
    small_shapes = {
        "image": Shape("image", (3, 64, 64)),
        "caption": Shape("tokens", (16,), vocab=vocab.size),
    }
    small_rep = validate_graph_v2(small_spec, input_shapes=small_shapes)
    assert small_rep.valid, small_rep.problems
    model = compile_graph_v2(small_spec, small_shapes)
    assert sum(p.numel() for p in model.parameters()) == small_rep.trainable_parameters

    imgs = torch.stack([ds[i][0]["image"] for i in range(4)])
    caps = torch.stack([ds[i][0]["caption"] for i in range(4)])
    batch_in = {"image": imgs, "caption": caps}
    batch_tgt = {"caption": caps, "pair": torch.arange(4)}

    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    out0 = model(batch_in)
    loss0 = compute_multi_loss(small_spec, out0, batch_tgt, aux_loss=model.last_aux_loss)
    assert model.last_aux_loss is not None
    assert set(loss0.per_output) == {"lm_head", "match"}

    init_total = float(loss0.total.detach())
    for _ in range(15):
        opt.zero_grad()
        out = model(batch_in)
        res = compute_multi_loss(small_spec, out, batch_tgt, aux_loss=model.last_aux_loss)
        res.total.backward()
        opt.step()
    out_end = model(batch_in)
    loss_end = compute_multi_loss(small_spec, out_end, batch_tgt, aux_loss=model.last_aux_loss)
    assert float(loss_end.total.detach()) < init_total
