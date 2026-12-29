# pyright: basic, reportMissingImports=false
"""Unit tests for M19b Hybrid VLM Mode A training & tokenizer (RUN-1.22)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

torch = pytest.importorskip("torch")


@pytest.mark.torch
def test_RUN_1_22_hybrid_tokenizer_roundtrip() -> None:
    """HybridTokenizer round-trips both CaptionVocab ('word') and SampleTokenizer."""
    from stratal.data.tokenizer_stage import SampleTokenizer
    from stratal.train.hybrid_train import HybridTokenizer
    from stratal.train.multi_loss import BOS_ID, EOS_ID, PAD_ID, CaptionVocab

    cv = CaptionVocab.fit(["a red cat sits on a mat", "a blue bird flies high"], max_vocab=64)
    wt = HybridTokenizer(
        kind="word", vocab_size=cv.size, bos_id=BOS_ID, eos_id=EOS_ID, pad_id=PAD_ID, word_tok=cv
    )
    wt2 = HybridTokenizer.deserialize(wt.serialize())
    ids = wt2.encode("a red cat", max_len=12, add_bos_eos=True)
    assert len(ids) == 12
    assert ids[0] == BOS_ID
    assert "red" in wt2.decode(ids)

    raw = json.dumps(
        {
            "added_tokens": [
                {"id": 0, "content": "<pad>"},
                {"id": 1, "content": "<bos>"},
                {"id": 2, "content": "<eos>"},
                {"id": 3, "content": "<unk>"},
            ],
            "pre_tokenizer": {"type": "Whitespace"},
            "model": {
                "type": "BPE",
                "vocab": {
                    "<pad>": 0,
                    "<bos>": 1,
                    "<eos>": 2,
                    "<unk>": 3,
                    "h": 4,
                    "e": 5,
                    "l": 6,
                    "o": 7,
                    "he": 8,
                    "ll": 9,
                    "hello": 10,
                    "world": 11,
                },
                "merges": ["h e", "l l", "he ll", "hell o"],
            },
        }
    )
    st = SampleTokenizer.from_json(raw)
    ht = HybridTokenizer(
        kind="sample_tokenizer",
        vocab_size=len(st.vocab),
        bos_id=1,
        eos_id=2,
        pad_id=0,
        sample_tok=st,
        raw_json=raw,
    )
    ht2 = HybridTokenizer.deserialize(ht.serialize())
    s_ids = ht2.encode("hello", max_len=16, add_bos_eos=True)
    assert len(s_ids) == 16
    assert s_ids[0] == 1
    assert isinstance(ht2.decode(s_ids), str)


@pytest.mark.torch
def test_RUN_1_22_mode_a_dual_modality_steps_and_eval(tmp_path: Path) -> None:
    """Compiled 'Hybrid VLM' reduces both text & vision loss and emits dual validation metrics."""
    from stratal.build.arch_templates import build_template
    from stratal.build.compile_v2 import compile_graph_v2
    from stratal.build.shapes import Shape
    from stratal.train.hybrid_train import (
        HybridImageCaptionDataset,
        HybridTokenizer,
        InstructionTextDataset,
        evaluate_hybrid_scratch,
        hybrid_forward_text,
        hybrid_forward_vision_text,
    )
    from stratal.train.hybrid_vlm_core import choose_modality, hybrid_causal_lm_loss
    from stratal.train.multi_loss import BOS_ID, EOS_ID, PAD_ID, CaptionVocab

    torch.manual_seed(7)
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    items: list[tuple[Path, str]] = []
    for i, (color, cap) in enumerate(
        [
            ((220, 40, 40), "a bright red square"),
            ((40, 60, 220), "a deep blue square"),
            ((40, 200, 70), "a bright green square"),
            ((220, 200, 40), "a bright yellow square"),
        ]
    ):
        p = img_dir / f"im_{i}.png"
        Image.new("RGB", (32, 32), color).save(p)
        items.append((p, cap))

    texts = [
        "Instruction: name a color\nResponse: red is a warm color",
        "Instruction: name a shape\nResponse: a square has four sides",
        "Instruction: describe light\nResponse: bright light shines clearly",
        "Instruction: describe blue\nResponse: deep blue looks like water",
    ]
    cv = CaptionVocab.fit([c for _, c in items] + texts, max_vocab=128)
    tok = HybridTokenizer(
        kind="word", vocab_size=cv.size, bos_id=BOS_ID, eos_id=EOS_ID, pad_id=PAD_ID, word_tok=cv
    )

    built = build_template(
        "multimodal",
        {
            "variant": "hybrid",
            "image": 32,
            "patch": 8,
            "vd": 64,
            "vl": 1,
            "vh": 2,
            "vff": 128,
            "vocab": tok.vocab_size,
            "ctx": 24,
            "td": 64,
            "tl": 2,
            "th": 2,
            "tff": 128,
        },
    )
    assert built.spec is not None
    model: Any = compile_graph_v2(
        built.spec,
        {
            "image": Shape("image", (3, 32, 32)),
            "caption": Shape("tokens", (24,), vocab=tok.vocab_size),
        },
    )

    vis_ds = HybridImageCaptionDataset(items, tokenizer=tok, image_size=32, max_len=24)
    txt_ds = InstructionTextDataset(texts, tokenizer=tok, ctx_len=24)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    first_text: float | None = None
    last_text: float | None = None
    first_vis: float | None = None
    last_vis: float | None = None

    imgs = torch.stack([vis_ds[i][0] for i in range(len(vis_ds))])
    v_inp = torch.stack([vis_ds[i][1] for i in range(len(vis_ds))])
    v_lbl = torch.stack([vis_ds[i][2] for i in range(len(vis_ds))])
    t_inp = torch.stack([txt_ds[i][0] for i in range(len(txt_ds))])
    t_lbl = torch.stack([txt_ds[i][1] for i in range(len(txt_ds))])

    for step in range(30):
        opt.zero_grad(set_to_none=True)
        mod = choose_modality(step, 0.5, seed=7)
        if mod == "text":
            logits = hybrid_forward_text(model, t_inp)
            loss, active = hybrid_causal_lm_loss(logits, t_lbl, prefix_len=0, ignore_index=-100)
            assert active > 0
            lv = float(loss.detach())
            if first_text is None:
                first_text = lv
            last_text = lv
        else:
            logits, p_len = hybrid_forward_vision_text(model, imgs, v_inp)
            assert p_len > 0
            loss, active = hybrid_causal_lm_loss(logits, v_lbl, prefix_len=p_len, ignore_index=-100)
            assert active > 0
            lv = float(loss.detach())
            if first_vis is None:
                first_vis = lv
            last_vis = lv
        loss.backward()
        opt.step()

    assert first_text is not None and last_text is not None and last_text < first_text
    assert first_vis is not None and last_vis is not None and last_vis < first_vis

    samples_dir = tmp_path / "samples"
    metrics = evaluate_hybrid_scratch(
        model,
        vis_ds,
        txt_ds,
        tokenizer=tok,
        val_utf8_bytes=txt_ds.utf8_bytes,
        device="cpu",
        samples_dir=samples_dir,
        sample_step=30,
    )
    assert metrics["val_text_bpb"] > 0.0
    assert metrics["val_vision_loss"] > 0.0
    assert any((samples_dir / "30").glob("*.png"))
