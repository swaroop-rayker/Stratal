# pyright: basic, reportMissingImports=false
"""RUN-1.20 tests: CLIP dual encoder (EOS pooling, full Recall@k) & captioner training."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch

from stratal.build.arch_templates import build_template  # noqa: E402
from stratal.build.compile_v2 import compile_graph_v2  # noqa: E402
from stratal.build.shapes import Shape  # noqa: E402
from stratal.eval.multimodal_metrics import eos_token_indices  # noqa: E402
from stratal.train.dense_runtime import is_multimodal_spec  # noqa: E402
from stratal.train.multi_loss import BOS_ID, EOS_ID, PAD_ID, CaptionVocab, ImageCaptionDataset  # noqa: E402
from stratal.train.multimodal_train import _evaluate_caption, _evaluate_dual, _vocab_payload  # noqa: E402


def _tiny_caption_dataset(tmp_path: Path) -> tuple[ImageCaptionDataset, CaptionVocab]:
    captions = [
        "red square on dark background",
        "blue circle in bright sky",
        "green grass under yellow sun",
        "white cat sleeping on sofa",
    ]
    items = []
    for i, cap in enumerate(captions):
        p = tmp_path / f"cap_{i}.png"
        Image.new("RGB", (32, 32), ((i * 60) % 255, 80, (200 - i * 40) % 255)).save(p)
        items.append((p, cap))
    vocab = CaptionVocab.fit(captions, max_vocab=128)
    ds = ImageCaptionDataset(items, image_size=(32, 32), max_len=16, vocab=vocab)
    return ds, vocab


def test_RUN_1_20_clip_dual_eos_pooling_and_full_split_recall(tmp_path: Path) -> None:
    ds, vocab = _tiny_caption_dataset(tmp_path)
    res = build_template(
        "multimodal",
        {
            "variant": "dual",
            "proj": 32,
            "image": 32,
            "patch": 8,
            "vd": 32,
            "vl": 1,
            "vh": 2,
            "vff": 64,
            "vocab": vocab.size,
            "ctx": 16,
            "td": 32,
            "tl": 1,
            "th": 2,
            "tff": 64,
        },
    )
    assert res.spec is not None
    assert is_multimodal_spec(res.spec) == "dual"
    model = compile_graph_v2(
        res.spec,
        {"image": Shape("image", (3, 32, 32)), "caption": Shape("tokens", (16,), vocab=vocab.size)},
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    imgs = torch.stack([ds[i][0]["image"] for i in range(4)])
    caps = torch.stack([ds[i][0]["caption"] for i in range(4)])
    eos_idx = eos_token_indices(caps, eos_id=EOS_ID, pad_id=PAD_ID)

    losses = []
    for _ in range(8):
        opt.zero_grad()
        outs = model({"image": imgs, "caption": caps}, eos_indices=eos_idx)
        logits = outs["match"]
        labels = torch.arange(4)
        loss = 0.5 * (
            torch.nn.functional.cross_entropy(logits, labels)
            + torch.nn.functional.cross_entropy(logits.T, labels)
        )
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0]

    samples_dir = tmp_path / "dual_samples"
    val_m = _evaluate_dual(
        model,
        ds,
        device="cpu",
        image_key="image",
        caption_key="caption",
        eos_id=EOS_ID,
        pad_id=PAD_ID,
        batch_size=4,
        samples_dir=samples_dir,
        sample_step=8,
    )
    assert "val_i2t_r5" in val_m and "val_t2i_r5" in val_m
    assert (samples_dir / "step-0000008" / "grid.png").is_file()


def test_RUN_1_20_captioner_trains_persists_vocab_and_previews(tmp_path: Path) -> None:
    ds, vocab = _tiny_caption_dataset(tmp_path)
    res = build_template(
        "multimodal",
        {
            "variant": "caption",
            "proj": 32,
            "image": 32,
            "patch": 8,
            "vd": 32,
            "vl": 1,
            "vh": 2,
            "vff": 64,
            "vocab": vocab.size,
            "ctx": 16,
            "td": 32,
            "tl": 1,
            "th": 2,
            "tff": 64,
        },
    )
    assert res.spec is not None
    assert is_multimodal_spec(res.spec) == "caption"
    assert '"kind": "word"' in _vocab_payload(vocab)

    model = compile_graph_v2(
        res.spec,
        {"image": Shape("image", (3, 32, 32)), "caption": Shape("tokens", (16,), vocab=vocab.size)},
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    imgs = torch.stack([ds[i][0]["image"] for i in range(4)])
    caps = torch.stack([ds[i][0]["caption"] for i in range(4)])

    losses = []
    for _ in range(6):
        opt.zero_grad()
        outs = model({"image": imgs, "caption": caps})
        logits = outs["caption"]
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.shape[-1]),
            caps[:, 1:].reshape(-1),
            ignore_index=PAD_ID,
        )
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0]

    samples_dir = tmp_path / "cap_samples"
    val_m, previews = _evaluate_caption(
        model,
        ds,
        vocab,
        device="cpu",
        image_key="image",
        caption_key="caption",
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        pad_id=PAD_ID,
        max_len=16,
        batch_size=4,
        samples_dir=samples_dir,
        sample_step=6,
    )
    assert "val_perplexity" in val_m
    assert len(previews) == 4
    assert (samples_dir / "step-0000006" / "grid.png").is_file()
