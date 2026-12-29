# pyright: basic, reportMissingImports=false
"""Unit tests for M19b Hybrid VLM held-out evaluation and unified serving (EVAL-1.10)."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

torch = pytest.importorskip("torch")


def _make_b64_png(color: tuple[int, int, int]) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.mark.torch
def test_EVAL_1_10_hybrid_eval_and_serving_all_modes(tmp_path: Path) -> None:
    """_evaluate_one_hybrid scores text BPB + vision; predict_m19_version handles all 3 modes."""
    from stratal.build.arch_templates import build_template
    from stratal.build.compile_v2 import compile_graph_v2
    from stratal.build.shapes import Shape
    from stratal.core.errors import ValidationFailed
    from stratal.eval.hybrid_eval import evaluate_one_hybrid
    from stratal.inference.m19_serve import predict_m19_version
    from stratal.storage.blobs import BlobStore
    from stratal.storage.manifest import STATUS_ACCEPTED
    from stratal.train import weights
    from stratal.train.config import ModelSpec
    from stratal.train.hybrid_train import HYBRID_TOK_FILE, HybridTokenizer
    from stratal.train.multi_loss import BOS_ID, EOS_ID, PAD_ID, CaptionVocab

    torch.manual_seed(11)
    data_dir = tmp_path / "data"
    blobs = BlobStore(data_dir)

    vision_rows: list[dict[str, object]] = []
    captions = ["a red box on white", "a blue circle on black", "a green tree outside"]
    colors = [(220, 40, 40), (40, 70, 220), (40, 190, 60)]
    for i, (cap, col) in enumerate(zip(captions, colors, strict=True)):
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), col).save(buf, format="PNG")
        res = blobs.put_bytes(buf.getvalue())
        vision_rows.append(
            {
                "row_key": f"r_{i}",
                "status": STATUS_ACCEPTED,
                "split": "test",
                "sha256": res.sha256,
                "caption": cap,
            }
        )

    sec_manifest = tmp_path / "sec_manifest.parquet"
    sec_rows = [
        {
            "status": STATUS_ACCEPTED,
            "split": "test",
            "record": json.dumps({"instruction": "Define sky", "output": "The sky is blue"}),
            "text": "",
            "caption": "",
        },
        {
            "status": STATUS_ACCEPTED,
            "split": "test",
            "record": json.dumps({"instruction": "Define grass", "output": "Grass is green"}),
            "text": "",
            "caption": "",
        },
    ]
    pq.write_table(pa.Table.from_pylist(sec_rows), sec_manifest)

    cv = CaptionVocab.fit(
        [*captions, "Instruction: Define sky Response: The sky is blue Grass is green"],
        max_vocab=128,
    )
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
    model = compile_graph_v2(
        built.spec,
        {
            "image": Shape("image", (3, 32, 32)),
            "caption": Shape("tokens", (24,), vocab=tok.vocab_size),
        },
    )
    w_folder = tmp_path / "weights"
    meta = {
        "task": "multimodal_hybrid",
        "hybrid_mode": "scratch",
        "multimodal_variant": "hybrid",
        "image_size": 32,
        "ctx_len": 24,
        "vocab_size": tok.vocab_size,
        "parameters": sum(p.numel() for p in model.parameters()),
        "model": ModelSpec(name="graph", graph=built.spec).model_dump(mode="json"),
    }
    weights.write(w_folder, model, meta, {HYBRID_TOK_FILE: tok.serialize()})

    # 1. Held-out dual evaluation (with baseline BPB to exercise retention status)
    summary_base = 1.2
    summary, tiles = evaluate_one_hybrid(
        w_folder,
        vision_rows,
        sec_manifest,
        data_dir,
        baseline_bpb=summary_base,
        max_tokens=16,
        max_caption_samples=3,
        device="cpu",
    )
    assert summary["hybrid_mode"] == "scratch"
    assert summary["test_text_bpb"] > 0.0
    assert summary["test_text_perplexity"] >= 1.0
    assert summary["baseline_text_bpb"] == summary_base
    assert summary["forgetting_status"] in ("preserved", "mild_drift", "degraded")
    assert "bleu" in summary and "cider_d" in summary
    assert len(summary["samples"]) == 3
    assert len(summary["text_samples"]) == 2
    assert len(tiles) >= 3

    # 2. Unified serving across text-only, image-only, and image+text
    r_text = predict_m19_version(
        data_dir,
        w_folder,
        {"prompt": "Define sky", "max_tokens": 12, "temperature": 0.0, "seed": 42},
        device="cpu",
    )
    assert r_text["task"] == "multimodal_hybrid"
    assert r_text["mode"] == "text"
    assert isinstance(r_text["text"], str)

    # Determinism check (NFR-4)
    r_text_2 = predict_m19_version(
        data_dir,
        w_folder,
        {"prompt": "Define sky", "max_tokens": 12, "temperature": 0.0, "seed": 42},
        device="cpu",
    )
    assert r_text_2["text"] == r_text["text"]

    img_b64 = _make_b64_png((220, 40, 40))
    r_img = predict_m19_version(
        data_dir,
        w_folder,
        {"image_b64": img_b64, "max_tokens": 12, "temperature": 0.0, "seed": 42},
        device="cpu",
    )
    assert r_img["mode"] == "image"
    assert isinstance(r_img["text"], str)

    r_both = predict_m19_version(
        data_dir,
        w_folder,
        {
            "image_b64": img_b64,
            "prompt": "a red box",
            "max_tokens": 12,
            "temperature": 0.0,
            "seed": 42,
        },
        device="cpu",
    )
    assert r_both["mode"] == "image_text"
    assert isinstance(r_both["text"], str)

    with pytest.raises(ValidationFailed):
        predict_m19_version(data_dir, w_folder, {}, device="cpu")
