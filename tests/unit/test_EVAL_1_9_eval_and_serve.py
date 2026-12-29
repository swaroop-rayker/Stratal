# pyright: basic, reportMissingImports=false
"""Unit tests for M19 held-out evaluation and interactive serving (EVAL-1.9, REG-1.4)."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch

from PIL import Image  # noqa: E402

from stratal.build.arch_templates import build_template  # noqa: E402
from stratal.build.compile_v2 import compile_graph_v2  # noqa: E402
from stratal.build.shapes import Shape  # noqa: E402
from stratal.data.records import (  # noqa: E402
    BOXES_MASKS,
    META_CLASSES,
    META_HAS_MASKS,
    canonical_json,
)
from stratal.eval.dense_eval import _evaluate_one_dense, _save_jpeg_grid  # noqa: E402
from stratal.eval.multimodal_eval import _evaluate_one_multimodal  # noqa: E402
from stratal.inference.m19_serve import predict_m19_version  # noqa: E402
from stratal.storage.blobs import BlobStore  # noqa: E402
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows, write_manifest  # noqa: E402
from stratal.train import weights  # noqa: E402
from stratal.train.config import ModelSpec  # noqa: E402
from stratal.train.multi_loss import CaptionVocab  # noqa: E402
from stratal.train.multimodal_train import VOCAB_FILE, _vocab_payload  # noqa: E402


def _make_boxes_split(data_dir: Path, *, img_size: int = 64, n_rows: int = 9) -> Path:
    blobs = BlobStore(data_dir)
    rows: list[dict[str, Any]] = []
    for i in range(n_rows):
        img = Image.new("RGB", (img_size, img_size), (30 + i * 15, 80, 140))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        sha = blobs.put_bytes(buf.getvalue()).sha256

        mask = Image.new("L", (img_size, img_size), 0)
        for y in range(16, 48):
            for x in range(16, 48):
                mask.putpixel((x, y), 1 + (i % 2))
        mbuf = io.BytesIO()
        mask.save(mbuf, format="PNG")
        msha = blobs.put_bytes(mbuf.getvalue()).sha256

        split = "train" if i < 3 else ("val" if i < 6 else "test")
        boxes = [
            {
                "x1": 0.25,
                "y1": 0.25,
                "x2": 0.75,
                "y2": 0.75,
                "class_id": i % 2,
                "iscrowd": False,
            }
        ]
        rows.append(
            {
                "row_key": f"img_{i:02d}.png",
                "sha256": sha,
                "derived_sha256": sha,
                "width": img_size,
                "height": img_size,
                "derived_width": img_size,
                "derived_height": img_size,
                "status": STATUS_ACCEPTED,
                "split": split,
                "annotations": canonical_json(boxes),
                "num_boxes": 1,
                "mask_sha256": msha,
                "derived_mask_sha256": msha,
            }
        )
    manifest = data_dir / "manifests" / "boxes_eval.parquet"
    write_manifest(
        manifest,
        rows,
        metadata={
            "stratal.dataset_type": BOXES_MASKS,
            META_CLASSES: canonical_json(["cat", "dog"]),
            META_HAS_MASKS: "true",
        },
    )
    return manifest


def _make_caption_split(data_dir: Path, *, img_size: int = 32, n_rows: int = 9) -> Path:
    blobs = BlobStore(data_dir)
    captions = [
        "a red square on blue",
        "a green circle on yellow",
        "a bright orange triangle",
    ]
    rows: list[dict[str, Any]] = []
    for i in range(n_rows):
        img = Image.new("RGB", (img_size, img_size), ((i * 50) % 255, (i * 80) % 255, 120))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        sha = blobs.put_bytes(buf.getvalue()).sha256
        split = "train" if i < 3 else ("val" if i < 6 else "test")
        rows.append(
            {
                "row_key": f"cap_{i:02d}.png",
                "sha256": sha,
                "derived_sha256": sha,
                "width": img_size,
                "height": img_size,
                "status": STATUS_ACCEPTED,
                "split": split,
                "caption": captions[i % len(captions)],
            }
        )
    manifest = data_dir / "manifests" / "caption_eval.parquet"
    write_manifest(manifest, rows, metadata={"stratal.dataset_type": "image_caption"})
    return manifest


def _sample_image_b64(size: int = 64) -> str:
    img = Image.new("RGB", (size, size), (120, 80, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_EVAL_1_9_dense_eval_and_serve_detection_and_segmentation(tmp_path: Path) -> None:
    """Held-out dense_eval and interactive predict_m19_version work for FCOS & Segmentation."""
    data_dir = tmp_path / "data"
    manifest = _make_boxes_split(data_dir, img_size=64, n_rows=9)

    # 1. Detection (FCOS)
    built_det = build_template(
        "detect",
        {
            "task": "detect",
            "backbone": "resnet18",
            "image": 64,
            "fpn": 32,
            "head": "fcos",
            "tower": 1,
            "classes": 2,
        },
    )
    assert built_det.spec is not None
    det_model = compile_graph_v2(built_det.spec, {"image": Shape("image", (3, 64, 64))})
    det_dir = tmp_path / "weights_det"
    weights.write(
        det_dir,
        det_model,
        {
            "task": "detection",
            "dense_kind": "fcos",
            "image_size": 64,
            "classes": ["cat", "dog"],
            "model": ModelSpec(name="graph", graph=built_det.spec).model_dump(mode="json"),
        },
    )

    det_eval, det_tiles = _evaluate_one_dense(
        det_dir,
        manifest,
        data_dir,
        conf_threshold=0.01,
        nms_iou=0.50,
        device="cpu",
        max_samples=10,
    )
    assert det_eval["task"] == "detection"
    assert "map_50_95" in det_eval
    assert "map_50" in det_eval
    _save_jpeg_grid(det_tiles, tmp_path / "det_grid.jpg")
    assert (tmp_path / "det_grid.jpg").is_file()

    pred_det = predict_m19_version(
        data_dir,
        det_dir,
        {"image_b64": _sample_image_b64(64), "conf_threshold": 0.01, "nms_iou": 0.50},
        device="cpu",
    )
    assert pred_det["task"] == "detection"
    assert isinstance(pred_det["boxes"], list)

    # 2. Segmentation
    built_seg = build_template(
        "detect",
        {
            "task": "segment",
            "backbone": "resnet18",
            "image": 64,
            "fpn": 32,
            "head": "fcos",
            "tower": 1,
            "classes": 2,
        },
    )
    assert built_seg.spec is not None
    seg_model = compile_graph_v2(built_seg.spec, {"image": Shape("image", (3, 64, 64))})
    seg_dir = tmp_path / "weights_seg"
    weights.write(
        seg_dir,
        seg_model,
        {
            "task": "segmentation",
            "dense_kind": "segment",
            "image_size": 64,
            "classes": ["cat", "dog"],
            "model": ModelSpec(name="graph", graph=built_seg.spec).model_dump(mode="json"),
        },
    )

    seg_eval, seg_tiles = _evaluate_one_dense(
        seg_dir,
        manifest,
        data_dir,
        conf_threshold=0.05,
        nms_iou=0.50,
        device="cpu",
        max_samples=10,
    )
    assert seg_eval["task"] == "segmentation"
    assert "miou" in seg_eval
    assert "macro_dice" in seg_eval
    _save_jpeg_grid(seg_tiles, tmp_path / "seg_grid.jpg")
    assert (tmp_path / "seg_grid.jpg").is_file()

    pred_seg = predict_m19_version(
        data_dir,
        seg_dir,
        {"image_b64": _sample_image_b64(64)},
        device="cpu",
    )
    assert pred_seg["task"] == "segmentation"
    assert isinstance(pred_seg["mask_png_b64"], str) and len(pred_seg["mask_png_b64"]) > 20
    assert sum(a["area_pct"] for a in pred_seg["class_area_pct"]) == pytest.approx(100.0, abs=0.5)


def test_EVAL_1_9_multimodal_eval_and_serve_clip_and_captioner(tmp_path: Path) -> None:
    """Held-out multimodal_eval and interactive predict_m19_version work for CLIP & Captioner."""
    data_dir = tmp_path / "data_mm"
    manifest = _make_caption_split(data_dir, img_size=32, n_rows=9)
    mm_rows = list(iter_rows(manifest))
    tok = CaptionVocab.fit([str(r["caption"]) for r in mm_rows], max_vocab=128)
    vocab_json = _vocab_payload(tok)

    # 1. CLIP Dual
    built_dual = build_template(
        "multimodal",
        {
            "variant": "dual",
            "image_size": 32,
            "patch": 8,
            "d_model": 32,
            "layers": 1,
            "heads": 2,
            "vocab": tok.size,
            "max_len": 16,
            "embed_dim": 32,
        },
    )
    assert built_dual.spec is not None
    dual_model = compile_graph_v2(
        built_dual.spec,
        {
            "image": Shape("image", (3, 32, 32)),
            "caption": Shape("tokens", (16,), vocab=tok.size),
        },
    )
    dual_dir = tmp_path / "weights_dual"
    weights.write(
        dual_dir,
        dual_model,
        {
            "task": "multimodal_dual",
            "multimodal_variant": "dual",
            "image_size": 32,
            "max_len": 16,
            "vocab_size": tok.size,
            "model": ModelSpec(name="graph", graph=built_dual.spec).model_dump(mode="json"),
        },
        extra={VOCAB_FILE: vocab_json},
    )

    dual_eval, dual_tiles = _evaluate_one_multimodal(
        dual_dir,
        mm_rows,
        data_dir,
        max_tokens=16,
        max_caption_samples=10,
        device="cpu",
        max_samples=10,
    )
    assert dual_eval["variant"] == "dual"
    assert "i2t_r1" in dual_eval
    assert "t2i_r1" in dual_eval
    assert "i2t_medr" in dual_eval and "t2i_medr" in dual_eval
    _save_jpeg_grid(dual_tiles, tmp_path / "dual_grid.jpg")
    assert (tmp_path / "dual_grid.jpg").is_file()

    zs = predict_m19_version(
        data_dir,
        dual_dir,
        {
            "mode": "zero_shot",
            "image_b64": _sample_image_b64(32),
            "candidate_labels": ["a red square", "a green circle"],
        },
        device="cpu",
    )
    assert zs["mode"] == "zero_shot"
    assert len(zs["scores"]) == 2
    assert sum(s["probability"] for s in zs["scores"]) == pytest.approx(1.0, abs=1e-3)

    blobs = BlobStore(data_dir)
    sample_img_path = tmp_path / "cand.png"
    Image.new("RGB", (32, 32), (200, 30, 30)).save(sample_img_path)
    sha = blobs.put_bytes(sample_img_path.read_bytes()).sha256
    ret = predict_m19_version(
        data_dir,
        dual_dir,
        {"mode": "retrieve", "query": "a red square", "top_k": 2},
        device="cpu",
        test_images=[("cand.png", sample_img_path, "a red square", sha)],
    )
    assert ret["mode"] == "retrieve"
    assert len(ret["results"]) == 1
    assert ret["results"][0]["sha256"] == sha

    # 2. Captioner
    built_cap = build_template(
        "multimodal",
        {
            "variant": "caption",
            "image_size": 32,
            "patch": 8,
            "d_model": 32,
            "layers": 1,
            "heads": 2,
            "vocab": tok.size,
            "max_len": 16,
            "embed_dim": 32,
        },
    )
    assert built_cap.spec is not None
    cap_model = compile_graph_v2(
        built_cap.spec,
        {
            "image": Shape("image", (3, 32, 32)),
            "caption": Shape("tokens", (16,), vocab=tok.size),
        },
    )
    cap_dir = tmp_path / "weights_cap"
    weights.write(
        cap_dir,
        cap_model,
        {
            "task": "multimodal_caption",
            "multimodal_variant": "caption",
            "image_size": 32,
            "max_len": 16,
            "vocab_size": tok.size,
            "model": ModelSpec(name="graph", graph=built_cap.spec).model_dump(mode="json"),
        },
        extra={VOCAB_FILE: vocab_json},
    )

    cap_eval, cap_tiles = _evaluate_one_multimodal(
        cap_dir,
        mm_rows,
        data_dir,
        max_tokens=16,
        max_caption_samples=10,
        device="cpu",
        max_samples=10,
    )
    assert cap_eval["variant"] == "caption"
    assert "bleu" in cap_eval
    assert "cider_d" in cap_eval
    _save_jpeg_grid(cap_tiles, tmp_path / "cap_grid.jpg")
    assert (tmp_path / "cap_grid.jpg").is_file()

    pred_cap = predict_m19_version(
        data_dir,
        cap_dir,
        {"image_b64": _sample_image_b64(32), "max_tokens": 8, "temperature": 0.0},
        device="cpu",
    )
    assert pred_cap["task"] == "multimodal_caption"
    assert isinstance(pred_cap["caption"], str)
