# pyright: basic, reportMissingImports=false
# PyTorch, numpy, and Pillow exist only in worker/inference images.
"""Interactive serving for M19 dense prediction & multimodal models (REG-1.4, ADR-0033 §4).

Handles all four M19 model tasks cleanly from a registered version folder:
- ``detection`` (FCOS / CenterNet): predicted boxes ``[{x1, y1, x2, y2, class_id, label, score}]``;
- ``segmentation``: returns colorized PNG mask overlay (base64) + per-class pixel area %;
- ``multimodal_dual``: supports ``zero_shot`` image-vs-candidate-labels scoring and ``retrieve``
  text-to-image search across test-split images;
- ``multimodal_caption``: autoregressive caption generation with configurable decoding params.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from stratal.build.compile_v2 import compile_graph_v2
from stratal.build.shapes import Shape
from stratal.build.spec_v2 import GraphSpecV2
from stratal.core.errors import ValidationFailed
from stratal.eval.multimodal_eval import load_persisted_vocab
from stratal.eval.multimodal_metrics import eos_token_indices, generate_caption
from stratal.storage.blobs import BlobStore
from stratal.train import weights
from stratal.train.config import ModelSpec
from stratal.train.data import to_tensor
from stratal.train.dense_losses import decode_centernet, decode_fcos
from stratal.train.dense_runtime import colorize_mask, fcos_forward_multilevel
from stratal.train.multimodal_train import _decode_ids, _vocab_eos_pad


def _load_pil_image(payload: dict[str, Any], data_dir: Path) -> Image.Image:
    b64 = payload.get("image_b64")
    blob = payload.get("blob")
    if isinstance(b64, str) and b64:
        raw = base64.b64decode(b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if isinstance(blob, str) and blob:
        path = BlobStore(data_dir).path_for(blob)
        if not path.is_file():
            raise ValidationFailed(f"Blob {blob[:12]} was not found.")
        return Image.open(path).convert("RGB")
    raise ValidationFailed("Provide either image_b64 or blob for visual inference.")


@torch.no_grad()
def predict_m19_version(
    data_dir: Path,
    weights_folder: Path,
    payload: dict[str, Any],
    *,
    device: str = "cpu",
    test_images: list[tuple[Any, ...]] | None = None,
) -> dict[str, Any]:
    """Run one interactive prediction for a trained M19 dense or multimodal version."""
    meta = json.loads((weights_folder / "model.json").read_text(encoding="utf-8"))
    mspec = ModelSpec.model_validate(meta["model"])
    assert isinstance(mspec.graph, GraphSpecV2)
    task = str(meta.get("task") or "")
    image_size = int(meta.get("image_size") or 256)

    if task in ("detection", "segmentation"):
        classes = list(meta.get("classes") or [])
        img = _load_pil_image(payload, data_dir)
        orig_w, orig_h = img.size
        resized = img.resize((image_size, image_size), Image.Resampling.BILINEAR)
        x = to_tensor(resized).unsqueeze(0).to(device)

        model = compile_graph_v2(
            mspec.graph, {"image": Shape("image", (3, image_size, image_size))}
        )
        weights.load_into(model, weights_folder)
        model = model.to(device).eval()

        if task == "detection":
            dense_kind = str(meta.get("dense_kind") or "fcos")
            conf_thr = float(payload.get("conf_threshold", 0.25))
            nms_iou = float(payload.get("nms_iou", 0.50))
            if dense_kind == "fcos":
                cls_l, box_l, ctr_l = fcos_forward_multilevel(model, x)
                strides = (8, 16, 32)[: len(cls_l)]
                dec = decode_fcos(
                    cls_l,
                    box_l,
                    ctr_l,
                    strides=strides,
                    image_size=image_size,
                    conf_threshold=conf_thr,
                    nms_iou=nms_iou,
                )[0]
            else:
                outs = model({"image": x})
                dec = decode_centernet(
                    outs["heat"], outs["wh"], outs["off"], conf_threshold=conf_thr
                )[0]
            boxes_out = []
            for bx, sc, cid in zip(
                dec.boxes.cpu().tolist(),
                dec.scores.cpu().tolist(),
                dec.labels.cpu().tolist(),
                strict=True,
            ):
                label = classes[int(cid)] if 0 <= int(cid) < len(classes) else f"class_{cid}"
                boxes_out.append(
                    {
                        "x1": round(float(bx[0]), 5),
                        "y1": round(float(bx[1]), 5),
                        "x2": round(float(bx[2]), 5),
                        "y2": round(float(bx[3]), 5),
                        "class_id": int(cid),
                        "label": label,
                        "score": round(float(sc), 5),
                    }
                )
            return {
                "task": "detection",
                "dense_kind": dense_kind,
                "width": orig_w,
                "height": orig_h,
                "boxes": boxes_out,
                "device": "gpu" if device == "cuda" else "cpu",
            }

        # Semantic segmentation
        outs = model({"image": x})
        logits_up = F.interpolate(
            outs["masks"].float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False
        )
        mask_np = logits_up.argmax(dim=1)[0].cpu().numpy()
        col_img = colorize_mask(mask_np)
        buf = io.BytesIO()
        col_img.save(buf, format="PNG")
        total_px = max(1, int(mask_np.size))
        areas: list[dict[str, Any]] = []
        for cid in sorted(int(c) for c in np.unique(mask_np)):
            pct = round(float((mask_np == cid).sum()) * 100.0 / total_px, 2)
            lbl = (
                "background"
                if cid == 0
                else (classes[cid - 1] if cid - 1 < len(classes) else f"class_{cid}")
            )
            areas.append({"class_id": cid, "label": lbl, "area_pct": pct})
        return {
            "task": "segmentation",
            "width": orig_w,
            "height": orig_h,
            "mask_png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "class_area_pct": areas,
            "device": "gpu" if device == "cuda" else "cpu",
        }

    # Multimodal (dual or caption)
    variant = str(
        meta.get("multimodal_variant") or ("caption" if task == "multimodal_caption" else "dual")
    )
    max_len = int(meta.get("max_len") or 48)
    vocab_size = int(meta.get("vocab_size") or 16_000)
    tok = load_persisted_vocab(weights_folder, data_dir, vocab_size)
    bos_id, eos_id, pad_id = _vocab_eos_pad(tok)
    image_key = next((k for k, v in mspec.graph.inputs.items() if v.kind == "image"), "image")
    caption_key = next((k for k, v in mspec.graph.inputs.items() if v.kind == "tokens"), "caption")

    model = compile_graph_v2(
        mspec.graph,
        {
            image_key: Shape("image", (3, image_size, image_size)),
            caption_key: Shape("tokens", (max_len,), vocab=tok.size),
        },
    )
    weights.load_into(model, weights_folder)
    model = model.to(device).eval()

    if variant == "caption":
        img = _load_pil_image(payload, data_dir)
        x = to_tensor(img.resize((image_size, image_size), Image.Resampling.BILINEAR))
        ids = generate_caption(
            model,
            x,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            max_len=min(max_len, int(payload.get("max_tokens", max_len))),
            image_key=image_key,
            caption_key=caption_key,
            output_key="caption",
            temperature=float(payload.get("temperature", 0.0)),
            top_k=int(payload.get("top_k", 0)),
            top_p=float(payload.get("top_p", 1.0)),
            seed=int(payload.get("seed", 0)),
        )
        return {
            "task": "multimodal_caption",
            "caption": _decode_ids(tok, ids),
            "device": "gpu" if device == "cuda" else "cpu",
        }

    # CLIP Dual: zero_shot or retrieve
    mode = str(payload.get("mode") or "zero_shot")
    match_node = model.nodes["match"] if "match" in model.nodes else None  # noqa: SIM401
    if mode == "zero_shot":
        raw_labels = payload.get("candidate_labels") or []
        labels_list = [str(s).strip() for s in raw_labels if str(s).strip()]
        if not labels_list:
            raise ValidationFailed("zero_shot mode requires non-empty candidate_labels.")
        img = _load_pil_image(payload, data_dir)
        x_img = (
            to_tensor(img.resize((image_size, image_size), Image.Resampling.BILINEAR))
            .unsqueeze(0)
            .expand(len(labels_list), -1, -1, -1)
            .to(device)
        )
        cap_t = torch.tensor(
            [tok.encode(lbl, max_len=max_len) for lbl in labels_list],
            dtype=torch.long,
            device=device,
        )
        eos_idx = eos_token_indices(cap_t, eos_id=eos_id, pad_id=pad_id)
        outs = model({image_key: x_img, caption_key: cap_t}, eos_indices=eos_idx)
        logits = outs["match"][0].float()
        probs = F.softmax(logits, dim=-1).cpu().tolist()
        sims = (
            (match_node.last_image_embeds[0:1] @ match_node.last_text_embeds.T)[0].cpu().tolist()
            if match_node is not None and match_node.last_image_embeds is not None
            else probs
        )
        ranked = sorted(
            [
                {"label": lbl, "probability": round(float(p), 5), "similarity": round(float(s), 5)}
                for lbl, p, s in zip(labels_list, probs, sims, strict=True)
            ],
            key=lambda r: -r["similarity"],
        )
        return {
            "task": "multimodal_dual",
            "mode": "zero_shot",
            "scores": ranked,
            "device": "gpu" if device == "cuda" else "cpu",
        }

    # Retrieve top-K matching test images for a text query
    query = str(payload.get("query") or "").strip()
    if not query:
        raise ValidationFailed("retrieve mode requires a non-empty text query.")
    top_k = max(1, min(20, int(payload.get("top_k", 5))))
    candidates = (test_images or [])[:256]
    if not candidates:
        return {
            "task": "multimodal_dual",
            "mode": "retrieve",
            "query": query,
            "results": [],
            "device": "gpu" if device == "cuda" else "cpu",
        }
    cap_q = torch.tensor([tok.encode(query, max_len=max_len)], dtype=torch.long, device=device)
    eos_q = eos_token_indices(cap_q, eos_id=eos_id, pad_id=pad_id)
    results_scored: list[dict[str, Any]] = []
    for i in range(0, len(candidates), 32):
        chunk = candidates[i : i + 32]
        imgs_t = torch.stack(
            [
                to_tensor(
                    Image.open(item[1])
                    .convert("RGB")
                    .resize((image_size, image_size), Image.Resampling.BILINEAR)
                )
                for item in chunk
            ]
        ).to(device)
        cap_rep = cap_q.expand(len(chunk), -1)
        eos_rep = eos_q.expand(len(chunk))
        _ = model({image_key: imgs_t, caption_key: cap_rep}, eos_indices=eos_rep)
        if match_node is not None and match_node.last_image_embeds is not None:
            sims = (
                (match_node.last_image_embeds * match_node.last_text_embeds)
                .sum(dim=-1)
                .cpu()
                .tolist()
            )
            for item, sc in zip(chunk, sims, strict=True):
                rkey = str(item[0])
                rcap = str(item[2])
                sha = str(item[3]) if len(item) >= 4 and item[3] else None
                entry: dict[str, Any] = {
                    "row_key": rkey,
                    "score": round(float(sc), 5),
                    "caption": rcap,
                }
                if sha is not None:
                    entry["sha256"] = sha
                results_scored.append(entry)
    results_scored.sort(key=lambda r: -r["score"])
    return {
        "task": "multimodal_dual",
        "mode": "retrieve",
        "query": query,
        "results": results_scored[:top_k],
        "device": "gpu" if device == "cuda" else "cpu",
    }
