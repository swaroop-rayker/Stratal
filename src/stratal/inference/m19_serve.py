# pyright: basic, reportMissingImports=false
# PyTorch, numpy, and Pillow exist only in worker/inference images.
"""Interactive serving for M19 dense prediction & multimodal models (REG-1.4, ADR-0033 §4).

Handles all five M19/M19b model tasks cleanly from a registered version folder:
- ``detection`` (FCOS / CenterNet): predicted boxes ``[{x1, y1, x2, y2, class_id, label, score}]``;
- ``segmentation``: returns colorized PNG mask overlay (base64) + per-class pixel area %;
- ``multimodal_dual``: supports ``zero_shot`` image-vs-candidate-labels scoring and ``retrieve``
  text-to-image search across test-split images;
- ``multimodal_caption``: autoregressive caption generation with configurable decoding params;
- ``multimodal_hybrid`` (M19b, EVAL-1.10): unified text-only, image-only, and image+text
  generation for both Mode A (scratch) and Mode B (pretrained CLIP + 4-bit Qwen3-1.7B).
"""

from __future__ import annotations

import base64
import gc
import io
import json
import os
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
def _predict_hybrid_vlm(
    data_dir: Path,
    weights_folder: Path,
    meta: dict[str, Any],
    payload: dict[str, Any],
    *,
    device: str,
) -> dict[str, Any]:
    """Unified text-only, image-only, and image+text serving for Hybrid VLM (EVAL-1.10)."""
    from stratal.train.hybrid_train import (
        hybrid_forward_text,
        hybrid_forward_vision_text,
        load_hybrid_tokenizer,
    )
    from stratal.train.hybrid_vlm_core import generate_hybrid_tokens

    has_image = bool(payload.get("image_b64") or payload.get("blob"))
    prompt = str(payload.get("prompt") or "").strip()
    if not has_image and not prompt:
        raise ValidationFailed("Provide a text prompt, an image, or both for Hybrid VLM inference.")
    input_mode = "image_text" if (has_image and prompt) else ("image" if has_image else "text")
    max_tokens = int(payload.get("max_tokens", 48))
    temperature = float(payload.get("temperature", 0.0))
    top_k = int(payload.get("top_k", 0))
    top_p = float(payload.get("top_p", 1.0))
    seed = int(payload.get("seed", 0))
    hybrid_mode = str(meta.get("hybrid_mode") or "scratch")

    if hybrid_mode == "pretrained":
        from peft import LoraConfig, get_peft_model
        from safetensors.torch import load_file
        from torch import nn
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            CLIPVisionModel,
        )

        from stratal.pretrained.catalog import local_path
        from stratal.pretrained.status import models_dir

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        qwen_dir = local_path(models_dir(data_dir), "qwen3-1.7b")
        clip_dir = local_path(models_dir(data_dir), "clip-vit-b-32-laion2b")
        qtok = AutoTokenizer.from_pretrained(str(qwen_dir), local_files_only=True)
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            str(qwen_dir),
            quantization_config=bnb,
            device_map={"": 0},
            dtype=torch.bfloat16,
            local_files_only=True,
        )
        llm = get_peft_model(
            base,
            LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                target_modules=["q_proj", "v_proj"],
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
        hidden = int(base.config.hidden_size)
        projector = nn.Sequential(
            nn.Linear(768, hidden, dtype=torch.bfloat16),
            nn.GELU(),
            nn.Linear(hidden, hidden, dtype=torch.bfloat16),
        ).to(device)
        saved = load_file(str(weights_folder / "model.safetensors"))
        projector.load_state_dict(
            {k[len("projector.") :]: v for k, v in saved.items() if k.startswith("projector.")},
            strict=True,
        )
        llm.load_state_dict(
            {k[len("lora.") :]: v for k, v in saved.items() if k.startswith("lora.")},
            strict=False,
        )
        projector.eval()
        llm.eval()
        clip_vis: Any = None
        try:
            torch.manual_seed(seed)
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_tokens,
                "do_sample": temperature > 0.0,
                "pad_token_id": qtok.eos_token_id,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
                if top_k > 0:
                    gen_kwargs["top_k"] = top_k
                gen_kwargs["top_p"] = top_p
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                if not has_image:
                    ids = qtok(prompt, return_tensors="pt").input_ids.to(device)
                    out_ids = llm.generate(input_ids=ids, **gen_kwargs)
                    text_out = qtok.decode(out_ids[0][ids.shape[1] :], skip_special_tokens=True)
                else:
                    clip_vis = (
                        CLIPVisionModel.from_pretrained(
                            str(clip_dir), dtype=torch.bfloat16, local_files_only=True
                        )
                        .to(device)
                        .eval()
                    )
                    im = _load_pil_image(payload, data_dir).resize(
                        (224, 224), Image.Resampling.BILINEAR
                    )
                    px = to_tensor(im).unsqueeze(0).to(device, dtype=torch.bfloat16)
                    vis_emb = projector(clip_vis(pixel_values=px).last_hidden_state)
                    if prompt:
                        p_ids = qtok(prompt, return_tensors="pt").input_ids.to(device)
                        inp_emb = torch.cat([vis_emb, llm.get_input_embeddings()(p_ids)], dim=1)
                    else:
                        inp_emb = vis_emb
                    out_ids = llm.generate(inputs_embeds=inp_emb, **gen_kwargs)
                    text_out = qtok.decode(out_ids[0], skip_special_tokens=True)
        finally:
            del projector, llm, base
            if clip_vis is not None:
                del clip_vis
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        return {
            "task": "multimodal_hybrid",
            "hybrid_mode": "pretrained",
            "mode": input_mode,
            "text": text_out.strip(),
            "device": "gpu" if device == "cuda" else "cpu",
        }

    # Mode A: scratch compiled v2 Hybrid VLM
    mspec = ModelSpec.model_validate(meta["model"])
    assert isinstance(mspec.graph, GraphSpecV2)
    image_size = int(meta.get("image_size") or 128)
    ctx_len = int(meta.get("ctx_len") or 128)
    tok = load_hybrid_tokenizer(weights_folder)
    model = compile_graph_v2(
        mspec.graph,
        {
            "image": Shape("image", (3, image_size, image_size)),
            "caption": Shape("tokens", (ctx_len,), vocab=tok.vocab_size),
        },
    )
    weights.load_into(model, weights_folder)
    model = model.to(device).eval()

    prompt_ids = (
        [i for i in tok.encode(prompt, max_len=ctx_len, add_bos_eos=False) if i != tok.pad_id]
        if prompt
        else []
    )
    start_ids = [tok.bos_id, *prompt_ids] if prompt_ids else [tok.bos_id]

    if has_image:
        im = _load_pil_image(payload, data_dir).resize(
            (image_size, image_size), Image.Resampling.BILINEAR
        )
        img_b = to_tensor(im).unsqueeze(0).to(device)

        def _next_logits(seq: list[int]) -> torch.Tensor:
            t_in = torch.tensor([seq[-ctx_len:]], dtype=torch.long, device=device)
            lg, _ = hybrid_forward_vision_text(model, img_b, t_in)
            return lg[0, -1, :]
    else:

        def _next_logits(seq: list[int]) -> torch.Tensor:
            t_in = torch.tensor([seq[-ctx_len:]], dtype=torch.long, device=device)
            return hybrid_forward_text(model, t_in)[0, -1, :]

    gen_ids = generate_hybrid_tokens(
        _next_logits,
        start_ids,
        eos_id=tok.eos_id,
        max_new_tokens=min(max_tokens, ctx_len),
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        seed=seed,
    )
    return {
        "task": "multimodal_hybrid",
        "hybrid_mode": "scratch",
        "mode": input_mode,
        "text": tok.decode(gen_ids),
        "device": "gpu" if device == "cuda" else "cpu",
    }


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
    task = str(meta.get("task") or "")
    if task == "multimodal_hybrid":
        return _predict_hybrid_vlm(data_dir, weights_folder, meta, payload, device=device)
    mspec = ModelSpec.model_validate(meta["model"])
    assert isinstance(mspec.graph, GraphSpecV2)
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
