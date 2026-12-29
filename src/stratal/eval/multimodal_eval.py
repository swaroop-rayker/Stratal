# pyright: basic, reportMissingImports=false
# PyTorch, numpy, sacrebleu, and Pillow exist in worker images.
"""Held-out multimodal evaluation stage (EVAL-1.9, ADR-0033 §4).

Evaluates trained CLIP dual encoders (full test-split I2T/T2I Recall@1/5/10, MedR,
pos/neg similarity margin, retrieval gallery) and cross-attention image captioners
(BLEU, in-house CIDEr-D, CLIP alignment when pulled, test perplexity, caption gallery),
persisting ``EvalReport(kind='multimodal_eval')``.
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from stratal.core.errors import StratalError
from stratal.data import registry
from stratal.db.models import EvalReport, ModelVersion
from stratal.pretrained.catalog import local_path
from stratal.pretrained.status import models_dir
from stratal.runtime.gpu_lease import gpu_lease
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED

if TYPE_CHECKING:
    from stratal.runtime.stages import StageResult, StageRun

STAGE = "multimodal_eval"
VRAM_FRACTION = 0.85


class MultimodalEvalConfig(BaseModel):
    """Settings for the ``multimodal_eval`` held-out report stage (EVAL-1.9)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_version_id: str
    max_samples: int = Field(default=500, ge=1, le=5000)
    max_tokens: int = Field(default=48, ge=8, le=128)
    max_caption_samples: int = Field(default=200, ge=4, le=1000)
    compute_clip_score: bool = Field(default=False)
    others: list[str] = Field(default_factory=list)


def load_persisted_vocab(weights_folder: Path, data_dir: Path, vocab_limit: int) -> Any:
    """Reload ``vocab.json`` saved beside a multimodal model's weights (NFR-7)."""
    from stratal.train.multi_loss import BOS_ID, EOS_ID, PAD_ID, CaptionVocab, ClipCaptionTokenizer
    from stratal.train.multimodal_train import VOCAB_FILE

    vp = weights_folder / VOCAB_FILE
    if vp.is_file():
        raw = json.loads(vp.read_text(encoding="utf-8"))
        if raw.get("kind") == "word" and isinstance(raw.get("stoi"), dict):
            return CaptionVocab(
                {str(k): int(v) for k, v in raw["stoi"].items()},
                max_vocab=int(raw.get("size", vocab_limit)),
            )
        if raw.get("kind") == "clip_b32":
            loaded = ClipCaptionTokenizer.try_load(
                data_dir, vocab_limit=int(raw.get("size", vocab_limit))
            )
            if loaded is not None:
                return loaded
    loaded = ClipCaptionTokenizer.try_load(data_dir, vocab_limit=vocab_limit)
    if loaded is not None:
        return loaded
    return CaptionVocab(
        {"<pad>": PAD_ID, "<unk>": 1, "<bos>": BOS_ID, "<eos>": EOS_ID}, max_vocab=vocab_limit
    )


def _save_jpeg_grid(tiles: list[Image.Image], path: Path) -> None:
    if not tiles:
        return
    cols = min(4, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    tw, th = tiles[0].size
    canvas = Image.new("RGB", (cols * tw, rows * th), (14, 17, 22))
    for i, tile in enumerate(tiles[:8]):
        r, c = divmod(i, cols)
        canvas.paste(tile.resize((tw, th)), (c * tw, r * th))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part")
    canvas.save(tmp, format="JPEG", quality=88)
    os.replace(tmp, path)


def _try_clip_similarity(
    data_dir: Path, images: list[Image.Image], captions: list[str], device: str
) -> float | None:
    """Compute mean CLIP ViT-B/32 cosine similarity if pulled locally (never downloads)."""
    import numpy as np
    import torch

    try:
        clip_dir = local_path(models_dir(data_dir), "clip-vit-b-32-laion2b")
        if not clip_dir.is_dir():
            return None
        from transformers import CLIPModel, CLIPProcessor

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        proc = CLIPProcessor.from_pretrained(str(clip_dir), local_files_only=True)
        model = CLIPModel.from_pretrained(str(clip_dir), local_files_only=True).to(device).eval()
    except Exception:
        return None
    scores: list[float] = []
    try:
        for i in range(0, len(images), 16):
            imgs = images[i : i + 16]
            caps = [c or "image" for c in captions[i : i + 16]]
            inp = proc(text=caps, images=imgs, return_tensors="pt", padding=True, truncation=True)
            inp = {k: v.to(device) for k, v in inp.items()}
            with torch.no_grad():
                out = model(**inp)
                ie = torch.nn.functional.normalize(out.image_embeds.float(), dim=-1)
                te = torch.nn.functional.normalize(out.text_embeds.float(), dim=-1)
                sims = (ie * te).sum(dim=-1).cpu().tolist()
                scores.extend(float(s) for s in sims)
    finally:
        del model, proc
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    return round(float(np.mean(scores)), 5) if scores else None


def _evaluate_one_multimodal(
    weights_folder: Path,
    rows: list[dict[str, Any]],
    data_dir: Path,
    *,
    max_tokens: int,
    max_caption_samples: int,
    device: str,
    max_samples: int = 500,
    compute_clip_score: bool = False,
) -> tuple[dict[str, Any], list[Image.Image]]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from stratal.build.compile_v2 import compile_graph_v2
    from stratal.build.shapes import Shape
    from stratal.build.spec_v2 import GraphSpecV2
    from stratal.eval.multimodal_metrics import (
        compute_retrieval_metrics,
        eos_token_indices,
        generate_caption,
    )
    from stratal.eval.task_metrics import cider_d
    from stratal.train import weights
    from stratal.train.config import ModelSpec
    from stratal.train.dense_runtime import draw_caption_tile, tensor_to_pil
    from stratal.train.multi_loss import ImageCaptionDataset
    from stratal.train.multimodal_train import _decode_ids, _vocab_eos_pad

    meta = json.loads((weights_folder / "model.json").read_text(encoding="utf-8"))
    mspec = ModelSpec.model_validate(meta["model"])
    assert isinstance(mspec.graph, GraphSpecV2)
    variant = str(meta.get("multimodal_variant") or "dual")
    image_size = int(meta.get("image_size") or 64)
    max_len = int(meta.get("max_len") or 48)
    vocab_size = int(meta.get("vocab_size") or 16_000)

    tok = load_persisted_vocab(weights_folder, data_dir, vocab_size)
    bos_id, eos_id, pad_id = _vocab_eos_pad(tok)
    blobs = BlobStore(data_dir)

    test_items: list[tuple[Path, str]] = []
    val_items: list[tuple[Path, str]] = []
    for row in sorted(rows, key=lambda r: str(r["row_key"])):
        if row.get("status") != STATUS_ACCEPTED:
            continue
        sp = str(row.get("split") or "")
        sha = str(row.get("derived_sha256") or row["sha256"])
        cap = str(row.get("caption") or "")
        if sp == "test":
            test_items.append((blobs.path_for(sha), cap))
        elif sp == "val":
            val_items.append((blobs.path_for(sha), cap))

    used_split = "test" if test_items else "val"
    chosen = (test_items or val_items)[:max_samples]
    image_key = next((k for k, v in mspec.graph.inputs.items() if v.kind == "image"), "image")
    caption_key = next((k for k, v in mspec.graph.inputs.items() if v.kind == "tokens"), "caption")
    ds = ImageCaptionDataset(
        chosen,
        image_size=(image_size, image_size),
        max_len=max_len,
        vocab=tok,
        image_key=image_key,
        caption_key=caption_key,
    )

    model = compile_graph_v2(
        mspec.graph,
        {
            image_key: Shape("image", (3, image_size, image_size)),
            caption_key: Shape("tokens", (max_len,), vocab=tok.size),
        },
    )
    weights.load_into(model, weights_folder)
    model = model.to(device).eval()

    tiles: list[Image.Image] = []
    try:
        if variant == "dual":
            loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
            match_node = model.nodes["match"] if "match" in model.nodes else None  # noqa: SIM401
            img_embs: list[np.ndarray] = []
            txt_embs: list[np.ndarray] = []
            with torch.no_grad():
                for inputs, _ in loader:
                    img = inputs[image_key].to(device)
                    cap = inputs[caption_key].to(device)
                    eos_idx = eos_token_indices(cap, eos_id=eos_id, pad_id=pad_id)
                    _ = model({image_key: img, caption_key: cap}, eos_indices=eos_idx)
                    if match_node is not None and match_node.last_image_embeds is not None:
                        img_embs.append(match_node.last_image_embeds.detach().cpu().numpy())
                        txt_embs.append(match_node.last_text_embeds.detach().cpu().numpy())
            all_img = np.concatenate(img_embs, axis=0) if img_embs else np.zeros((0, 1))
            all_txt = np.concatenate(txt_embs, axis=0) if txt_embs else np.zeros((0, 1))
            rm = compute_retrieval_metrics(all_img, all_txt)
            if len(chosen) > 0 and all_img.shape[0] > 0:
                sim = all_img @ all_txt.T
                for idx in range(min(8, len(chosen))):
                    top_j = int(np.argmax(sim[idx]))
                    sc = float(sim[idx, top_j])
                    inp, _ = ds[idx]
                    tiles.append(
                        draw_caption_tile(
                            tensor_to_pil(inp[image_key]),
                            pred_text=f"({sc:.2f}) {chosen[top_j][1]}",
                            ref_text=chosen[idx][1],
                        )
                    )
            summary: dict[str, Any] = {
                "variant": "dual",
                "split": used_split,
                "parameters": int(meta.get("parameters") or 0),
                **rm.to_dict(),
            }
        else:
            loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
            loss_sum = 0.0
            seen = 0
            with torch.no_grad():
                for inputs, targets in loader:
                    img = inputs[image_key].to(device)
                    cap = inputs[caption_key].to(device)
                    tgt = targets["caption"].to(device)
                    outs = model({image_key: img, caption_key: cap})
                    logits = outs["caption"].float()
                    sl = logits[:, :-1, :].reshape(-1, logits.shape[-1])
                    st = tgt[:, 1:].long().reshape(-1)
                    loss = (
                        F.cross_entropy(sl, st, ignore_index=pad_id)
                        if (st != pad_id).any()
                        else F.cross_entropy(sl, st)
                    )
                    bsz = int(img.shape[0])
                    loss_sum += float(loss.detach()) * bsz
                    seen += bsz
            mean_loss = loss_sum / max(seen, 1)
            ppl = round(math.exp(min(mean_loss, 20.0)), 4)

            eval_n = min(len(ds), max_caption_samples)
            preds: list[str] = []
            refs: list[str] = []
            pil_imgs: list[Image.Image] = []
            samples_list: list[dict[str, str]] = []
            for idx in range(eval_n):
                inp, _ = ds[idx]
                gen_ids = generate_caption(
                    model,
                    inp[image_key],
                    bos_id=bos_id,
                    eos_id=eos_id,
                    pad_id=pad_id,
                    max_len=min(max_len, max_tokens),
                    image_key=image_key,
                    caption_key=caption_key,
                    output_key="caption",
                    temperature=0.0,
                )
                p_txt = _decode_ids(tok, gen_ids)
                r_txt = chosen[idx][1]
                preds.append(p_txt)
                refs.append(r_txt)
                pil_im = tensor_to_pil(inp[image_key])
                pil_imgs.append(pil_im)
                if len(tiles) < 8:
                    tiles.append(draw_caption_tile(pil_im, pred_text=p_txt, ref_text=r_txt))
                    samples_list.append({"pred": p_txt, "ref": r_txt})

            bleu_score = 0.0
            try:
                import sacrebleu

                bleu_score = round(float(sacrebleu.corpus_bleu(preds, [refs]).score), 3)
            except Exception:
                bleu_score = 0.0
            cider_val = round(float(cider_d(preds, [[r] for r in refs])), 5) if preds else 0.0
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            clip_sim = (
                _try_clip_similarity(data_dir, pil_imgs[:64], preds[:64], device)
                if compute_clip_score
                else None
            )
            summary = {
                "variant": "caption",
                "split": used_split,
                "num_evaluated": eval_n,
                "parameters": int(meta.get("parameters") or 0),
                "test_loss": round(mean_loss, 5),
                "perplexity": ppl,
                "bleu": bleu_score,
                "cider_d": cider_val,
                "clip_score": clip_sim,
                "samples": samples_list,
            }
            return summary, tiles
    finally:
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    return summary, tiles


def run_multimodal_eval(run: StageRun) -> StageResult:
    """Execute ``multimodal_eval`` and save ``EvalReport(kind='multimodal_eval')`` (EVAL-1.9)."""
    import torch

    from stratal.runtime.stages import StageResult

    started = time.monotonic()
    config = MultimodalEvalConfig.model_validate(run.config)
    ctx = run.ctx

    with Session(run.engine) as session:
        ver = session.get(ModelVersion, config.model_version_id)
        if ver is None or ver.weights_status != "present" or not ver.weights_path:
            raise StratalError(f"Model version {config.model_version_id} has no weights on disk.")
        split_id = ver.dataset_version_id
        if not split_id:
            raise StratalError(f"Model version {config.model_version_id} has no dataset split.")
        rows = list(registry.load_version(session, run.data_dir, split_id))
        primary_folder = run.data_dir / str(ver.weights_path)
        other_folders: list[tuple[str, Path]] = []
        for oid in config.others:
            if oid == config.model_version_id:
                continue
            ov = session.get(ModelVersion, oid)
            if ov is not None and ov.weights_status == "present" and ov.weights_path:
                other_folders.append((oid, run.data_dir / str(ov.weights_path)))

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def _work() -> tuple[dict[str, Any], list[dict[str, Any]], list[Image.Image]]:
        primary, tiles = _evaluate_one_multimodal(
            primary_folder,
            rows,
            run.data_dir,
            max_tokens=config.max_tokens,
            max_caption_samples=config.max_caption_samples,
            device=device,
            max_samples=config.max_samples,
            compute_clip_score=config.compute_clip_score,
        )
        comparisons: list[dict[str, Any]] = [
            {"model_version_id": config.model_version_id, **primary}
        ]
        for oid, ofolder in other_folders:
            osumm, _ = _evaluate_one_multimodal(
                ofolder,
                rows,
                run.data_dir,
                max_tokens=config.max_tokens,
                max_caption_samples=config.max_caption_samples,
                device=device,
                max_samples=config.max_samples,
                compute_clip_score=config.compute_clip_score,
            )
            comparisons.append({"model_version_id": oid, **osumm})
        return primary, comparisons, tiles

    if device == "cuda":
        with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
            primary, comparisons, tiles = _work()
    else:
        primary, comparisons, tiles = _work()

    report_body: dict[str, Any] = {
        "model_version_id": config.model_version_id,
        "dataset_version_id": split_id,
        **primary,
        "comparison": comparisons,
        "seconds": round(time.monotonic() - started, 1),
    }

    with Session(run.engine) as session, session.begin():
        row = EvalReport(
            version_id=split_id,
            kind="multimodal_eval",
            report=report_body,
            job_id=ctx.job_id,
            model_version_id=config.model_version_id,
        )
        session.add(row)
        session.flush()
        report_id = int(row.id)
        if tiles:
            grid_rel = f"reports/{report_id}/grid.jpg"
            _save_jpeg_grid(tiles, run.data_dir / grid_rel)
            row.report = {**report_body, "grid": grid_rel}

    ctx.emit(
        stage=STAGE,
        substage="finish",
        message=f"Multimodal evaluation report #{report_id} complete ({primary['variant']})",
        metrics={"report_id": report_id},
    )
    return StageResult(metrics={"report_id": report_id})
