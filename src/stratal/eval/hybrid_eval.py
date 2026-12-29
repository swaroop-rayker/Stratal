# pyright: basic, reportMissingImports=false
# PyTorch, numpy, sacrebleu, and Pillow exist in worker images.
"""Held-out hybrid VLM evaluation stage (EVAL-1.10, ADR-0033 Addendum A).

Scores BOTH:
1. Text / knowledge retention on the secondary split (``test_text_loss``,
   ``test_text_bpb``, ``test_text_perplexity``, ``bpb_delta``, and ``forgetting_status``
   via :func:`compute_hybrid_retention`);
2. Vision grounding on the primary ``image_caption`` test split (``bleu``, in-house
   ``cider_d``, optional local ``clip_score``, sample predicted/ref captions, text
   continuations, and visual+text tile gallery ``grid.jpg``).

Persists ``EvalReport(kind='hybrid_eval')``. Top-level imports remain pure Python so
``stages.py`` can import ``HybridEvalConfig`` inside the torch-free ``api`` container.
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
from sqlalchemy import select
from sqlalchemy.orm import Session

from stratal.core.errors import StratalError
from stratal.data import registry
from stratal.db.models import EvalReport, ModelVersion
from stratal.eval.hybrid_metrics import compute_hybrid_retention
from stratal.pretrained.catalog import local_path
from stratal.pretrained.status import models_dir
from stratal.runtime.gpu_lease import gpu_lease
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows

if TYPE_CHECKING:
    from stratal.runtime.stages import StageResult, StageRun

STAGE = "hybrid_eval"
VRAM_FRACTION = 0.85


class HybridEvalConfig(BaseModel):
    """Settings for the ``hybrid_eval`` held-out report stage (EVAL-1.10)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_version_id: str
    max_samples: int = Field(default=500, ge=1, le=5000)
    max_tokens: int = Field(default=48, ge=8, le=128)
    max_caption_samples: int = Field(default=200, ge=4, le=1000)
    compute_clip_score: bool = Field(default=False)
    baseline_version_id: str | None = Field(default=None)
    others: list[str] = Field(default_factory=list)


def _save_jpeg_grid(tiles: list[Image.Image], path: Path) -> None:
    if not tiles:
        return
    cols = min(3, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    tw, th = tiles[0].size
    canvas = Image.new("RGB", (cols * tw, rows * th), (14, 17, 22))
    for i, tile in enumerate(tiles[:9]):
        r, c = divmod(i, cols)
        canvas.paste(tile.resize((tw, th)), (c * tw, r * th))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part")
    canvas.save(tmp, format="JPEG", quality=88)
    os.replace(tmp, path)


def _load_text_eval_items(
    text_manifest: Path | None,
    data_dir: Path,
    vision_captions: list[str],
    *,
    ctx_len: int,
    tokenizer: Any,
    max_samples: int,
) -> tuple[Any, list[str], int, str]:
    """Return ``(dataset, raw_texts, utf8_bytes, split_name)`` for held-out text evaluation."""
    from stratal.data.tokenizer_stage import tokenizer_metadata
    from stratal.train.hybrid_train import InstructionTextDataset, format_instruction_row
    from stratal.train.lm_data import load_lm_datasets

    if text_manifest is not None:
        tok_meta = tokenizer_metadata(text_manifest)
        if tok_meta is not None and tok_meta.get("sha256"):
            _, va_lm, te_lm, _ = load_lm_datasets(text_manifest, data_dir, ctx_len=ctx_len)
            chosen_lm = te_lm if len(te_lm) > 0 else va_lm
            used = "test" if len(te_lm) > 0 else "val"
            sample_texts: list[str] = []
            for idx in range(min(4, len(chosen_lm))):
                x_d, _ = chosen_lm[idx]
                sample_texts.append(tokenizer.decode(x_d["tokens"][:24].tolist()))
            return chosen_lm, sample_texts, int(chosen_lm.utf8_bytes), used

        te_txt: list[str] = []
        va_txt: list[str] = []
        for row in iter_rows(
            text_manifest, columns=["status", "split", "record", "text", "caption"]
        ):
            if row.get("status") != STATUS_ACCEPTED:
                continue
            t = format_instruction_row(row)
            if not t:
                continue
            if row.get("split") == "test":
                te_txt.append(t)
            elif row.get("split") == "val":
                va_txt.append(t)
        chosen = (te_txt or va_txt)[:max_samples]
        used = "test" if te_txt else "val"
        ds = InstructionTextDataset(chosen, tokenizer=tokenizer, ctx_len=ctx_len)
        return ds, chosen[:4], int(ds.utf8_bytes), used

    chosen = vision_captions[:max_samples]
    ds = InstructionTextDataset(chosen, tokenizer=tokenizer, ctx_len=ctx_len)
    return ds, chosen[:4], int(ds.utf8_bytes), "val"


def evaluate_one_hybrid(
    weights_folder: Path,
    vision_rows: list[dict[str, Any]],
    text_manifest: Path | None,
    data_dir: Path,
    *,
    baseline_bpb: float | None,
    max_tokens: int,
    max_caption_samples: int,
    max_samples: int = 500,
    compute_clip_score: bool = False,
    device: str = "cpu",
) -> tuple[dict[str, Any], list[Image.Image]]:
    """Evaluate one trained Hybrid VLM version (Mode A scratch or Mode B pretrained)."""
    import torch
    from torch.utils.data import DataLoader

    from stratal.build.compile_v2 import compile_graph_v2
    from stratal.build.shapes import Shape
    from stratal.build.spec_v2 import GraphSpecV2
    from stratal.eval.multimodal_eval import _try_clip_similarity
    from stratal.eval.task_metrics import cider_d
    from stratal.train import weights
    from stratal.train.config import ModelSpec
    from stratal.train.data import to_tensor
    from stratal.train.dense_runtime import draw_caption_tile, tensor_to_pil
    from stratal.train.hybrid_train import (
        HybridImageCaptionDataset,
        draw_text_preview_tile,
        format_instruction_row,
        hybrid_forward_text,
        hybrid_forward_vision_text,
        load_hybrid_tokenizer,
        unpack_text_batch,
    )
    from stratal.train.hybrid_vlm_core import generate_hybrid_tokens, hybrid_causal_lm_loss

    meta = json.loads((weights_folder / "model.json").read_text(encoding="utf-8"))
    hybrid_mode = str(meta.get("hybrid_mode") or "scratch")
    image_size = int(meta.get("image_size") or 128)
    ctx_len = int(meta.get("ctx_len") or 128)
    blobs = BlobStore(data_dir)

    test_items: list[tuple[Path, str]] = []
    val_items: list[tuple[Path, str]] = []
    for row in sorted(vision_rows, key=lambda r: str(r.get("row_key", ""))):
        if row.get("status") != STATUS_ACCEPTED:
            continue
        sp = str(row.get("split") or "")
        sha = str(row.get("derived_sha256") or row.get("sha256") or "")
        cap = str(row.get("caption") or "").strip()
        if not sha or not cap:
            continue
        p = blobs.path_for(sha)
        if not p.is_file():
            continue
        if sp == "test":
            test_items.append((p, cap))
        elif sp == "val":
            val_items.append((p, cap))

    used_vis_split = "test" if test_items else "val"
    chosen_vis = (test_items or val_items)[:max_samples]
    tiles: list[Image.Image] = []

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
        clip_vis = (
            CLIPVisionModel.from_pretrained(
                str(clip_dir), dtype=torch.bfloat16, local_files_only=True
            )
            .to(device)
            .eval()
        )
        hidden = int(base.config.hidden_size)
        projector = nn.Sequential(
            nn.Linear(768, hidden, dtype=torch.bfloat16),
            nn.GELU(),
            nn.Linear(hidden, hidden, dtype=torch.bfloat16),
        ).to(device)
        saved = load_file(str(weights_folder / "model.safetensors"))
        proj_sd = {
            k[len("projector.") :]: v for k, v in saved.items() if k.startswith("projector.")
        }
        lora_sd = {k[len("lora.") :]: v for k, v in saved.items() if k.startswith("lora.")}
        projector.load_state_dict(proj_sd, strict=True)
        llm.load_state_dict(lora_sd, strict=False)
        projector.eval()
        llm.eval()

        eval_texts: list[str] = []
        if text_manifest is not None:
            for row in iter_rows(
                text_manifest, columns=["status", "split", "record", "text", "caption"]
            ):
                if row.get("status") != STATUS_ACCEPTED:
                    continue
                if row.get("split") in ("test", "val"):
                    t = format_instruction_row(row)
                    if t:
                        eval_texts.append(t)
        if not eval_texts:
            eval_texts = [c for _, c in chosen_vis]
        eval_texts = eval_texts[: min(max_samples, 64)]

        try:
            t_nll = 0.0
            t_toks = 0
            t_bytes = 0
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for txt in eval_texts:
                    ids = qtok(
                        txt, return_tensors="pt", truncation=True, max_length=200
                    ).input_ids.to(device)
                    lv = float(llm(input_ids=ids, labels=ids).loss.detach())
                    n_t = max(1, int(ids.shape[1]) - 1)
                    t_nll += lv * n_t
                    t_toks += n_t
                    t_bytes += max(1, len(txt.encode("utf-8")))
            mean_t_loss = t_nll / max(t_toks, 1)
            test_bpb = round(t_nll / (max(t_bytes, 1) * math.log(2.0)), 5)
            test_ppl = round(math.exp(min(mean_t_loss, 20.0)), 4)

            preds: list[str] = []
            refs: list[str] = []
            pil_imgs: list[Image.Image] = []
            samples_list: list[dict[str, str]] = []
            text_samples: list[dict[str, str]] = []
            eval_n = min(len(chosen_vis), max_caption_samples, 32)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for idx in range(eval_n):
                    ip, ref_cap = chosen_vis[idx]
                    with Image.open(ip) as raw:
                        im_pil = raw.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
                    px = to_tensor(im_pil).unsqueeze(0).to(device, dtype=torch.bfloat16)
                    ve = projector(clip_vis(pixel_values=px).last_hidden_state)
                    out_ids = llm.generate(
                        inputs_embeds=ve,
                        max_new_tokens=min(max_tokens, 32),
                        do_sample=False,
                        pad_token_id=qtok.eos_token_id,
                    )
                    p_txt = qtok.decode(out_ids[0], skip_special_tokens=True).strip()
                    preds.append(p_txt)
                    refs.append(ref_cap)
                    pil_imgs.append(im_pil)
                    if len(tiles) < 6:
                        tiles.append(draw_caption_tile(im_pil, pred_text=p_txt, ref_text=ref_cap))
                        samples_list.append({"pred": p_txt, "ref": ref_cap})
                for pt in eval_texts[:3]:
                    p_in = pt[:48]
                    ids = qtok(p_in, return_tensors="pt").input_ids.to(device)
                    out_ids = llm.generate(
                        input_ids=ids,
                        max_new_tokens=min(max_tokens, 32),
                        do_sample=False,
                        pad_token_id=qtok.eos_token_id,
                    )
                    comp = qtok.decode(out_ids[0][ids.shape[1] :], skip_special_tokens=True).strip()
                    text_samples.append({"prompt": p_in, "completion": comp})
                    if len(tiles) < 9:
                        tiles.append(draw_text_preview_tile(p_in, comp or "(empty)"))
        finally:
            del projector, clip_vis, llm, base
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        bleu_score = 0.0
        try:
            import sacrebleu

            bleu_score = (
                round(float(sacrebleu.corpus_bleu(preds, [refs]).score), 3) if preds else 0.0
            )
        except Exception:
            bleu_score = 0.0
        cider_val = round(float(cider_d(preds, [[r] for r in refs])), 5) if preds else 0.0
        clip_sim = (
            _try_clip_similarity(data_dir, pil_imgs[:64], preds[:64], device)
            if compute_clip_score
            else None
        )
        ret = compute_hybrid_retention(test_bpb, baseline_bpb)
        return {
            "hybrid_mode": "pretrained",
            "split": used_vis_split,
            "num_evaluated": eval_n,
            "parameters": int(meta.get("parameters") or 0),
            "test_text_loss": round(mean_t_loss, 5),
            "test_text_bpb": test_bpb,
            "test_text_perplexity": test_ppl,
            **ret.to_dict(),
            "bleu": bleu_score,
            "cider_d": cider_val,
            "clip_score": clip_sim,
            "samples": samples_list,
            "text_samples": text_samples,
        }, tiles

    # Mode A: From-scratch Hybrid VLM
    mspec = ModelSpec.model_validate(meta["model"])
    assert isinstance(mspec.graph, GraphSpecV2)
    tok = load_hybrid_tokenizer(weights_folder)
    vis_ds = HybridImageCaptionDataset(
        chosen_vis, tokenizer=tok, image_size=image_size, max_len=ctx_len
    )
    text_ds, sample_prompts, text_utf8_bytes, used_txt_split = _load_text_eval_items(
        text_manifest,
        data_dir,
        [c for _, c in chosen_vis],
        ctx_len=ctx_len,
        tokenizer=tok,
        max_samples=max_samples,
    )

    model = compile_graph_v2(
        mspec.graph,
        {
            "image": Shape("image", (3, image_size, image_size)),
            "caption": Shape("tokens", (ctx_len,), vocab=tok.vocab_size),
        },
    )
    weights.load_into(model, weights_folder)
    model = model.to(device).eval()

    try:
        # 1. Held-out text retention
        t_nll_sum = 0.0
        t_tokens = 0
        if len(text_ds) > 0:
            t_loader = DataLoader(text_ds, batch_size=16, shuffle=False, num_workers=0)
            with torch.no_grad():
                for batch in t_loader:
                    inp, lbl = unpack_text_batch(batch)
                    inp, lbl = inp.to(device), lbl.to(device)
                    logits = hybrid_forward_text(model, inp)
                    loss, active = hybrid_causal_lm_loss(
                        logits, lbl, prefix_len=0, ignore_index=-100
                    )
                    t_nll_sum += float(loss.detach()) * active
                    t_tokens += active
        mean_t_loss = t_nll_sum / max(t_tokens, 1)
        test_ppl = round(math.exp(min(mean_t_loss, 20.0)), 4)
        test_bpb = (
            round(t_nll_sum / (max(text_utf8_bytes, 1) * math.log(2.0)), 5) if t_tokens > 0 else 0.0
        )

        # 2. Held-out vision loss + caption generation
        v_nll_sum = 0.0
        v_tokens = 0
        if len(vis_ds) > 0:
            v_loader = DataLoader(vis_ds, batch_size=16, shuffle=False, num_workers=0)
            with torch.no_grad():
                for imgs, inp, lbl in v_loader:
                    imgs, inp, lbl = imgs.to(device), inp.to(device), lbl.to(device)
                    logits, p_len = hybrid_forward_vision_text(model, imgs, inp)
                    loss, active = hybrid_causal_lm_loss(
                        logits, lbl, prefix_len=p_len, ignore_index=-100
                    )
                    v_nll_sum += float(loss.detach()) * active
                    v_tokens += active
        mean_v_loss = v_nll_sum / max(v_tokens, 1)
        vis_ppl = round(math.exp(min(mean_v_loss, 20.0)), 4)

        eval_n = min(len(vis_ds), max_caption_samples)
        preds = []
        refs = []
        pil_imgs = []
        samples_list = []
        gen_limit = min(max_tokens, ctx_len)
        with torch.no_grad():
            for idx in range(eval_n):
                img_t, _, _ = vis_ds[idx]
                img_b = img_t.unsqueeze(0).to(device)

                def _vis_next(
                    seq: list[int], _ib: torch.Tensor = img_b, _m: Any = model
                ) -> torch.Tensor:
                    t_in = torch.tensor([seq[-ctx_len:]], dtype=torch.long, device=device)
                    lg, _ = hybrid_forward_vision_text(_m, _ib, t_in)
                    return lg[0, -1, :]

                gen_ids = generate_hybrid_tokens(
                    _vis_next, [tok.bos_id], eos_id=tok.eos_id, max_new_tokens=gen_limit
                )
                p_txt = tok.decode(gen_ids)
                r_txt = chosen_vis[idx][1]
                preds.append(p_txt)
                refs.append(r_txt)
                pil_im = tensor_to_pil(img_t)
                pil_imgs.append(pil_im)
                if len(tiles) < 6:
                    tiles.append(draw_caption_tile(pil_im, pred_text=p_txt, ref_text=r_txt))
                    samples_list.append({"pred": p_txt, "ref": r_txt})

            text_samples = []
            for p_str in sample_prompts[:3]:
                p_ids = tok.encode(p_str, max_len=min(24, ctx_len), add_bos_eos=False)
                p_ids = [i for i in p_ids if i != tok.pad_id] or [tok.bos_id]

                def _txt_next(seq: list[int], _m: Any = model) -> torch.Tensor:
                    t_in = torch.tensor([seq[-ctx_len:]], dtype=torch.long, device=device)
                    return hybrid_forward_text(_m, t_in)[0, -1, :]

                g_ids = generate_hybrid_tokens(
                    _txt_next, p_ids, eos_id=tok.eos_id, max_new_tokens=min(24, gen_limit)
                )
                comp = tok.decode(g_ids)
                text_samples.append({"prompt": p_str[:80], "completion": comp})
                if len(tiles) < 9:
                    tiles.append(draw_text_preview_tile(p_str[:34], comp or "(empty)"))

        bleu_score = 0.0
        try:
            import sacrebleu

            bleu_score = (
                round(float(sacrebleu.corpus_bleu(preds, [refs]).score), 3) if preds else 0.0
            )
        except Exception:
            bleu_score = 0.0
        cider_val = round(float(cider_d(preds, [[r] for r in refs])), 5) if preds else 0.0
    finally:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    clip_sim = (
        _try_clip_similarity(data_dir, pil_imgs[:64], preds[:64], device)
        if compute_clip_score
        else None
    )
    ret = compute_hybrid_retention(test_bpb, baseline_bpb)
    summary: dict[str, Any] = {
        "hybrid_mode": "scratch",
        "split": used_vis_split,
        "text_split": used_txt_split,
        "num_evaluated": eval_n,
        "parameters": int(meta.get("parameters") or 0),
        "test_text_loss": round(mean_t_loss, 5),
        "test_text_bpb": test_bpb,
        "test_text_perplexity": test_ppl,
        **ret.to_dict(),
        "test_vision_loss": round(mean_v_loss, 5),
        "vision_perplexity": vis_ppl,
        "bleu": bleu_score,
        "cider_d": cider_val,
        "clip_score": clip_sim,
        "samples": samples_list,
        "text_samples": text_samples,
    }
    return summary, tiles


def _find_baseline_bpb(
    session: Session,
    secondary_version_id: str | None,
    baseline_version_id: str | None,
) -> float | None:
    """Resolve baseline text BPB from explicit ``baseline_version_id`` or latest ``lm_eval``."""
    if baseline_version_id is not None:
        rep = session.scalars(
            select(EvalReport)
            .where(
                EvalReport.model_version_id == baseline_version_id,
                EvalReport.kind.in_(("lm_eval", "hybrid_eval")),
            )
            .order_by(EvalReport.created_at.desc())
            .limit(1)
        ).first()
        if rep is not None:
            val = (rep.report or {}).get("bpb") or (rep.report or {}).get("test_text_bpb")
            if isinstance(val, (int, float)):
                return float(val)
    if secondary_version_id is not None:
        rep = session.scalars(
            select(EvalReport)
            .where(EvalReport.version_id == secondary_version_id, EvalReport.kind == "lm_eval")
            .order_by(EvalReport.created_at.desc())
            .limit(1)
        ).first()
        if rep is not None:
            val = (rep.report or {}).get("bpb")
            if isinstance(val, (int, float)):
                return float(val)
    return None


def run_hybrid_eval(run: StageRun) -> StageResult:
    """Execute ``hybrid_eval`` and save ``EvalReport(kind='hybrid_eval')`` (EVAL-1.10)."""
    import torch

    from stratal.runtime.stages import StageResult

    started = time.monotonic()
    config = HybridEvalConfig.model_validate(run.config)
    ctx = run.ctx

    with Session(run.engine) as session:
        ver = session.get(ModelVersion, config.model_version_id)
        if ver is None or ver.weights_status != "present" or not ver.weights_path:
            raise StratalError(f"Model version {config.model_version_id} has no weights on disk.")
        split_id = ver.dataset_version_id
        if not split_id:
            raise StratalError(f"Model version {config.model_version_id} has no dataset split.")
        vision_rows = list(registry.load_version(session, run.data_dir, split_id))
        primary_folder = run.data_dir / str(ver.weights_path)
        meta = json.loads((primary_folder / "model.json").read_text(encoding="utf-8"))
        sec_ver_id = meta.get("secondary_dataset_version") or (ver.config or {}).get(
            "secondary_dataset_version"
        )
        text_manifest: Path | None = None
        if isinstance(sec_ver_id, str) and sec_ver_id:
            _, text_manifest = registry.manifest_for(session, run.data_dir, sec_ver_id)
        baseline_bpb = _find_baseline_bpb(
            session,
            str(sec_ver_id) if isinstance(sec_ver_id, str) else None,
            config.baseline_version_id,
        )
        other_folders: list[tuple[str, Path]] = []
        for oid in config.others:
            if oid == config.model_version_id:
                continue
            ov = session.get(ModelVersion, oid)
            if ov is not None and ov.weights_status == "present" and ov.weights_path:
                other_folders.append((oid, run.data_dir / str(ov.weights_path)))

    device = "cuda" if torch.cuda.is_available() else "cpu"

    def _work() -> tuple[dict[str, Any], list[dict[str, Any]], list[Image.Image]]:
        primary, tiles = evaluate_one_hybrid(
            primary_folder,
            vision_rows,
            text_manifest,
            run.data_dir,
            baseline_bpb=baseline_bpb,
            max_tokens=config.max_tokens,
            max_caption_samples=config.max_caption_samples,
            max_samples=config.max_samples,
            compute_clip_score=config.compute_clip_score,
            device=device,
        )
        comparisons: list[dict[str, Any]] = [
            {"model_version_id": config.model_version_id, **primary}
        ]
        for oid, ofolder in other_folders:
            osumm, _ = evaluate_one_hybrid(
                ofolder,
                vision_rows,
                text_manifest,
                run.data_dir,
                baseline_bpb=baseline_bpb,
                max_tokens=config.max_tokens,
                max_caption_samples=config.max_caption_samples,
                max_samples=config.max_samples,
                compute_clip_score=config.compute_clip_score,
                device=device,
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
        "secondary_dataset_version": sec_ver_id,
        **primary,
        "comparison": comparisons,
        "seconds": round(time.monotonic() - started, 1),
    }

    with Session(run.engine) as session, session.begin():
        row = EvalReport(
            version_id=split_id,
            kind="hybrid_eval",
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
        message=(
            f"Hybrid VLM evaluation report #{report_id} complete "
            f"(text BPB {primary['test_text_bpb']:.3f}, {primary['forgetting_status']})"
        ),
        metrics={"report_id": report_id},
    )
    return StageResult(metrics={"report_id": report_id})
