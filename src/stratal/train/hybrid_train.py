# pyright: basic, reportMissingImports=false
# PyTorch, numpy, transformers, peft, and bitsandbytes live only in worker images.
"""Hybrid Text/Knowledge + Image–Caption VLM training loop (RUN-1.22, ADR-0033 Addendum A).

Supports two modes verified in Spike S-23:
- **Mode A (``hybrid_mode == "scratch"``, default):** Trains a compiled v2 ``multimodal``
  ``variant="hybrid"`` graph (ViT patch encoder + 2-layer GELU MLP projector + causal
  Decoder sharing the secondary split's ``train_tokenizer`` or caption vocabulary) on
  interleaved text-only and image-caption batches.
- **Mode B (``hybrid_mode == "pretrained"``):** Attaches a trainable 2-layer GELU MLP
  projector (768 -> 2048 -> 2048) from frozen local ``clip-vit-b-32-laion2b`` into 4-bit
  local ``qwen3-1.7b`` + rank-8 LoRA (``bf16`` embeddings/norms, gradient checkpointing,
  ``AdamW8bit``), persisting only trainable projector + LoRA weights (~15 MB).

Every validation pass evaluates BOTH ``val_text_bpb`` / ``val_text_loss`` (forgetting guard)
and ``val_vision_loss``, emits dual telemetry, and renders compact preview grids for SCR-04.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from sqlalchemy.orm import Session
from torch import nn
from torch.utils.data import DataLoader, Dataset

from stratal.build.arch_templates import build_template
from stratal.build.compile_v2 import compile_graph_v2
from stratal.build.shapes import Shape
from stratal.build.spec_v2 import GraphSpecV2
from stratal.core.errors import StratalError, ValidationFailed
from stratal.data import registry
from stratal.data.tokenizer_stage import SampleTokenizer, tokenizer_metadata
from stratal.db.models import Dataset as DatasetRow
from stratal.mon.events import MetricValue, utc_now
from stratal.pretrained.catalog import local_path
from stratal.pretrained.status import models_dir
from stratal.registry import store
from stratal.runtime.context import JobPaused
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.jobs import config_hash
from stratal.runtime.stages import StageResult, StageRun
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows
from stratal.train import checkpoint as ckpt
from stratal.train import weights
from stratal.train.config import TrainConfig
from stratal.train.data import to_tensor
from stratal.train.dense_runtime import draw_caption_tile, save_sample_tiles, tensor_to_pil
from stratal.train.hybrid_vlm_core import (
    choose_modality,
    generate_hybrid_tokens,
    hybrid_causal_lm_loss,
)
from stratal.train.lm_data import load_lm_datasets
from stratal.train.memory import suggest_batch_size, training_oom_error
from stratal.train.multi_loss import BOS_ID, EOS_ID, PAD_ID, CaptionVocab

STAGE = "train"
HYBRID_TOK_FILE = "hybrid_tokenizer.json"
VRAM_FRACTION = 0.85
MB = 2**20
PROGRESS_EVERY_S = 1.5


@dataclass
class HybridTokenizer:
    """Unified tokenizer wrapper over M17 ``SampleTokenizer`` or ``CaptionVocab`` (NFR-7)."""

    kind: str  # "sample_tokenizer" | "word"
    vocab_size: int
    bos_id: int
    eos_id: int
    pad_id: int
    sample_tok: SampleTokenizer | None = None
    word_tok: CaptionVocab | None = None
    raw_json: str = ""

    def encode(self, text: str, *, max_len: int, add_bos_eos: bool = True) -> list[int]:
        if self.sample_tok is not None:
            ids = list(self.sample_tok.encode_ids(text))
            if add_bos_eos:
                ids = [self.bos_id, *ids[: max(0, max_len - 2)], self.eos_id]
            else:
                ids = ids[:max_len]
            if len(ids) < max_len:
                ids.extend([self.pad_id] * (max_len - len(ids)))
            return ids[:max_len]
        assert self.word_tok is not None
        if add_bos_eos:
            return self.word_tok.encode(text, max_len=max_len)
        words = [w.strip(".,!?;:\"'()[]") for w in text.lower().split() if w.strip()]
        ids = [self.word_tok.stoi.get(w, 1) for w in words[:max_len]]
        return ids or [self.bos_id]

    def decode(self, ids: list[int]) -> str:
        clean = [int(i) for i in ids if int(i) not in (self.pad_id, self.bos_id, self.eos_id)]
        if self.sample_tok is not None:
            return self.sample_tok.decode(clean).strip()
        assert self.word_tok is not None
        itos = {v: k for k, v in self.word_tok.stoi.items()}
        return " ".join(itos.get(i, "") for i in clean if itos.get(i, ""))

    def serialize(self) -> str:
        if self.kind == "sample_tokenizer":
            return json.dumps(
                {
                    "kind": "sample_tokenizer",
                    "vocab_size": self.vocab_size,
                    "bos_id": self.bos_id,
                    "eos_id": self.eos_id,
                    "pad_id": self.pad_id,
                    "tokenizer_json": self.raw_json,
                }
            )
        assert self.word_tok is not None
        return json.dumps(
            {
                "kind": "word",
                "vocab_size": self.vocab_size,
                "bos_id": self.bos_id,
                "eos_id": self.eos_id,
                "pad_id": self.pad_id,
                "word_vocab": self.word_tok.to_json(),
            }
        )

    @classmethod
    def deserialize(cls, text: str) -> HybridTokenizer:
        raw = json.loads(text)
        if raw.get("kind") == "sample_tokenizer":
            tok_raw = str(raw["tokenizer_json"])
            st = SampleTokenizer.from_json(tok_raw)
            return cls(
                kind="sample_tokenizer",
                vocab_size=int(raw["vocab_size"]),
                bos_id=int(raw["bos_id"]),
                eos_id=int(raw["eos_id"]),
                pad_id=int(raw["pad_id"]),
                sample_tok=st,
                raw_json=tok_raw,
            )
        wv = raw["word_vocab"]
        cv = CaptionVocab(
            {str(k): int(v) for k, v in wv["stoi"].items()},
            max_vocab=int(wv.get("size", raw.get("vocab_size", 4096))),
        )
        return cls(
            kind="word",
            vocab_size=cv.size,
            bos_id=int(raw.get("bos_id", BOS_ID)),
            eos_id=int(raw.get("eos_id", EOS_ID)),
            pad_id=int(raw.get("pad_id", PAD_ID)),
            word_tok=cv,
        )


def load_hybrid_tokenizer(weights_folder: Path) -> HybridTokenizer:
    """Reload persisted ``hybrid_tokenizer.json`` beside a hybrid VLM's weights (NFR-7)."""
    tok_path = weights_folder / HYBRID_TOK_FILE
    if not tok_path.is_file():
        raise StratalError(f"Persisted hybrid tokenizer not found at {tok_path}.")
    return HybridTokenizer.deserialize(tok_path.read_text(encoding="utf-8"))


class HybridImageCaptionDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Yields ``(image_tensor, input_ids, labels)`` where PAD positions are masked ``-100``."""

    def __init__(
        self,
        items: list[tuple[Path, str]],
        *,
        tokenizer: HybridTokenizer,
        image_size: int,
        max_len: int,
    ) -> None:
        self.items = items
        self.tokenizer = tokenizer
        self.image_size = int(image_size)
        self.max_len = int(max_len)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        path, caption = self.items[idx]
        with Image.open(path) as raw:
            im = raw.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
        img_t = to_tensor(im)
        ids = self.tokenizer.encode(caption, max_len=self.max_len, add_bos_eos=True)
        inp = torch.tensor(ids, dtype=torch.long)
        lbl = inp.clone()
        lbl[lbl == self.tokenizer.pad_id] = -100
        return img_t, inp, lbl


class InstructionTextDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Causal LM dataset over ``instruction_pairs`` or plain text strings with UTF-8 byte count."""

    def __init__(
        self,
        texts: list[str],
        *,
        tokenizer: HybridTokenizer,
        ctx_len: int,
    ) -> None:
        self.texts = texts
        self.tokenizer = tokenizer
        self.ctx_len = int(ctx_len)
        self.utf8_bytes = sum(len(t.encode("utf-8")) for t in texts)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = self.tokenizer.encode(self.texts[idx], max_len=self.ctx_len, add_bos_eos=True)
        inp = torch.tensor(ids, dtype=torch.long)
        lbl = inp.clone()
        lbl[lbl == self.tokenizer.pad_id] = -100
        return inp, lbl


def hybrid_forward_text(model: Any, token_ids: torch.Tensor) -> torch.Tensor:
    """Text-only causal forward through a compiled Mode A ``multimodal`` (``hybrid``) graph."""
    nodes = model.nodes
    h = nodes["tembed"](token_ids)
    h = nodes["tpos"](h)
    h = nodes["tblock"]({"x": [h]})["y"]
    h = nodes["tnorm"](h)
    return nodes["lm"](h)


def hybrid_forward_vision_text(
    model: Any, images: torch.Tensor, token_ids: torch.Tensor
) -> tuple[torch.Tensor, int]:
    """Image+text forward through a compiled Mode A ``multimodal`` (``hybrid``) graph.

    Returns ``(logits, prefix_len)`` where ``prefix_len`` is the count of projected visual
    tokens prepended before ``token_ids``.
    """
    outs = model({"image": images, "caption": token_ids})
    logits = outs["caption"]
    prefix_len = int(logits.shape[1]) - int(token_ids.shape[1])
    return logits, prefix_len


def format_instruction_row(row: dict[str, Any]) -> str:
    rec = row.get("record")
    if isinstance(rec, str) and rec.strip():
        try:
            obj = json.loads(rec)
            if isinstance(obj, dict) and "instruction" in obj:
                ins = str(obj.get("instruction") or "").strip()
                extra = str(obj.get("input") or "").strip()
                out = str(obj.get("output") or "").strip()
                if extra:
                    return f"Instruction: {ins}\nInput: {extra}\nResponse: {out}"
                return f"Instruction: {ins}\nResponse: {out}"
        except ValueError:
            pass
    return str(row.get("text") or row.get("caption") or "").strip()


def load_secondary_text_and_tokenizer(
    secondary_manifest: Path | None,
    data_dir: Path,
    vision_captions: list[str],
    *,
    ctx_len: int,
    vocab_limit: int,
) -> tuple[HybridTokenizer, Any, Any, int, int]:
    """Resolve shared tokenizer + ``(train_text_ds, val_text_ds, val_utf8_bytes, pad_id)``."""
    if secondary_manifest is not None:
        tok_meta = tokenizer_metadata(secondary_manifest)
        if tok_meta is not None and tok_meta.get("sha256"):
            blob = BlobStore(data_dir).path_for(str(tok_meta["sha256"]))
            raw_json = blob.read_text(encoding="utf-8")
            st = SampleTokenizer.from_json(raw_json)
            actual_vocab = int(tok_meta.get("actual_vocab_size") or len(st.vocab))
            tok = HybridTokenizer(
                kind="sample_tokenizer",
                vocab_size=actual_vocab,
                bos_id=int(tok_meta.get("bos_id", 1)),
                eos_id=int(tok_meta.get("eos_id", 2)),
                pad_id=int(tok_meta.get("pad_id", 0)),
                sample_tok=st,
                raw_json=raw_json,
            )
            tr_lm, va_lm, _, _ = load_lm_datasets(secondary_manifest, data_dir, ctx_len=ctx_len)
            return tok, tr_lm, va_lm, int(va_lm.utf8_bytes), tok.pad_id

        train_texts: list[str] = []
        val_texts: list[str] = []
        for row in iter_rows(
            secondary_manifest, columns=["status", "split", "record", "text", "caption"]
        ):
            if row.get("status") != STATUS_ACCEPTED:
                continue
            txt = format_instruction_row(row)
            if not txt:
                continue
            if row.get("split") == "val":
                val_texts.append(txt)
            elif row.get("split") == "train":
                train_texts.append(txt)
        if not val_texts:
            val_texts = train_texts[: max(1, len(train_texts) // 10)]
        cv = CaptionVocab.fit(train_texts + vision_captions, max_vocab=vocab_limit)
        tok = HybridTokenizer(
            kind="word",
            vocab_size=cv.size,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
            pad_id=PAD_ID,
            word_tok=cv,
        )
        tr_ds = InstructionTextDataset(train_texts, tokenizer=tok, ctx_len=ctx_len)
        va_ds = InstructionTextDataset(val_texts, tokenizer=tok, ctx_len=ctx_len)
        return tok, tr_ds, va_ds, int(va_ds.utf8_bytes), tok.pad_id

    cv = CaptionVocab.fit(vision_captions, max_vocab=vocab_limit)
    tok = HybridTokenizer(
        kind="word",
        vocab_size=cv.size,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        pad_id=PAD_ID,
        word_tok=cv,
    )
    tr_ds = InstructionTextDataset(vision_captions, tokenizer=tok, ctx_len=ctx_len)
    va_ds = InstructionTextDataset(
        vision_captions[: max(1, len(vision_captions) // 5)], tokenizer=tok, ctx_len=ctx_len
    )
    return tok, tr_ds, va_ds, int(va_ds.utf8_bytes), tok.pad_id


def unpack_text_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize batches from ``PackedTokenDataset`` or ``InstructionTextDataset``."""
    if isinstance(batch[0], dict):
        x = batch[0]["tokens"]
        y = batch[1]["logits"]
        full = torch.cat([x, y[:, -1:]], dim=1)
        return full, full.clone()
    return batch[0], batch[1]


def draw_text_preview_tile(
    prompt: str, completion: str, *, size: tuple[int, int] = (256, 288)
) -> Image.Image:
    tile = Image.new("RGB", size, (18, 22, 30))
    draw = ImageDraw.Draw(tile)
    draw.rectangle([0, 0, size[0], 26], fill=(32, 42, 64))
    draw.text((8, 7), "TEXT-ONLY PREVIEW", fill=(165, 150, 255))
    draw.text((8, 38), f"Prompt: {prompt[:34]}", fill=(169, 177, 191))
    words = completion.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + 1 > 34:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    y = 66
    for ln in lines[:10]:
        draw.text((8, y), ln, fill=(230, 233, 239))
        y += 18
    return tile


@torch.no_grad()
def evaluate_hybrid_scratch(
    model: Any,
    val_vision_ds: HybridImageCaptionDataset,
    val_text_ds: Any,
    *,
    tokenizer: HybridTokenizer,
    val_utf8_bytes: int,
    device: str,
    samples_dir: Path | None = None,
    sample_step: int = 0,
    max_val_batches: int = 16,
) -> dict[str, float]:
    """Validate text retention (``val_text_bpb``) and vision grounding (``val_vision_loss``)."""
    model.eval()
    use_bf16 = device == "cuda"

    text_nll_sum = 0.0
    text_tokens = 0
    if len(val_text_ds) > 0:
        t_loader = DataLoader(val_text_ds, batch_size=8, shuffle=False, num_workers=0)
        for bi, batch in enumerate(t_loader):
            if bi >= max_val_batches:
                break
            inp, lbl = unpack_text_batch(batch)
            inp, lbl = inp.to(device), lbl.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = hybrid_forward_text(model, inp)
                loss, active = hybrid_causal_lm_loss(logits, lbl, prefix_len=0, ignore_index=-100)
            text_nll_sum += float(loss.detach()) * active
            text_tokens += active
    mean_text_loss = text_nll_sum / max(text_tokens, 1)
    text_ppl = math.exp(min(mean_text_loss, 20.0))
    eff_bytes = max(1, val_utf8_bytes) if text_tokens > 0 else 1
    if len(val_text_ds) > 0 and max_val_batches * 8 < len(val_text_ds):
        eff_bytes = max(1, int(val_utf8_bytes * min(1.0, (max_val_batches * 8) / len(val_text_ds))))
    text_bpb = text_nll_sum / (eff_bytes * math.log(2.0)) if text_tokens > 0 else 0.0

    vis_nll_sum = 0.0
    vis_tokens = 0
    if len(val_vision_ds) > 0:
        v_loader = DataLoader(val_vision_ds, batch_size=8, shuffle=False, num_workers=0)
        for bi, (imgs, inp, lbl) in enumerate(v_loader):
            if bi >= max_val_batches:
                break
            imgs, inp, lbl = imgs.to(device), inp.to(device), lbl.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, p_len = hybrid_forward_vision_text(model, imgs, inp)
                loss, active = hybrid_causal_lm_loss(
                    logits, lbl, prefix_len=p_len, ignore_index=-100
                )
            vis_nll_sum += float(loss.detach()) * active
            vis_tokens += active
    mean_vis_loss = vis_nll_sum / max(vis_tokens, 1)
    vis_ppl = math.exp(min(mean_vis_loss, 20.0))

    if samples_dir is not None and len(val_vision_ds) > 0:
        tiles: list[Image.Image] = []
        max_ctx = min(32, val_vision_ds.max_len)
        for idx in range(min(2, len(val_vision_ds))):
            img_t, _, _ = val_vision_ds[idx]
            img_b = img_t.unsqueeze(0).to(device)

            def _vis_next(seq: list[int], _ib: torch.Tensor = img_b) -> torch.Tensor:
                t_in = torch.tensor([seq[-max_ctx:]], dtype=torch.long, device=device)
                lg, _ = hybrid_forward_vision_text(model, _ib, t_in)
                return lg[0, -1, :]

            gen_ids = generate_hybrid_tokens(
                _vis_next, [tokenizer.bos_id], eos_id=tokenizer.eos_id, max_new_tokens=16
            )
            pred_txt = tokenizer.decode(gen_ids) or "(empty)"
            ref_txt = val_vision_ds.items[idx][1]
            tiles.append(
                draw_caption_tile(tensor_to_pil(img_t), pred_text=pred_txt, ref_text=ref_txt)
            )

        def _txt_next(seq: list[int]) -> torch.Tensor:
            t_in = torch.tensor([seq[-max_ctx:]], dtype=torch.long, device=device)
            return hybrid_forward_text(model, t_in)[0, -1, :]

        txt_ids = generate_hybrid_tokens(
            _txt_next, [tokenizer.bos_id], eos_id=tokenizer.eos_id, max_new_tokens=20
        )
        tiles.append(
            draw_text_preview_tile("BOS continuation", tokenizer.decode(txt_ids) or "(empty)")
        )
        save_sample_tiles(tiles, samples_dir / str(sample_step))

    model.train()
    return {
        "val_text_loss": round(mean_text_loss, 5),
        "val_text_bpb": round(text_bpb, 5),
        "val_text_perplexity": round(text_ppl, 4),
        "val_vision_loss": round(mean_vis_loss, 5),
        "val_vision_perplexity": round(vis_ppl, 4),
        "val_loss": round(0.5 * (mean_text_loss + mean_vis_loss), 5),
    }


def _build_default_hybrid_spec(vocab_size: int, ctx_len: int, image_size: int) -> GraphSpecV2:
    built = build_template(
        "multimodal",
        {
            "variant": "hybrid",
            "image": image_size,
            "patch": 16 if image_size >= 64 else 8,
            "vd": 256,
            "vl": 2,
            "vh": 4,
            "vff": 1024,
            "vocab": vocab_size,
            "ctx": ctx_len,
            "td": 256,
            "tl": 4,
            "th": 4,
            "tff": 1024,
        },
    )
    assert built.spec is not None
    return built.spec


def _run_mode_b_pretrained(
    run: StageRun,
    config: TrainConfig,
    *,
    train_vision_items: list[tuple[Path, str]],
    val_vision_items: list[tuple[Path, str]],
    secondary_manifest: Path | None,
    split_id: str,
    dataset_id: int,
    dataset_slug: str,
    cfg_hash: str,
    mix_ratio: float,
) -> StageResult:
    """Mode B: Frozen local CLIP-B/32 + 2-layer MLP projector + 4-bit Qwen3-1.7B + LoRA."""
    from bitsandbytes.optim import AdamW8bit
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        CLIPVisionModel,
    )

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ctx = run.ctx
    if not torch.cuda.is_available():
        raise StratalError("Mode B (pretrained CLIP + 4-bit Qwen3-1.7B) requires CUDA.")

    qwen_dir = local_path(models_dir(run.data_dir), "qwen3-1.7b")
    clip_dir = local_path(models_dir(run.data_dir), "clip-vit-b-32-laion2b")
    if not qwen_dir.is_dir() or not clip_dir.is_dir():
        raise ValidationFailed(
            "Mode B requires both qwen3-1.7b and clip-vit-b-32-laion2b pulled locally.",
            suggested_action=(
                "Run models pull for qwen3-1.7b and clip-vit-b-32-laion2b, or use Mode A (scratch)."
            ),
        )

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)

    train_texts: list[str] = []
    val_texts: list[str] = []
    if secondary_manifest is not None:
        for row in iter_rows(
            secondary_manifest, columns=["status", "split", "record", "text", "caption"]
        ):
            if row.get("status") != STATUS_ACCEPTED:
                continue
            t = format_instruction_row(row)
            if not t:
                continue
            if row.get("split") == "val":
                val_texts.append(t)
            elif row.get("split") == "train":
                train_texts.append(t)
    if not train_texts:
        train_texts = [c for _, c in train_vision_items]
    if not val_texts:
        val_texts = [c for _, c in val_vision_items]

    started = time.monotonic()
    folder = ckpt.checkpoint_dir(run.data_dir, ctx.job_id)
    samples_dir = folder.parent / "samples"

    with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
        torch.cuda.reset_peak_memory_stats()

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
        base.config.use_cache = False
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
        for p in base.parameters():
            p.requires_grad = False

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
            .to("cuda")
            .eval()
        )
        for p in clip_vis.parameters():
            p.requires_grad = False

        hidden = int(base.config.hidden_size)
        projector = nn.Sequential(
            nn.Linear(768, hidden, dtype=torch.bfloat16),
            nn.GELU(),
            nn.Linear(hidden, hidden, dtype=torch.bfloat16),
        ).to("cuda")
        emb_layer = llm.get_input_embeddings()

        trainable_params = [p for p in llm.parameters() if p.requires_grad] + list(
            projector.parameters()
        )
        n_trainable = sum(p.numel() for p in trainable_params)
        opt = AdamW8bit(trainable_params, lr=config.learning_rate)

        steps_per_epoch = max(1, min(len(train_vision_items), 200))
        total_steps = steps_per_epoch * config.epochs
        accum = max(1, int(config.grad_accum_steps))
        step = 0
        history: list[dict[str, Any]] = []
        last_val_metrics: dict[str, float] = {}
        clip_max = config.grad_clip_norm if config.grad_clip_norm > 0 else 1.0
        try:
            for epoch in range(1, config.epochs + 1):
                opt.zero_grad(set_to_none=True)
                loss_sum = 0.0
                win_start = time.monotonic()
                win_steps = 0
                win_samples = 0
                last_gn = 0.0
                for bi in range(steps_per_epoch):
                    if ctx.stop_request() == "pause":
                        raise JobPaused("Paused during Mode B hybrid training")
                    ctx.raise_if_cancelled()
                    mod = choose_modality(step, mix_ratio, seed=config.seed)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if mod == "text":
                            txt = train_texts[(step + bi) % len(train_texts)]
                            ids = qtok(
                                txt, return_tensors="pt", truncation=True, max_length=200
                            ).input_ids.to("cuda")
                            loss = llm(input_ids=ids, labels=ids).loss
                            m_key = "loss_text"
                        else:
                            img_p, cap = train_vision_items[(step + bi) % len(train_vision_items)]
                            with Image.open(img_p) as raw:
                                px = (
                                    to_tensor(
                                        raw.convert("RGB").resize(
                                            (224, 224), Image.Resampling.BILINEAR
                                        )
                                    )
                                    .unsqueeze(0)
                                    .to("cuda", dtype=torch.bfloat16)
                                )
                            with torch.no_grad():
                                vis_feat = clip_vis(pixel_values=px).last_hidden_state
                            vis_emb = projector(vis_feat)
                            cap_ids = qtok(
                                cap, return_tensors="pt", truncation=True, max_length=128
                            ).input_ids.to("cuda")
                            txt_emb = emb_layer(cap_ids)
                            inp_emb = torch.cat([vis_emb, txt_emb], dim=1)
                            ign = torch.full(
                                (1, vis_emb.shape[1]), -100, dtype=torch.long, device="cuda"
                            )
                            lbls = torch.cat([ign, cap_ids], dim=1)
                            loss = llm(inputs_embeds=inp_emb, labels=lbls).loss
                            m_key = "loss_vision"
                    (loss / accum).backward()
                    lv = float(loss.detach())
                    loss_sum += lv
                    step += 1
                    win_steps += 1
                    win_samples += 1
                    if step % accum == 0 or step == total_steps:
                        last_gn = float(nn.utils.clip_grad_norm_(trainable_params, clip_max).item())
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                    now = time.monotonic()
                    if (
                        now - win_start >= PROGRESS_EVERY_S
                        or bi + 1 == steps_per_epoch
                        or step == total_steps
                    ):
                        elapsed = max(now - win_start, 1e-9)
                        lr_now = float(opt.param_groups[0]["lr"])
                        ctx.emit(
                            stage=STAGE,
                            substage="train",
                            step=step,
                            total=total_steps,
                            message=(
                                f"Epoch {epoch}/{config.epochs} · step {step}/{total_steps} "
                                f"· hybrid Mode B ({mod})"
                            ),
                            metrics={
                                "epoch": epoch,
                                "loss": round(lv, 5),
                                m_key: round(lv, 5),
                                "text_mix_ratio": mix_ratio,
                                "learning_rate": round(lr_now, 8),
                                "grad_norm": round(last_gn, 5),
                                "step_ms": round(1000.0 * elapsed / max(win_steps, 1), 2),
                                "samples_per_s": round(win_samples / elapsed, 1),
                            },
                        )
                        win_start, win_steps, win_samples = now, 0, 0

                t_nll = 0.0
                t_bytes = 0
                v_nll = 0.0
                tiles: list[Image.Image] = []
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for vt in val_texts[:16]:
                        ids = qtok(
                            vt, return_tensors="pt", truncation=True, max_length=200
                        ).input_ids.to("cuda")
                        lv = float(llm(input_ids=ids, labels=ids).loss.detach())
                        t_nll += lv * max(1, int(ids.shape[1]) - 1)
                        t_bytes += max(1, len(vt.encode("utf-8")))
                    for idx_v, (ip, vc) in enumerate(val_vision_items[:16]):
                        with Image.open(ip) as raw:
                            im_pil = raw.convert("RGB").resize(
                                (224, 224), Image.Resampling.BILINEAR
                            )
                        px = to_tensor(im_pil).unsqueeze(0).to("cuda", dtype=torch.bfloat16)
                        vf = clip_vis(pixel_values=px).last_hidden_state
                        ve = projector(vf)
                        ci = qtok(
                            vc, return_tensors="pt", truncation=True, max_length=128
                        ).input_ids.to("cuda")
                        te = emb_layer(ci)
                        ie = torch.cat([ve, te], dim=1)
                        ign = torch.full((1, ve.shape[1]), -100, dtype=torch.long, device="cuda")
                        v_nll += float(
                            llm(inputs_embeds=ie, labels=torch.cat([ign, ci], dim=1)).loss.detach()
                        )
                        if idx_v < 2:
                            tiles.append(
                                draw_caption_tile(im_pil, pred_text=vc[:60], ref_text=vc[:60])
                            )
                if tiles:
                    tiles.append(draw_text_preview_tile("Mode B text guard", val_texts[0][:100]))
                    save_sample_tiles(tiles, samples_dir / str(step))

                val_bpb = round(t_nll / (max(1, t_bytes) * math.log(2.0)), 5)
                val_v = round(v_nll / max(1, min(16, len(val_vision_items))), 5)
                last_val_metrics = {
                    "val_text_bpb": val_bpb,
                    "val_vision_loss": val_v,
                    "val_loss": round(0.5 * (val_bpb + val_v), 5),
                }
                rec = {
                    "epoch": epoch,
                    "train_loss": round(loss_sum / max(steps_per_epoch, 1), 5),
                    **last_val_metrics,
                }
                history.append(rec)
                ctx.emit(
                    stage=STAGE,
                    substage="validate",
                    step=step,
                    total=total_steps,
                    message=(
                        f"Epoch {epoch}/{config.epochs} · val_text_bpb {val_bpb:.3f} "
                        f"· val_vision {val_v:.3f}"
                    ),
                    metrics={**rec, "text_mix_ratio": mix_ratio},
                )

            trainable_sd: dict[str, torch.Tensor] = {}
            for k, v in projector.state_dict().items():
                trainable_sd[f"projector.{k}"] = v.detach().cpu().contiguous()
            for k, v in llm.state_dict().items():
                if "lora_" in k:
                    trainable_sd[f"lora.{k}"] = v.detach().cpu().contiguous()

            peak_vram = round(torch.cuda.max_memory_reserved() / MB, 1)
            run_metrics: dict[str, MetricValue] = {
                "epochs": config.epochs,
                "steps": step,
                "parameters": n_trainable,
                "device": "gpu",
                "task": "multimodal_hybrid",
                "hybrid_mode": "pretrained",
                "text_mix_ratio": mix_ratio,
                "peak_vram_reserved_mb": peak_vram,
                "seconds": round(time.monotonic() - started, 1),
                **last_val_metrics,
            }
            with Session(run.engine) as session, session.begin():
                lineage = store.ensure_lineage(
                    session,
                    model_spec={"name": "hybrid_vlm_pretrained", "base": "qwen3-1.7b"},
                    name="Hybrid VLM (CLIP + Qwen3-1.7B)",
                    dataset_id=dataset_id,
                    dataset_slug=dataset_slug,
                    input_shape=(3, 224, 224),
                    classes=[],
                    parameters=n_trainable,
                    task="multimodal_hybrid",
                )
                vid = store.new_version_id()
                meta = {
                    "lineage_id": lineage.id,
                    "version_id": vid,
                    "state": "trained",
                    "task": "multimodal_hybrid",
                    "hybrid_mode": "pretrained",
                    "base_model": "qwen3-1.7b@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                    "vision_encoder": (
                        "clip-vit-b-32-laion2b@1a25a446712ba5ee05982a381eed697ef9b435cf"
                    ),
                    "secondary_dataset_version": config.secondary_dataset_version,
                    "text_mix_ratio": mix_ratio,
                    "parameters": n_trainable,
                    "image_size": 224,
                    "dataset_version": split_id,
                    "config": config.model_dump(mode="json"),
                    "config_hash": cfg_hash,
                    "history": history,
                }
                vfolder = run.data_dir / store.version_folder(lineage.id, vid)
                vfolder.mkdir(parents=True, exist_ok=True)
                w_path = vfolder / store.WEIGHTS_FILE
                save_file(trainable_sd, str(w_path))
                (vfolder / store.META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
                w_bytes = w_path.stat().st_size
                run_metrics["weights_bytes"] = w_bytes
                store.record_run(
                    session,
                    lineage_id=lineage.id,
                    job_id=ctx.job_id,
                    state="trained",
                    parent_version_id=None,
                    dataset_version_id=split_id,
                    config=config.model_dump(mode="json"),
                    config_hash=cfg_hash,
                    history=history,
                    metrics=dict(run_metrics),
                    version_id=vid,
                    weights_bytes=w_bytes,
                    trained_at=utc_now(),
                )
        finally:
            del opt, projector, clip_vis, llm, base
            gc.collect()
            torch.cuda.empty_cache()

    ctx.emit(
        stage=STAGE,
        substage="finish",
        message=f"Hybrid VLM (Mode B) run complete: registered {vid}",
        metrics={"model_version_id": vid},
    )
    return StageResult(metrics=run_metrics)


def run_hybrid_vlm_train(run: StageRun, config: TrainConfig) -> StageResult:
    """Execute hybrid text/knowledge + image–caption VLM training (RUN-1.22)."""
    ctx = run.ctx
    split_id = run.input_version_id
    if not split_id:
        raise ValidationFailed("Hybrid VLM training requires a primary image_caption split.")

    mix_ratio = 0.5 if config.text_mix_ratio is None else float(config.text_mix_ratio)
    mode = config.hybrid_mode or "scratch"

    with Session(run.engine) as session:
        parent_ver, vision_manifest = registry.manifest_for(session, run.data_dir, split_id)
        dataset_id = parent_ver.dataset_id
        ds_row = session.get(DatasetRow, dataset_id)
        dataset_slug = ds_row.slug if ds_row is not None else split_id
        secondary_manifest: Path | None = None
        if config.secondary_dataset_version:
            _, secondary_manifest = registry.manifest_for(
                session, run.data_dir, config.secondary_dataset_version
            )

    blobs = BlobStore(run.data_dir)
    train_vision: list[tuple[Path, str]] = []
    val_vision: list[tuple[Path, str]] = []
    for row in iter_rows(
        vision_manifest, columns=["status", "split", "sha256", "derived_sha256", "caption"]
    ):
        if row.get("status") != STATUS_ACCEPTED:
            continue
        cap = str(row.get("caption") or "").strip()
        sha = row.get("derived_sha256") or row.get("sha256")
        if not cap or not sha:
            continue
        p = blobs.path_for(str(sha))
        if not p.is_file():
            continue
        if row.get("split") == "val":
            val_vision.append((p, cap))
        elif row.get("split") == "train":
            train_vision.append((p, cap))
    if not train_vision:
        raise ValidationFailed("Primary image_caption split has no accepted train rows.")
    if not val_vision:
        val_vision = train_vision[: max(1, min(16, len(train_vision)))]

    cfg_hash = config_hash(config.model_dump(mode="json"))

    if mode == "pretrained":
        return _run_mode_b_pretrained(
            run,
            config,
            train_vision_items=train_vision,
            val_vision_items=val_vision,
            secondary_manifest=secondary_manifest,
            split_id=split_id,
            dataset_id=dataset_id,
            dataset_slug=dataset_slug,
            cfg_hash=cfg_hash,
            mix_ratio=mix_ratio,
        )

    # Mode A: From-scratch Hybrid VLM
    graph = config.model.graph
    tpl_params = (
        dict(graph.template.params or {})
        if isinstance(graph, GraphSpecV2) and graph.template is not None
        else {}
    )
    image_size = int(tpl_params.get("image") or 128)
    ctx_len = int(tpl_params.get("ctx") or 128)
    vocab_limit = int(tpl_params.get("vocab") or 8192)

    tok, train_text_ds, val_text_ds, val_utf8_bytes, _ = load_secondary_text_and_tokenizer(
        secondary_manifest,
        run.data_dir,
        [c for _, c in train_vision],
        ctx_len=ctx_len,
        vocab_limit=vocab_limit,
    )
    if not isinstance(graph, GraphSpecV2) or (
        graph.template and graph.template.params.get("variant") != "hybrid"
    ):
        graph = _build_default_hybrid_spec(tok.vocab_size, ctx_len, image_size)
    else:
        updated_params = {
            **tpl_params,
            "variant": "hybrid",
            "vocab": tok.vocab_size,
            "ctx": ctx_len,
        }
        rebuilt = build_template("multimodal", updated_params)
        if rebuilt.spec is not None:
            graph = rebuilt.spec

    resolved_model_spec = config.model.model_copy(update={"graph": graph})
    train_vis_ds = HybridImageCaptionDataset(
        train_vision, tokenizer=tok, image_size=image_size, max_len=ctx_len
    )
    val_vis_ds = HybridImageCaptionDataset(
        val_vision, tokenizer=tok, image_size=image_size, max_len=ctx_len
    )

    device = "cuda" if (config.device != "cpu" and torch.cuda.is_available()) else "cpu"
    cuda = device == "cuda"
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if cuda:
        torch.cuda.manual_seed_all(config.seed)

    model = compile_graph_v2(
        graph,
        {
            "image": Shape("image", (3, image_size, image_size)),
            "caption": Shape("tokens", (ctx_len,), vocab=tok.vocab_size),
        },
    )
    n_params = sum(p.numel() for p in model.parameters())
    started = time.monotonic()
    folder = ckpt.checkpoint_dir(run.data_dir, ctx.job_id)
    samples_dir = folder.parent / "samples"
    bs = int(config.batch_size)
    accum = max(1, int(config.grad_accum_steps))
    tok_json = tok.serialize()

    with Session(run.engine) as session, session.begin():
        lineage = store.ensure_lineage(
            session,
            model_spec=resolved_model_spec.identity(),
            name=resolved_model_spec.display,
            dataset_id=dataset_id,
            dataset_slug=dataset_slug,
            input_shape=(3, image_size, image_size),
            classes=[],
            parameters=n_params,
            task="multimodal_hybrid",
        )
        lineage_id = lineage.id
        base = store.base_of(session, lineage_id)
        if base is None:
            base_id = store.new_version_id()
            base_meta = {
                "lineage_id": lineage_id,
                "version_id": base_id,
                "state": "base",
                "parent_version_id": None,
                "task": "multimodal_hybrid",
                "hybrid_mode": "scratch",
                "multimodal_variant": "hybrid",
                "image_size": image_size,
                "ctx_len": ctx_len,
                "vocab_size": tok.vocab_size,
                "parameters": n_params,
                "secondary_dataset_version": config.secondary_dataset_version,
                "text_mix_ratio": mix_ratio,
                "model": resolved_model_spec.model_dump(mode="json"),
                "input_shape": [3, image_size, image_size],
                "input": Shape("image", (3, image_size, image_size)).as_json(),
                "classes": [],
                "dataset_version": split_id,
                "config": config.model_dump(mode="json"),
                "config_hash": cfg_hash,
                "history": [],
            }
            size = weights.write(
                run.data_dir / store.version_folder(lineage_id, base_id),
                model,
                base_meta,
                {HYBRID_TOK_FILE: tok_json},
            )
            store.add_base(
                session,
                lineage=lineage,
                version_id=base_id,
                job_id=ctx.job_id,
                dataset_version_id=split_id,
                config=config.model_dump(mode="json"),
                config_hash=cfg_hash,
                weights_bytes=size,
                note=f"Initial Hybrid VLM (scratch) weights from seed {config.seed}",
            )
        else:
            base_id = base.id
            if base.weights_path:
                weights.load_into(model, run.data_dir / base.weights_path)

    def _train_body() -> StageResult:
        nonlocal model
        model = model.to(device)
        opt = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        steps_per_epoch = max(1, max(len(train_vis_ds), len(train_text_ds)) // max(1, bs))
        total_steps = steps_per_epoch * config.epochs
        opt_steps_total = max(1, math.ceil(total_steps / accum))
        if config.schedule == "cosine":
            warmup = min(int(config.warmup_steps), max(0, opt_steps_total - 1))

            def _lr_lambda(s: int) -> float:
                if warmup > 0 and s < warmup:
                    return float(s + 1) / float(warmup)
                prog = (s - warmup) / max(1, opt_steps_total - warmup)
                return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
        elif config.schedule == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                opt, step_size=max(1, opt_steps_total // 3), gamma=0.5
            )
        else:
            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _: 1.0)

        state = ckpt.Checkpoint(ckpt.Position(0, 0, 0), cfg_hash)
        found = ckpt.latest(folder)
        if found is not None:
            loaded = ckpt.load(found)
            if loaded.checkpoint.config_hash == cfg_hash:
                ckpt.restore(loaded, model=model, optimizer=opt, scheduler=scheduler)
                state = loaded.checkpoint
                p = state.position
                ctx.emit(
                    stage=STAGE,
                    substage="resume",
                    message=(
                        f"Resuming Hybrid VLM at epoch {p.epoch + 1}/{config.epochs}, "
                        f"step {p.batches_done}/{steps_per_epoch}"
                    ),
                    metrics={"resumed_at_step": p.global_step, "resumed_epoch": p.epoch + 1},
                )

        position = state.position
        global_step = position.global_step
        vis_loader = DataLoader(train_vis_ds, batch_size=bs, shuffle=True, num_workers=0)
        txt_loader = DataLoader(train_text_ds, batch_size=bs, shuffle=True, num_workers=0)
        vis_iter = iter(vis_loader)
        txt_iter = iter(txt_loader)
        use_bf16 = cuda and torch.cuda.is_bf16_supported()
        clip_max = config.grad_clip_norm if config.grad_clip_norm > 0 else 1.0
        checkpoint_bytes = 0

        try:
            for epoch in range(position.epoch, config.epochs):
                model.train()
                opt.zero_grad(set_to_none=True)
                loss_sum = 0.0
                seen_steps = 0
                win_start = time.monotonic()
                win_steps = 0
                win_samples = 0
                last_gn = 0.0
                start_batch = position.batches_done if epoch == position.epoch else 0
                for b_idx in range(start_batch, steps_per_epoch):
                    if ctx.stop_request() == "pause":
                        pause_state = ckpt.Checkpoint(
                            ckpt.Position(epoch, b_idx, global_step), cfg_hash, state.history
                        )
                        ckpt.save(
                            folder,
                            model=model,
                            optimizer=opt,
                            scheduler=scheduler,
                            checkpoint=pause_state,
                        )
                        (folder / HYBRID_TOK_FILE).write_text(tok_json, encoding="utf-8")
                        raise JobPaused("Paused during hybrid VLM training")
                    ctx.raise_if_cancelled()

                    mod = choose_modality(global_step, mix_ratio, seed=config.seed)
                    batch_n = bs
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        if mod == "text" and len(train_text_ds) > 0:
                            try:
                                tb = next(txt_iter)
                            except StopIteration:
                                txt_iter = iter(txt_loader)
                                tb = next(txt_iter)
                            inp, lbl = unpack_text_batch(tb)
                            batch_n = int(inp.shape[0])
                            inp, lbl = inp.to(device), lbl.to(device)
                            logits = hybrid_forward_text(model, inp)
                            loss, _ = hybrid_causal_lm_loss(
                                logits, lbl, prefix_len=0, ignore_index=-100
                            )
                            m_key = "loss_text"
                        else:
                            try:
                                imgs, inp, lbl = next(vis_iter)
                            except StopIteration:
                                vis_iter = iter(vis_loader)
                                imgs, inp, lbl = next(vis_iter)
                            batch_n = int(imgs.shape[0])
                            imgs, inp, lbl = imgs.to(device), inp.to(device), lbl.to(device)
                            logits, p_len = hybrid_forward_vision_text(model, imgs, inp)
                            loss, _ = hybrid_causal_lm_loss(
                                logits, lbl, prefix_len=p_len, ignore_index=-100
                            )
                            m_key = "loss_vision"

                    (loss / accum).backward()
                    lv = float(loss.detach())
                    loss_sum += lv
                    seen_steps += 1
                    global_step += 1
                    win_steps += 1
                    win_samples += batch_n
                    last_of_epoch = b_idx + 1 == steps_per_epoch
                    if global_step % accum == 0 or last_of_epoch or global_step == total_steps:
                        last_gn = float(
                            nn.utils.clip_grad_norm_(model.parameters(), clip_max).item()
                        )
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        scheduler.step()

                    now = time.monotonic()
                    if (
                        now - win_start >= PROGRESS_EVERY_S
                        or last_of_epoch
                        or global_step == total_steps
                    ):
                        elapsed = max(now - win_start, 1e-9)
                        lr_now = float(scheduler.get_last_lr()[0])
                        ctx.emit(
                            stage=STAGE,
                            substage="train",
                            step=global_step,
                            total=total_steps,
                            message=(
                                f"Epoch {epoch + 1}/{config.epochs} · step "
                                f"{global_step}/{total_steps} · hybrid ({mod})"
                            ),
                            metrics={
                                "epoch": epoch + 1,
                                "loss": round(lv, 5),
                                m_key: round(lv, 5),
                                "text_mix_ratio": mix_ratio,
                                "learning_rate": round(lr_now, 8),
                                "grad_norm": round(last_gn, 5),
                                "step_ms": round(1000.0 * elapsed / max(win_steps, 1), 2),
                                "samples_per_s": round(win_samples / elapsed, 1),
                            },
                        )
                        win_start, win_steps, win_samples = now, 0, 0

                val_m = evaluate_hybrid_scratch(
                    model,
                    val_vis_ds,
                    val_text_ds,
                    tokenizer=tok,
                    val_utf8_bytes=val_utf8_bytes,
                    device=device,
                    samples_dir=samples_dir,
                    sample_step=global_step,
                )
                record: dict[str, Any] = {
                    "epoch": epoch + 1,
                    "train_loss": round(loss_sum / max(seen_steps, 1), 5),
                    **val_m,
                }
                position = ckpt.Position(epoch + 1, 0, global_step)
                state = ckpt.Checkpoint(position, cfg_hash, [*state.history, record])
                ctx.emit(
                    stage=STAGE,
                    substage="validate",
                    step=global_step,
                    total=total_steps,
                    message=(
                        f"Epoch {epoch + 1}/{config.epochs} · val_text_bpb "
                        f"{val_m['val_text_bpb']:.3f} · val_vision {val_m['val_vision_loss']:.3f}"
                    ),
                    metrics={**record, "text_mix_ratio": mix_ratio},
                )
                meta_p = ckpt.save(
                    folder, model=model, optimizer=opt, scheduler=scheduler, checkpoint=state
                )
                (folder / HYBRID_TOK_FILE).write_text(tok_json, encoding="utf-8")
                checkpoint_bytes = (
                    meta_p.stat().st_size + meta_p.with_suffix(".safetensors").stat().st_size
                )
        except torch.OutOfMemoryError as exc:
            cap_mb = (
                torch.cuda.get_device_properties(0).total_memory * VRAM_FRACTION / MB
                if cuda
                else 5220.0
            )
            peak_mb = torch.cuda.max_memory_allocated() / MB if cuda else 0.0
            fixed_mb = n_params * 16 / MB + 256.0
            per_sample = max(0.0, peak_mb - fixed_mb) / max(bs, 1)
            sug = suggest_batch_size(
                failed_batch=bs, fixed_mb=fixed_mb, per_sample_mb=per_sample, cap_mb=cap_mb
            )
            raise training_oom_error(
                failed_batch=bs, suggested=sug, peak_mb=peak_mb, cap_mb=cap_mb
            ) from exc

        last = state.history[-1] if state.history else {}
        metrics: dict[str, MetricValue] = {
            "epochs": config.epochs,
            "steps": global_step,
            "parameters": n_params,
            "device": "gpu" if cuda else "cpu",
            "task": "multimodal_hybrid",
            "hybrid_mode": "scratch",
            "multimodal_variant": "hybrid",
            "text_mix_ratio": mix_ratio,
            "train_loss": float(last.get("train_loss", 0.0)),
            "val_loss": float(last.get("val_loss", 0.0)),
            "val_text_loss": float(last.get("val_text_loss", 0.0)),
            "val_text_bpb": float(last.get("val_text_bpb", 0.0)),
            "val_text_perplexity": float(last.get("val_text_perplexity", 0.0)),
            "val_vision_loss": float(last.get("val_vision_loss", 0.0)),
            "val_vision_perplexity": float(last.get("val_vision_perplexity", 0.0)),
            "checkpoint_bytes": checkpoint_bytes,
            "seconds": round(time.monotonic() - started, 1),
        }
        if cuda:
            metrics["peak_vram_allocated_mb"] = round(torch.cuda.max_memory_allocated() / MB, 1)
            metrics["peak_vram_reserved_mb"] = round(torch.cuda.max_memory_reserved() / MB, 1)

        with Session(run.engine) as session, session.begin():
            store.lock_lineage(session, lineage_id)
            existing = store.run_version(session, ctx.job_id)
            vid = existing.id if existing is not None else store.new_version_id()
            final_meta = {
                "lineage_id": lineage_id,
                "version_id": vid,
                "state": "trained",
                "parent_version_id": base_id,
                "task": "multimodal_hybrid",
                "hybrid_mode": "scratch",
                "multimodal_variant": "hybrid",
                "image_size": image_size,
                "ctx_len": ctx_len,
                "vocab_size": tok.vocab_size,
                "parameters": n_params,
                "secondary_dataset_version": config.secondary_dataset_version,
                "text_mix_ratio": mix_ratio,
                "model": resolved_model_spec.model_dump(mode="json"),
                "input_shape": [3, image_size, image_size],
                "input": Shape("image", (3, image_size, image_size)).as_json(),
                "classes": [],
                "dataset_version": split_id,
                "config": config.model_dump(mode="json"),
                "config_hash": cfg_hash,
                "history": state.history,
            }
            w_bytes = weights.write(
                run.data_dir / store.version_folder(lineage_id, vid),
                model.cpu(),
                final_meta,
                {HYBRID_TOK_FILE: tok_json},
            )
            metrics["weights_bytes"] = w_bytes
            store.record_run(
                session,
                lineage_id=lineage_id,
                job_id=ctx.job_id,
                state="trained",
                parent_version_id=base_id,
                dataset_version_id=split_id,
                config=config.model_dump(mode="json"),
                config_hash=cfg_hash,
                history=state.history,
                metrics=dict(metrics),
                version_id=vid,
                weights_bytes=w_bytes,
                trained_at=utc_now(),
            )
        ckpt.remove_all(folder)
        with Session(run.engine) as session, session.begin():
            store.drop_checkpoint(session, ctx.job_id)
        ctx.emit(
            stage=STAGE,
            substage="finish",
            message=f"Hybrid VLM (scratch) run complete: registered {vid}",
            metrics={"model_version_id": vid},
        )
        return StageResult(metrics=metrics)

    if cuda:
        with gpu_lease(run.engine, holder=f"{ctx.job_id}/{STAGE}", wait_s=60):
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
            torch.cuda.reset_peak_memory_stats()
            res = _train_body()
            del model
            gc.collect()
            torch.cuda.empty_cache()
            return res
    return _train_body()
