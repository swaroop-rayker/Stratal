# pyright: basic, reportMissingImports=false
"""Spike S-23 — Hybrid Text/Knowledge + Image–Caption VLM on RTX 4050 (M19b).

Measures peak VRAM (0.85 per-process cap), host anonymous RSS (``RssAnon``), ms/step,
and convergence for:
1. Mode A — From-scratch Hybrid VLM (ViT patch encoder + 2-layer MLP projector + 4-layer
   GQA/SwiGLU Decoder sharing a BPE/word vocab, ``128x128`` patch 16 -> 64 visual tokens,
   ``d_model=256``, ``ctx=256``, ``bs=16``, ``bf16``, ``text_mix_ratio=0.5``, 100 steps).
2. Mode B1 — Pretrained frozen CLIP ViT-B/32 vision tower (live on GPU) + 2-layer MLP
   projector (768 -> 2048 -> 2048) + 4-bit Qwen3-1.7B + rank-8 LoRA (``bf16``, grad ckpt,
   ``bs=1``, ``ctx=256``, 20 steps).
3. Mode B2 — Pre-cached CLIP ViT-B/32 ``bf16`` patch features (``49 x 768``) + 2-layer MLP
   projector + 4-bit Qwen3-1.7B + rank-8 LoRA (same settings, without CLIP resident on GPU).

Run inside ``worker-gpu``:
  docker compose run --rm --no-deps -v ./src:/app/src:ro -v ./scripts:/app/scripts:ro \\
    worker-gpu python /app/scripts/spike_s23_hybrid_vlm.py
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

VRAM_CAP_FRACTION = 0.85
MB = 2**20


def _rss_anon_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("RssAnon:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return 0.0


class _TinyScratchHybridVLM(nn.Module):
    """Mode A spike model: ViT patch encoder + 2-layer MLP projector + 4-layer Decoder."""

    def __init__(
        self,
        *,
        vocab_size: int = 8192,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        image_size: int = 128,
        patch_size: int = 16,
        max_seq_len: int = 320,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        n_patches = (image_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)
        self.vis_pos = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        vis_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.vis_encoder = nn.TransformerEncoder(vis_layer, num_layers=2)
        self.projector = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.txt_pos = nn.Embedding(max_seq_len, d_model)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied embeddings

    def forward_text(self, input_ids: torch.Tensor) -> torch.Tensor:
        _b, t = input_ids.shape
        pos = torch.arange(t, device=input_ids.device).unsqueeze(0)
        h = self.tok_emb(input_ids) + self.txt_pos(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=input_ids.device)
        h = self.decoder(h, mask=mask, is_causal=True)
        return self.lm_head(self.norm(h))

    def forward_vision_text(self, images: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        vp = self.patch_embed(images).flatten(2).transpose(1, 2) + self.vis_pos
        vp = self.projector(self.vis_encoder(vp))
        te = self.tok_emb(input_ids)
        h = torch.cat([vp, te], dim=1)
        t = h.shape[1]
        pos = torch.arange(t, device=h.device).unsqueeze(0)
        h = h + self.txt_pos(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=h.device)
        h = self.decoder(h, mask=mask, is_causal=True)
        return self.lm_head(self.norm(h))


def _bench_mode_a() -> dict[str, Any]:
    torch.cuda.set_per_process_memory_fraction(VRAM_CAP_FRACTION)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)

    model = _TinyScratchHybridVLM().to("cuda")
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    bs = 16
    ctx = 256
    vis_tokens = 64
    text_ctx = 192  # 64 + 192 = 256 total seq length
    fixed_img = torch.randn(bs, 3, 128, 128, device="cuda")
    fixed_txt = torch.randint(4, 512, (bs, ctx), device="cuda")
    fixed_cap = torch.randint(4, 512, (bs, text_ctx), device="cuda")

    losses_text: list[float] = []
    losses_vis: list[float] = []
    t0 = time.perf_counter()
    for step in range(100):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if step % 2 == 0:
                logits = model.forward_text(fixed_txt[:, :-1])
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), fixed_txt[:, 1:].reshape(-1)
                )
                losses_text.append(float(loss.detach()))
            else:
                logits = model.forward_vision_text(fixed_img, fixed_cap[:, :-1])
                # Mask out the 64 visual prefix positions; compute CE on text tokens only
                txt_logits = logits[:, vis_tokens:, :]
                loss = F.cross_entropy(
                    txt_logits.reshape(-1, txt_logits.shape[-1]), fixed_cap[:, 1:].reshape(-1)
                )
                losses_vis.append(float(loss.detach()))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    peak_alloc = torch.cuda.max_memory_allocated() / MB
    peak_res = torch.cuda.max_memory_reserved() / MB
    rss = _rss_anon_mb()

    return {
        "mode": "Mode A (Scratch Hybrid VLM, d=256, 4L, 128px, bs=16, ctx=256, bf16)",
        "ok": True,
        "trainable_params": params,
        "ms_per_step": round(elapsed_ms / 100.0, 2),
        "peak_vram_alloc_mb": round(peak_alloc, 1),
        "peak_vram_reserved_mb": round(peak_res, 1),
        "rss_anon_mb": rss,
        "text_loss_start": round(losses_text[0], 4),
        "text_loss_end": round(losses_text[-1], 4),
        "vision_loss_start": round(losses_vis[0], 4),
        "vision_loss_end": round(losses_vis[-1], 4),
    }


def _bench_mode_b(*, live_clip: bool) -> dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.cuda.set_per_process_memory_fraction(VRAM_CAP_FRACTION)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)

    from bitsandbytes.optim import AdamW8bit
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, CLIPVisionModel

    data_dir = Path(os.environ.get("STRATAL_DATA_DIR", "/data"))
    qwen_dir = data_dir / "models" / "qwen3-1.7b" / "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    clip_dir = (
        data_dir / "models" / "clip-vit-b-32-laion2b" / "1a25a446712ba5ee05982a381eed697ef9b435cf"
    )
    if not qwen_dir.is_dir():
        return {
            "mode": f"Mode B (live_clip={live_clip})",
            "ok": False,
            "error": "qwen3-1.7b missing",
        }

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

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    llm = get_peft_model(base, lora_cfg)
    hidden = int(base.config.hidden_size)

    clip_vis = None
    if live_clip:
        clip_vis = (
            CLIPVisionModel.from_pretrained(
                str(clip_dir), dtype=torch.bfloat16, local_files_only=True
            )
            .to("cuda")
            .eval()
        )
        for p in clip_vis.parameters():
            p.requires_grad = False

    projector = nn.Sequential(
        nn.Linear(768, hidden, dtype=torch.bfloat16),
        nn.GELU(),
        nn.Linear(hidden, hidden, dtype=torch.bfloat16),
    ).to("cuda")

    trainable_params = [p for p in llm.parameters() if p.requires_grad] + list(
        projector.parameters()
    )
    n_trainable = sum(p.numel() for p in trainable_params)
    opt = AdamW8bit(trainable_params, lr=2e-4)

    cached_patches = torch.randn(1, 50, 768, dtype=torch.bfloat16, device="cuda")
    pixel_values = torch.randn(1, 3, 224, 224, dtype=torch.bfloat16, device="cuda")
    text_ids = torch.randint(10, 1000, (1, 200), device="cuda")
    cap_ids = torch.randint(10, 1000, (1, 150), device="cuda")
    emb_layer = llm.get_input_embeddings()

    losses_text: list[float] = []
    losses_vis: list[float] = []
    t0 = time.perf_counter()
    for step in range(20):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if step % 2 == 0:
                out = llm(input_ids=text_ids, labels=text_ids)
                loss = out.loss
                losses_text.append(float(loss.detach()))
            else:
                if clip_vis is not None:
                    with torch.no_grad():
                        vis_feat = clip_vis(pixel_values=pixel_values).last_hidden_state
                else:
                    vis_feat = cached_patches
                vis_emb = projector(vis_feat)
                txt_emb = emb_layer(cap_ids)
                inputs_embeds = torch.cat([vis_emb, txt_emb], dim=1)
                prefix_ignore = torch.full(
                    (1, vis_emb.shape[1]), -100, dtype=torch.long, device="cuda"
                )
                labels = torch.cat([prefix_ignore, cap_ids], dim=1)
                out = llm(inputs_embeds=inputs_embeds, labels=labels)
                loss = out.loss
                losses_vis.append(float(loss.detach()))
        loss.backward()
        if (step + 1) % 4 == 0:
            opt.step()
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    peak_alloc = torch.cuda.max_memory_allocated() / MB
    peak_res = torch.cuda.max_memory_reserved() / MB
    rss = _rss_anon_mb()

    label = (
        "Mode B1 (Live frozen CLIP-B/32 + MLP + 4-bit Qwen3-1.7B + LoRA r=8, bs=1, ctx~200, bf16)"
        if live_clip
        else (
            "Mode B2 (Pre-cached CLIP patches + MLP + 4-bit Qwen3-1.7B + LoRA r=8, "
            "bs=1, ctx~200, bf16)"
        )
    )
    return {
        "mode": label,
        "ok": True,
        "trainable_params": n_trainable,
        "ms_per_step": round(elapsed_ms / 20.0, 2),
        "peak_vram_alloc_mb": round(peak_alloc, 1),
        "peak_vram_reserved_mb": round(peak_res, 1),
        "rss_anon_mb": rss,
        "text_loss_start": round(losses_text[0], 4),
        "text_loss_end": round(losses_text[-1], 4),
        "vision_loss_start": round(losses_vis[0], 4),
        "vision_loss_end": round(losses_vis[-1], 4),
    }


def main() -> None:
    if len(sys.argv) == 2:
        which = sys.argv[1]
        try:
            if which == "mode_a":
                res = _bench_mode_a()
            elif which == "mode_b1":
                res = _bench_mode_b(live_clip=True)
            elif which == "mode_b2":
                res = _bench_mode_b(live_clip=False)
            else:
                raise ValueError(which)
        except Exception as exc:
            res = {"mode": which, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(res))
        return

    # Run each config in an isolated child process so VRAM and RAM start clean (RUN-1.4)
    results = []
    for tag in ("mode_a", "mode_b2", "mode_b1"):
        proc = subprocess.run(
            [sys.executable, __file__, tag],
            capture_output=True,
            text=True,
            check=False,
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        if lines:
            results.append(json.loads(lines[-1]))
        else:
            results.append({"mode": tag, "ok": False, "error": proc.stderr[-500:]})
        gc.collect()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
