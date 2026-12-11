# pyright: basic, reportMissingImports=false
"""Spike S-17b: NLLB-200-distilled-600M on this laptop (the owner's request, 2026-12-11).

Serving, direct translation between non-English languages, LoRA and QLoRA, set against
S-17's MarianMT numbers on the same 500 IITB test pairs. Each mode runs in a fresh
``worker-gpu`` container (2,650 MiB), holding the GPU lease, PyTorch capped at 0.85 of the
card. Shares S-17's measurement and data helpers (``s17_translation``).

- ``serve --device cuda --dtype fp16``: VRAM, host memory, speed, BLEU and chrF in four
  directions (en→hi, hi→en on IITB; en→kn, kn→en on OPUS-100), and Hindi→Kannada directly
  against through English. There is no Hindi–Kannada reference, so both are translated back
  to English and scored against IITB's English: a round-trip proxy, not a quality score.
- ``serve --device cpu --dtype bf16 --pairs 20``: whether the CPU is usable at all.
- ``tune --method lora|qlora``: one epoch of S-17's ``iitb50k`` (en→hi); BLEU before and
  after; VRAM, step time, host memory, the adapter's size.

    docker compose --profile gpu run --rm -v ./src:/app/src:ro -v ./scripts:/app/scripts:ro \
        -v ./docs/spikes:/out worker-gpu python scripts/spikes/s17b_nllb.py serve
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import time
from pathlib import Path
from typing import Any

import s17_translation as s17
import torch

from stratal.db.engine import get_engine
from stratal.label.hf import set_vram_cap
from stratal.runtime.gpu_lease import gpu_lease

NAME = "nllb-200-distilled-600m"
REVISION = "a3e77be725cf30383f1faeb8d2f0b0ea98ac554e"
PATH = s17.MODELS / NAME / REVISION
CODES = {"en": "eng_Latn", "hi": "hin_Deva", "kn": "kan_Knda"}
s17.OUT = Path("/out/S-17b-results.jsonl")
TMP = s17.TMP / "nllb"


def load(device: str, dtype: torch.dtype, four_bit: bool = False) -> tuple[Any, Any, float]:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig

    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(PATH)
    extra: dict[str, Any] = {}
    if four_bit:
        extra["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForSeq2SeqLM.from_pretrained(PATH, dtype=dtype, device_map=device, **extra)
    model.eval()
    s17.sync()
    return model, tokenizer, round(time.perf_counter() - started, 2)


def translate(
    model: Any, tokenizer: Any, sources: list[str], src: str, tgt: str, batch: int, beams: int
) -> list[str]:
    tokenizer.src_lang = CODES[src]
    forced = tokenizer.convert_tokens_to_ids(CODES[tgt])
    order = sorted(range(len(sources)), key=lambda i: -len(sources[i]))
    out: dict[int, str] = {}
    device = next(model.parameters()).device
    for start in range(0, len(order), batch):
        idx = order[start : start + batch]
        enc = tokenizer(
            [sources[i] for i in idx],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)
        with torch.inference_mode():
            gen = model.generate(
                **enc, num_beams=beams, max_new_tokens=256, forced_bos_token_id=forced
            )
        for i, text in zip(idx, tokenizer.batch_decode(gen, skip_special_tokens=True), strict=True):
            out[i] = text
    return [out[i] for i in range(len(sources))]


def kannada_pairs(n: int) -> list[tuple[str, str]]:
    pairs, _ = s17.test_pairs("opus-kn", n)
    return pairs


def serve(args: argparse.Namespace) -> None:
    device = args.device
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    n = args.pairs
    iitb, _ = s17.test_pairs("iitb", n)
    kn = kannada_pairs(n)
    peak = s17.AnonPeak()
    before = round(s17.anon_mib(), 1)
    model, tokenizer, load_s = load(device, dtype)
    after_load = round(s17.anon_mib(), 1)
    beams = 4
    en, hi = [s for s, _ in iitb], [t for _, t in iitb]
    translate(model, tokenizer, en[:4], "en", "hi", 4, beams)  # warm-up
    s17.sync()
    t = time.perf_counter()
    first = min(len(en), 20 if device == "cpu" else 50)
    translate(model, tokenizer, en[:first], "en", "hi", 1, beams)
    s17.sync()
    batch1 = round(first / (time.perf_counter() - t), 2)
    entry: dict[str, Any] = {
        "mode": "serve",
        "model": NAME,
        "device": device,
        "dtype": args.dtype,
        "pairs": n,
        "beams": beams,
        "load_s": load_s,
        "anon_before_mib": before,
        "anon_after_load_mib": after_load,
        "sentences_per_s_batch1": batch1,
    }
    if device == "cuda":
        t = time.perf_counter()
        en_hi = translate(model, tokenizer, en, "en", "hi", 16, beams)
        s17.sync()
        entry["sentences_per_s_batch16"] = round(len(en) / (time.perf_counter() - t), 2)
        hi_en = translate(model, tokenizer, hi, "hi", "en", 16, beams)
        kn_src, kn_ref = [s for s, _ in kn], [t for _, t in kn]
        en_kn = translate(model, tokenizer, kn_src, "en", "kn", 16, beams)
        kn_en = translate(model, tokenizer, kn_ref, "kn", "en", 16, beams)
        # Hindi to Kannada: directly, and through English; each back to English for a proxy.
        hi_some = hi[:200]
        direct = translate(model, tokenizer, hi_some, "hi", "kn", 16, beams)
        via_en = translate(
            model,
            tokenizer,
            translate(model, tokenizer, hi_some, "hi", "en", 16, beams),
            "en",
            "kn",
            16,
            beams,
        )
        back_direct = translate(model, tokenizer, direct, "kn", "en", 16, beams)
        back_via = translate(model, tokenizer, via_en, "kn", "en", 16, beams)
        entry |= {
            "en_hi": s17.score(en_hi, hi),
            "hi_en": s17.score(hi_en, en),
            "en_kn_opus": s17.score(en_kn, kn_ref),
            "kn_en_opus": s17.score(kn_en, kn_src),
            "hi_kn_roundtrip_proxy": {
                "direct": s17.score(back_direct, en[:200]),
                "through_english": s17.score(back_via, en[:200]),
            },
            "examples": {
                "en_hi": [[en[i], en_hi[i], hi[i]] for i in (0, 7, 42)],
                "hi_en": [[hi[i], hi_en[i], en[i]] for i in (0, 7, 42)],
                "hi_kn": [[hi_some[i], direct[i], via_en[i]] for i in (0, 7, 42)],
            },
        }
    entry |= {
        "anon_end_mib": round(s17.anon_mib(), 1),
        "anon_peak_mib": peak.stop(),
        **s17.vram_peak(),
        **s17.cgroup_facts(),
    }
    s17.record(entry)


def encode(tokenizer: Any, chunk: list[tuple[str, str]], device: torch.device) -> dict[str, Any]:
    tokenizer.src_lang, tokenizer.tgt_lang = CODES["en"], CODES["hi"]
    enc = tokenizer(
        [s for s, _ in chunk],
        text_target=[t for _, t in chunk],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128,
    )
    enc["labels"][enc["labels"] == tokenizer.pad_token_id] = -100
    return {k: v.to(device) for k, v in enc.items()}


def tune(args: argparse.Namespace) -> None:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    torch.manual_seed(s17.SEED)
    train = s17.iitb_sample(args.pairs)
    pairs, _ = s17.test_pairs("iitb", args.eval)
    en, hi = [s for s, _ in pairs], [t for _, t in pairs]
    after_data = round(s17.anon_mib(), 1)
    peak = s17.AnonPeak()
    qlora = args.method == "qlora"
    model, tokenizer, load_s = load("cuda", torch.bfloat16, four_bit=qlora)
    load_vram = s17.vram_peak()
    base = s17.score(translate(model, tokenizer, en, "en", "hi", 16, 4), hi)
    total = sum(p.numel() for p in model.parameters())
    if qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    config = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
    )
    model = get_peft_model(model, config)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    losses: list[float] = []
    step_times: list[float] = []
    device = torch.device("cuda")
    for chunk in s17.batches(train, args.batch, 0):
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**encode(tokenizer, chunk, device)).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        s17.sync()
        step_times.append(time.perf_counter() - t)
        losses.append(float(loss))
        if len(losses) % 500 == 0:
            print(f"step {len(losses)} loss {sum(losses[-500:]) / 500:.4f}", flush=True)
    train_vram = s17.vram_peak()
    model.eval()
    tuned_hyps = translate(model, tokenizer, en, "en", "hi", 16, 4)
    tuned = s17.score(tuned_hyps, hi)
    folder = TMP / args.method
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder)
    saved = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    s17.record(
        {
            "mode": "tune",
            "model": NAME,
            "method": args.method,
            "base_dtype": "nf4 (bf16 compute)" if qlora else "bf16",
            "rank": args.rank,
            "lr": args.lr,
            "pairs": len(train),
            "batch": args.batch,
            "steps": len(losses),
            "params_total": total,
            "params_trainable": sum(p.numel() for p in trainable),
            "load_s": load_s,
            "load_allocated_mib": load_vram.get("allocated_peak_mib"),
            "step_s_median": round(sorted(step_times)[len(step_times) // 2], 4),
            "train_minutes": round(sum(step_times) / 60, 1),
            "loss_first_500": round(sum(losses[:500]) / 500, 4),
            "loss_last_500": round(sum(losses[-500:]) / 500, 4),
            "eval_pairs": len(pairs),
            "base": base,
            "tuned": tuned,
            "saved_mib": round(saved / 2**20, 1),
            "anon_after_data_mib": after_data,
            "anon_peak_mib": peak.stop(),
            "examples": [[en[i], tuned_hyps[i], hi[i]] for i in (0, 7, 42)],
            **train_vram,
            **s17.cgroup_facts(),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("serve")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--pairs", type=int, default=500)
    p = sub.add_parser("tune")
    p.add_argument("--method", default="lora", choices=["lora", "qlora"])
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--pairs", type=int, default=20_000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--eval", type=int, default=500)
    args = parser.parse_args()
    run = {"serve": serve, "tune": tune}[args.mode]
    if args.mode == "serve" and args.device == "cpu":
        run(args)
        return
    with gpu_lease(get_engine(), holder="spike/S-17b", wait_s=120):
        set_vram_cap(0.85)
        run(args)


if __name__ == "__main__":
    main()
