# pyright: basic, reportMissingImports=false
"""Spike S-17: translation serving, fine-tuning and a scratch seq2seq (M15, K5, K8, K9).

Each mode runs in a fresh ``worker-gpu`` container (2,650 MiB limit), so ``memory.peak``
is that mode's own; process exit is the unload. ``sentencepiece`` (K4) is installed into
the throwaway container first, so the images are not rebuilt for the spike.

- ``serve --model M --device D --dtype T --set S --pairs N``: K5. Load time, VRAM, host
  memory (the process's anonymous peak, which is what ``inference`` would add), sentences a
  second at batch 1 and 16, BLEU and chrF with beam search and greedy decoding.
- ``tune --method lora|full``: K8. One epoch of a 50 k-pair IITB sample; BLEU and chrF on
  the test pairs before and after; VRAM, step time, host memory, the saved size.
- ``scratch``: K9. A small Transformer encoder–decoder from scratch on the same pairs with
  MarianMT's tokenizer: parameters, step time, VRAM, and BLEU after a few epochs.

Holds the GPU lease for its run.

    docker compose --profile gpu run --rm -v ./src:/app/src:ro -v ./scripts:/app/scripts:ro \
        -v ./docs/spikes:/out -v <uv cache>:/root/.cache/uv worker-gpu sh -c \
        "uv pip install -q --python /opt/venv/bin/python sentencepiece==0.2.3 && \
         python scripts/spikes/s17_translation.py serve --device cuda --dtype fp16"
"""

import argparse
import gc
import json
import math
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pyarrow as pa
import pyarrow.parquet as pq
import sacrebleu
import torch
from torch import nn

from stratal.db.engine import get_engine
from stratal.label.hf import set_vram_cap
from stratal.runtime.gpu_lease import gpu_lease

MODELS = Path("/data/models")
REVISION = {
    "opus-mt-en-hi": "43211ff5af2aad1a5da49a7017bf790346dc0eef",
    "opus-mt-en-dra": "fc575dca2dfb5de54fa693cca4e6b20f2bfc2ba1",
}
IITB = Path("/sources/iitb-en-hi-raw")
OPUS_KN = Path("/sources/opus100-en-kn-raw")
OUT = Path("/out/S-17-results.jsonl")
TMP = Path("/data/tmp/s17")
CONTEXT_MIB = 90.0
SEED = 17
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
KANNADA = re.compile(r"[ಀ-೿]")
LATIN = re.compile(r"[A-Za-z]")


# ---- measurement (as S-15) ----


def anon_mib() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("RssAnon"):
            return int(line.split()[1]) / 1024
    return float("nan")


class AnonPeak:
    def __init__(self) -> None:
        self.peak = anon_mib()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(0.05):
            self.peak = max(self.peak, anon_mib())

    def stop(self) -> float:
        self._stop.set()
        self._thread.join()
        return round(max(self.peak, anon_mib()), 1)


def cgroup_facts() -> dict[str, Any]:
    root = Path("/sys/fs/cgroup")
    events = dict(
        line.split() for line in (root / "memory.events").read_text().splitlines() if line
    )
    return {
        "cgroup_peak_mib": round(int((root / "memory.peak").read_text()) / 2**20, 1),
        "cgroup_limit_hits": int(events.get("max", 0)),
        "cgroup_oom_kills": int(events.get("oom_kill", 0)),
    }


def vram_peak() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {}
    return {
        "allocated_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "reserved_peak_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "nfr1_mib": round(torch.cuda.max_memory_reserved() / 2**20 + CONTEXT_MIB, 1),
    }


def record(entry: dict[str, Any]) -> None:
    entry = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **entry}
    print(json.dumps(entry, ensure_ascii=False), flush=True)
    with OUT.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ---- data (K6's checks, roughly) ----


def good_pair(src: str, tgt: str, target_script: re.Pattern[str]) -> bool:
    src, tgt = src.strip(), tgt.strip()
    if not src or not tgt:
        return False
    ratio = max(len(src), len(tgt)) / max(1, min(len(src), len(tgt)))
    return ratio <= 3.0 and bool(LATIN.search(src)) and bool(target_script.search(tgt))


def iitb_split(split: str) -> list[tuple[str, str]]:
    table = pq.read_table(IITB / f"{split}-00000-of-00001.parquet")
    col = table.column("translation").combine_chunks()
    return list(zip(col.field("en").to_pylist(), col.field("hi").to_pylist(), strict=True))


def iitb_sample(n: int) -> list[tuple[str, str]]:
    """``n`` good pairs drawn with a fixed seed from IITB's 1.66 M training pairs."""
    table = pq.read_table(IITB / "train-00000-of-00001.parquet")
    col = table.column("translation").combine_chunks()
    order = list(range(len(col)))
    random.Random(SEED).shuffle(order)
    en, hi = col.field("en"), col.field("hi")
    picked: list[tuple[str, str]] = []
    for start in range(0, len(order), 4 * n):
        idx = order[start : start + 4 * n]
        for s, t in zip(en.take(idx).to_pylist(), hi.take(idx).to_pylist(), strict=True):
            if s is not None and t is not None and good_pair(s, t, DEVANAGARI):
                picked.append((s.strip(), t.strip()))
            if len(picked) == n:
                break
        if len(picked) == n:
            break
    del table, col, en, hi, order
    gc.collect()
    pa.default_memory_pool().release_unused()
    return picked


def test_pairs(which: str, n: int) -> tuple[list[tuple[str, str]], str]:
    if which == "iitb":
        pairs = [(s, t) for s, t in iitb_split("test") if good_pair(s, t, DEVANAGARI)]
        return pairs[:n], ""
    table = pq.read_table(OPUS_KN / "test-00000-of-00001.parquet")
    col = table.column("translation").combine_chunks()
    rows = zip(col.field("en").to_pylist(), col.field("kn").to_pylist(), strict=True)
    pairs = [(s, t) for s, t in rows if good_pair(s, t, KANNADA)]
    return pairs[:n], ">>kan<< "


# ---- MarianMT ----


def load_marian(name: str, device: str, dtype: torch.dtype) -> tuple[Any, Any, float]:
    from transformers import AutoTokenizer, MarianMTModel

    path = MODELS / name / REVISION[name]
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = MarianMTModel.from_pretrained(path, dtype=dtype, device_map=device)
    model.eval()
    sync()
    return model, tokenizer, round(time.perf_counter() - started, 2)


def translate(
    model: Any, tokenizer: Any, sources: list[str], batch: int, beams: int, prefix: str = ""
) -> list[str]:
    """Batches by length (longest first), so padding is small; answers in input order."""
    order = sorted(range(len(sources)), key=lambda i: -len(sources[i]))
    out: dict[int, str] = {}
    device = next(model.parameters()).device
    for start in range(0, len(order), batch):
        idx = order[start : start + batch]
        enc = tokenizer(
            [prefix + sources[i] for i in idx],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)
        with torch.inference_mode():
            gen = model.generate(**enc, num_beams=beams, max_new_tokens=256)
        for i, text in zip(idx, tokenizer.batch_decode(gen, skip_special_tokens=True), strict=True):
            out[i] = text
    return [out[i] for i in range(len(sources))]


def score(hyps: list[str], refs: list[str]) -> dict[str, float]:
    return {
        "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
        "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2),
    }


# ---- serve (K5) ----


def serve(args: argparse.Namespace) -> None:
    device = args.device
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    pairs, prefix = test_pairs(args.set, args.pairs)
    sources, refs = [s for s, _ in pairs], [t for _, t in pairs]
    before_cuda = round(anon_mib(), 1)
    if device == "cuda":
        torch.ones(1, device="cuda")  # the CUDA context, which inference already holds
        if args.libs_first:
            # cuBLAS, cuDNN and the attention kernels, loaded as inference's other models
            # (Florence-2, CLIP) already have them: what is left is MarianMT's own cost.
            a = torch.randn(64, 512, 512, device="cuda", dtype=torch.float16)
            (a @ a).sum().item()
            q = torch.randn(4, 8, 64, 64, device="cuda", dtype=torch.float16)
            nn.functional.scaled_dot_product_attention(q, q, q).sum().item()
            conv = nn.Conv2d(3, 8, 3).cuda().half()
            conv(torch.randn(1, 3, 32, 32, device="cuda", dtype=torch.float16)).sum().item()
            nn.functional.softmax(a.float(), dim=-1).topk(4, dim=-1)
            torch.cuda.empty_cache()
        sync()
    before = round(anon_mib(), 1)
    peak = AnonPeak()
    model, tokenizer, load_s = load_marian(args.model, device, dtype)
    after_load = round(anon_mib(), 1)
    beams = int(model.generation_config.num_beams or 1)
    translate(model, tokenizer, sources[:4], 4, beams, prefix)  # warm-up
    sync()
    after_warmup = round(anon_mib(), 1)
    t = time.perf_counter()
    translate(model, tokenizer, sources[:50], 1, beams, prefix)
    sync()
    batch1 = round(50 / (time.perf_counter() - t), 2)
    t = time.perf_counter()
    beam_hyps = translate(model, tokenizer, sources, 16, beams, prefix)
    sync()
    batch16 = round(len(sources) / (time.perf_counter() - t), 2)
    greedy = translate(model, tokenizer, sources, 16, 1, prefix)
    record(
        {
            "mode": "serve",
            "model": args.model,
            "device": device,
            "dtype": args.dtype,
            "set": args.set,
            "libs_first": args.libs_first,
            "pairs": len(pairs),
            "beams": beams,
            "load_s": load_s,
            "anon_before_cuda_mib": before_cuda,
            "anon_before_mib": before,
            "anon_after_load_mib": after_load,
            "anon_after_warmup_mib": after_warmup,
            "anon_end_mib": round(anon_mib(), 1),
            "anon_peak_mib": peak.stop(),
            "sentences_per_s_batch1": batch1,
            "sentences_per_s_batch16": batch16,
            "beam": score(beam_hyps, refs),
            "greedy": score(greedy, refs),
            "examples": [[sources[i], beam_hyps[i], refs[i]] for i in (0, 7, 42)],
            **vram_peak(),
            **cgroup_facts(),
        }
    )


# ---- tune (K8) ----


def batches(pairs: list[tuple[str, str]], size: int, epoch: int) -> list[list[tuple[str, str]]]:
    order = list(pairs)
    random.Random(SEED * 1000 + epoch).shuffle(order)
    return [order[i : i + size] for i in range(0, len(order), size)]


def encode(tokenizer: Any, chunk: list[tuple[str, str]], device: torch.device) -> dict[str, Any]:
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
    torch.manual_seed(SEED)
    train = iitb_sample(args.pairs)
    pairs, _ = test_pairs("iitb", args.eval)
    sources, refs = [s for s, _ in pairs], [t for _, t in pairs]
    after_data = round(anon_mib(), 1)
    peak = AnonPeak()
    model, tokenizer, load_s = load_marian("opus-mt-en-hi", "cuda", torch.float32)
    beams = int(model.generation_config.num_beams or 1)
    base = score(translate(model, tokenizer, sources, 16, beams), refs)
    total = sum(p.numel() for p in model.parameters())
    if args.method == "lora":
        from peft import LoraConfig, get_peft_model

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
    steps = 0
    for epoch in range(args.epochs):
        for chunk in batches(train, args.batch, epoch):
            t = time.perf_counter()
            loss = model(**encode(tokenizer, chunk, device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            sync()
            step_times.append(time.perf_counter() - t)
            losses.append(float(loss))
            steps += 1
            if steps % 200 == 0:
                print(f"step {steps} loss {sum(losses[-200:]) / 200:.4f}", flush=True)
    train_vram = vram_peak()
    model.eval()
    tuned_hyps = translate(model, tokenizer, sources, 16, beams)
    tuned = score(tuned_hyps, refs)
    TMP.mkdir(parents=True, exist_ok=True)
    folder = TMP / args.method
    t = time.perf_counter()
    model.save_pretrained(folder)
    save_s = round(time.perf_counter() - t, 2)
    saved = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    record(
        {
            "mode": "tune",
            "method": args.method,
            "rank": args.rank if args.method == "lora" else None,
            "lr": args.lr,
            "pairs": len(train),
            "epochs": args.epochs,
            "batch": args.batch,
            "steps": steps,
            "params_total": total,
            "params_trainable": sum(p.numel() for p in trainable),
            "load_s": load_s,
            "step_s_median": round(sorted(step_times)[len(step_times) // 2], 4),
            "train_minutes": round(sum(step_times) / 60, 1),
            "loss_first_200": round(sum(losses[:200]) / 200, 4),
            "loss_last_200": round(sum(losses[-200:]) / 200, 4),
            "eval_pairs": len(pairs),
            "base": base,
            "tuned": tuned,
            "saved_mib": round(saved / 2**20, 1),
            "save_s": save_s,
            "anon_after_data_mib": after_data,
            "anon_peak_mib": peak.stop(),
            "examples": [[sources[i], tuned_hyps[i], refs[i]] for i in (0, 7, 42)],
            **train_vram,
            **cgroup_facts(),
        }
    )


# ---- scratch (K9) ----


class TinySeq2Seq(nn.Module):
    """A small pre-norm Transformer encoder–decoder with tied embeddings (spike only)."""

    def __init__(self, vocab: int, pad: int, width: int, layers: int, heads: int) -> None:
        super().__init__()
        self.pad = pad
        self.embed = nn.Embedding(vocab, width, padding_idx=pad)
        self.position = nn.Embedding(512, width)
        # Tied with the output layer, so N(0, 1/width), not PyTorch's N(0, 1): the first run
        # started at a loss of 132 and never learned (S-17).
        nn.init.normal_(self.embed.weight, std=width**-0.5)
        nn.init.normal_(self.position.weight, std=0.02)
        with torch.no_grad():
            self.embed.weight[pad].zero_()
        self.core = nn.Transformer(
            width,
            heads,
            layers,
            layers,
            4 * width,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.out = nn.Linear(width, vocab, bias=False)
        self.out.weight = self.embed.weight
        self.scale = math.sqrt(width)

    def _in(self, ids: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(ids.shape[1], device=ids.device)
        return self.embed(ids) * self.scale + self.position(pos)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        causal = nn.Transformer.generate_square_subsequent_mask(
            tgt_in.shape[1], device=src.device, dtype=torch.bool
        )
        h = self.core(
            self._in(src),
            self._in(tgt_in),
            tgt_mask=causal,
            src_key_padding_mask=src == self.pad,
            # MarianMT starts the decoder with the pad token, so position 0 is never padding:
            # masking it (the second try did) leaves the first step nothing to attend to.
            tgt_key_padding_mask=torch.cat(
                [torch.zeros_like(tgt_in[:, :1], dtype=torch.bool), tgt_in[:, 1:] == self.pad],
                dim=1,
            ),
            memory_key_padding_mask=src == self.pad,
            tgt_is_causal=True,
        )
        return self.out(h)

    @torch.inference_mode()
    def greedy(self, src: torch.Tensor, start: int, eos: int, max_len: int) -> torch.Tensor:
        out = torch.full((src.shape[0], 1), start, dtype=torch.long, device=src.device)
        done = torch.zeros(src.shape[0], dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            nxt = self(src, out)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, self.pad), nxt)
            out = torch.cat([out, nxt[:, None]], dim=1)
            done |= nxt == eos
            if bool(done.all()):
                break
        return out[:, 1:]


def scratch(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODELS / "opus-mt-en-hi" / REVISION["opus-mt-en-hi"])
    pad, eos = int(tokenizer.pad_token_id), int(tokenizer.eos_token_id)
    train = iitb_sample(args.pairs)
    pairs, _ = test_pairs("iitb", args.eval)
    device = torch.device("cuda")
    peak = AnonPeak()
    model = TinySeq2Seq(len(tokenizer), pad, args.width, args.layers, args.heads).to(device)
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98))
    total_steps = args.epochs * math.ceil(len(train) / args.batch)
    warmup = min(400, total_steps // 10)

    def lr_at(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_at)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1)
    torch.cuda.reset_peak_memory_stats()
    step_times: list[float] = []
    losses: list[float] = []
    for epoch in range(args.epochs):
        model.train()
        for chunk in batches(train, args.batch, epoch):
            t = time.perf_counter()
            enc = encode(tokenizer, chunk, device)
            labels = enc["labels"]
            shifted = labels[:, :-1].clone()
            shifted[shifted == -100] = pad
            tgt_in = torch.cat([torch.full_like(labels[:, :1], pad), shifted], dim=1)
            logits = model(enc["input_ids"], tgt_in)
            loss = loss_fn(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            sync()
            step_times.append(time.perf_counter() - t)
            losses.append(float(loss))
        print(f"epoch {epoch + 1} loss {sum(losses[-200:]) / 200:.4f}", flush=True)
    train_vram = vram_peak()
    model.eval()
    sources, refs = [s for s, _ in pairs], [t for _, t in pairs]
    hyps: list[str] = []
    for start in range(0, len(sources), 32):
        enc = tokenizer(
            sources[start : start + 32],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).to(device)
        ids = model.greedy(enc["input_ids"], pad, eos, 160)
        hyps += tokenizer.batch_decode(ids, skip_special_tokens=True)
    record(
        {
            "mode": "scratch",
            "width": args.width,
            "layers": args.layers,
            "heads": args.heads,
            "vocab": len(tokenizer),
            "params": params,
            "params_embedding": model.embed.weight.numel(),
            "pairs": len(train),
            "epochs": args.epochs,
            "batch": args.batch,
            "steps": len(step_times),
            "step_s_median": round(sorted(step_times)[len(step_times) // 2], 4),
            "train_minutes": round(sum(step_times) / 60, 1),
            "loss_first_200": round(sum(losses[:200]) / 200, 4),
            "loss_last_200": round(sum(losses[-200:]) / 200, 4),
            "eval_pairs": len(pairs),
            "greedy": score(hyps, refs),
            "anon_peak_mib": peak.stop(),
            "examples": [[sources[i], hyps[i], refs[i]] for i in (0, 7, 42)],
            **train_vram,
            **cgroup_facts(),
        }
    )


# ---- inproc (K5, as inference would hold it) ----


def mark(steps: dict[str, float], name: str) -> None:
    """One step's anonymous memory, printed at once so a kill still shows how far it got."""
    steps[name] = round(anon_mib(), 1)
    print(f"step {name} anon {steps[name]} MiB cgroup {cgroup_facts()}", flush=True)


def inproc(args: argparse.Namespace) -> None:
    """What ``inference`` would go through, in one process under its 1,550 MiB limit: its
    imports, the RAG embedder, a Florence-2 caption (then released, as the holder does),
    then MarianMT loaded fp16 on the card and 500 translations."""
    from PIL import Image

    import stratal.inference.__main__  # noqa: F401  (inference's imports)
    from stratal.core.settings import get_settings
    from stratal.inference.captions import MAX_NEW_TOKENS, TASK
    from stratal.inference.holder import CAPTIONER
    from stratal.inference.rag import Retriever
    from stratal.label.hf import load_captioner

    settings = get_settings()
    steps: dict[str, float] = {"start": round(anon_mib(), 1)}
    peak = AnonPeak()
    Retriever(engine=get_engine(), data_dir=settings.data_dir).embed_many(["warm up", "bonjour"])
    mark(steps, "after_embedder")
    captioner = load_captioner(
        CAPTIONER,
        settings.data_dir / "models",
        dtype="fp16",
        task=TASK,
        max_new_tokens=MAX_NEW_TOKENS,
    )
    image = Image.open("/data/reports/34/grid.jpg").convert("RGB")
    caption = captioner.caption([image])[0]
    mark(steps, "after_caption")
    captioner.close()
    del captioner
    torch.cuda.empty_cache()
    mark(steps, "after_release")
    pairs, _ = test_pairs("iitb", args.pairs)
    sources, refs = [s for s, _ in pairs], [t for _, t in pairs]
    model, tokenizer, load_s = load_marian("opus-mt-en-hi", "cuda", torch.float16)
    mark(steps, "after_marian_load")
    hyps = translate(model, tokenizer, sources, 16, 4)
    mark(steps, "after_translate")
    record(
        {
            "mode": "inproc",
            "caption": caption,
            "load_s": load_s,
            "pairs": len(pairs),
            "beam": score(hyps, refs),
            "anon_steps_mib": steps,
            "anon_peak_mib": peak.stop(),
            **vram_peak(),
            **cgroup_facts(),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("serve")
    p.add_argument("--model", default="opus-mt-en-hi", choices=sorted(REVISION))
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    p.add_argument("--set", default="iitb", choices=["iitb", "opus-kn"])
    p.add_argument("--pairs", type=int, default=500)
    p.add_argument("--libs-first", action="store_true")
    p = sub.add_parser("tune")
    p.add_argument("--method", default="lora", choices=["lora", "full"])
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--pairs", type=int, default=50_000)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--eval", type=int, default=500)
    p = sub.add_parser("scratch")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--pairs", type=int, default=50_000)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--eval", type=int, default=500)
    p = sub.add_parser("inproc")
    p.add_argument("--pairs", type=int, default=500)
    args = parser.parse_args()
    run = {"serve": serve, "tune": tune, "scratch": scratch, "inproc": inproc}[args.mode]
    if args.mode == "serve" and args.device == "cpu":
        run(args)
        return
    with gpu_lease(get_engine(), holder="spike/S-17", wait_s=120):
        # ADR-0006 rule 8: past the cap PyTorch raises out-of-memory instead of letting the
        # Windows driver spill silently into shared memory (the first tune runs did).
        set_vram_cap(0.85)
        run(args)


if __name__ == "__main__":
    main()
