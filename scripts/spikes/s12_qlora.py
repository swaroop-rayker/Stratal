# pyright: basic, reportMissingImports=false
"""Spike S-12: does QLoRA of Qwen3-1.7B fit this laptop? (M13b, LLM-5.1)

Each mode runs in a fresh ``worker-gpu`` container, so ``memory.peak`` is that mode's own
peak under the service's 2,650 MiB limit, and process exit is the unload (ADR-0006 rule 1).

- ``load``: the 4-bit load alone: host memory (cgroup peak, anonymous RSS) and VRAM.
- ``train --seq N --rank R``: a LoRA on every linear layer of the 4-bit base, gradient
  checkpointing, bnb's 8-bit AdamW, sequences packed to exactly N tokens (the worst case),
  the largest batch of 4, 2, 1 that fits. Step time, VRAM, host memory, adapter size, a
  checkpoint of adapter and optimizer as safetensors and JSON, and a resume that must give
  the same weights.
- ``template``: the pairs' adapter (``qwen_chat_format``) against the tokenizer's own
  chat template, with thinking off.

Holds the GPU lease for its run, so ``inference`` gives the card back first.

    docker compose --profile gpu run --rm -v ./src:/app/src:ro -v ./scripts:/app/scripts:ro \
        -v ./sources/dolly15k:/dolly:ro -v ./docs/spikes:/out \
        worker-gpu python scripts/spikes/s12_qlora.py train --seq 512 --rank 8
"""

import argparse
import json
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from stratal.data.corpus import chat_messages, qwen_chat_format
from stratal.db.engine import get_engine
from stratal.label.hf import set_vram_cap
from stratal.runtime.gpu_lease import gpu_lease

MODEL = Path("/data/models/qwen3-1.7b/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")
DOLLY = Path("/dolly/databricks-dolly-15k.jsonl")
OUT = Path("/out/S-12-results.jsonl")
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
CONTEXT_MIB = 90.0  # ADR-0006 rule 9: the CUDA context, which PyTorch does not count


def cgroup_peak_mib() -> float:
    for name in ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        path = Path(name)
        if path.exists():
            return int(path.read_text().split()[0]) / 2**20
    return float("nan")


def anon_mib() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("RssAnon"):
            return int(line.split()[1]) / 1024
    return float("nan")


class AnonPeak:
    """Samples the process's anonymous memory every 50 ms: what the job itself holds, apart
    from the page cache the cgroup also counts (and reclaims at its limit)."""

    def __init__(self) -> None:
        import threading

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
    """The cgroup's peak, how often it hit its limit, OOM kills, and its anonymous memory."""
    root = Path("/sys/fs/cgroup")
    events = dict(
        line.split() for line in (root / "memory.events").read_text().splitlines() if line
    )
    stat = dict(line.split() for line in (root / "memory.stat").read_text().splitlines() if line)
    return {
        "cgroup_peak_mib": round(cgroup_peak_mib(), 1),
        "cgroup_limit_hits": int(events.get("max", 0)),
        "cgroup_oom_kills": int(events.get("oom_kill", 0)),
        "cgroup_anon_now_mib": round(int(stat["anon"]) / 2**20, 1),
        "cgroup_file_now_mib": round(int(stat["file"]) / 2**20, 1),
    }


def vram() -> dict[str, float]:
    import pynvml

    pynvml.nvmlInit()
    used = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).used / 2**20
    return {
        "allocated_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "reserved_peak_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "nfr1_mib": round(torch.cuda.max_memory_reserved() / 2**20 + CONTEXT_MIB, 1),
        "nvml_used_now_mib": round(used, 1),
    }


def record(entry: dict[str, Any]) -> None:
    entry = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **entry}
    print(json.dumps(entry, indent=2), flush=True)
    with OUT.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def load_model():
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16
    )
    return model, time.perf_counter() - started


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL)


def dolly_texts(limit: int, seed: int = 12) -> list[str]:
    rows = [json.loads(line) for line in DOLLY.read_text(encoding="utf-8").splitlines() if line]
    random.Random(seed).shuffle(rows)
    texts = []
    for row in rows[:limit]:
        record_ = {
            "instruction": row["instruction"],
            "input": row["context"],
            "output": row["response"],
        }
        texts.append(qwen_chat_format(chat_messages(record_)))
    return texts


def packed_batches(tok, seq: int, batch: int, count: int) -> list[torch.Tensor]:
    """``count`` batches of exactly ``seq`` tokens each row, packed from dolly pairs."""
    ids: list[int] = []
    for text in dolly_texts(4000):
        ids.extend(tok(text, add_special_tokens=False)["input_ids"])
        if len(ids) >= seq * batch * count:
            break
    flat = torch.tensor(ids[: seq * batch * count]).view(count, batch, seq)
    return [flat[i] for i in range(count)]


def mode_load() -> None:
    with gpu_lease(get_engine(), holder="spike/S-12", wait_s=120):
        set_vram_cap(0.85)
        before = anon_mib()
        sampler = AnonPeak()
        model, seconds = load_model()
        footprint = model.get_memory_footprint() / 2**20
        record(
            {
                "mode": "load",
                "load_s": round(seconds, 1),
                "footprint_mib": round(footprint, 1),
                "anon_before_mib": round(before, 1),
                "anon_after_mib": round(anon_mib(), 1),
                "anon_peak_mib": sampler.stop(),
                **cgroup_facts(),
                **vram(),
            }
        )


def flatten_optimizer(opt) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """The optimizer's state as safetensors (tensors) and JSON (the rest), never pickle.
    bnb nests its quantised state one dict deeper, so keys are paths joined by "/"."""
    state = opt.state_dict()
    tensors: dict[str, torch.Tensor] = {}
    scalars: dict[str, Any] = {}

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, torch.Tensor):
            tensors[prefix] = value.detach().contiguous().cpu()
        elif isinstance(value, dict):
            for key, inner in value.items():
                walk(f"{prefix}/{key}", inner)
        else:
            scalars[prefix] = value

    for index, values in state["state"].items():
        walk(str(index), values)
    return tensors, {"param_groups": state["param_groups"], "scalars": scalars}


def unflatten_optimizer(tensors: dict[str, torch.Tensor], other: dict[str, Any]) -> dict[str, Any]:
    state: dict[int, dict[str, Any]] = {}
    for path, value in [*tensors.items(), *other["scalars"].items()]:
        index, *keys = path.split("/")
        node = state.setdefault(int(index), {})
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return {"state": state, "param_groups": other["param_groups"]}


def mode_train(
    seq: int, rank: int, steps: int, eval_texts: int, batch: int | None, upcast: bool
) -> None:
    import bitsandbytes as bnb
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

    with gpu_lease(get_engine(), holder="spike/S-12", wait_s=120):
        set_vram_cap(0.85)
        torch.manual_seed(12)
        sampler = AnonPeak()
        model, load_s = load_model()
        embed = model.get_input_embeddings().weight
        tied = model.get_output_embeddings().weight.data_ptr() == embed.data_ptr()
        if upcast:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        else:
            # Keep the frozen embeddings and norms in bf16; only LoRA's weights are fp32.
            for p in model.parameters():
                p.requires_grad_(False)
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            model.enable_input_require_grads()
        embed_dtype = str(model.get_input_embeddings().weight.dtype)
        model.config.use_cache = False
        config = LoraConfig(
            r=rank,
            lora_alpha=2 * rank,
            lora_dropout=0.0,
            target_modules=TARGETS,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, config)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        params = [p for p in model.parameters() if p.requires_grad]
        tok = tokenizer()

        def make_opt():
            return bnb.optim.AdamW8bit(params, lr=2e-4, weight_decay=0.0)

        def step(opt, batch: torch.Tensor) -> float:
            batch = batch.to("cuda")
            loss = model(input_ids=batch, labels=batch).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            return float(loss.detach())

        chosen = None
        for batch_size in (batch,) if batch else (4, 2, 1):
            torch.cuda.reset_peak_memory_stats()
            try:
                opt = make_opt()
                trial = packed_batches(tok, seq, batch_size, 2)
                for b in trial:
                    step(opt, b)
                chosen = batch_size
                break
            except torch.OutOfMemoryError:
                del opt
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                record(
                    {
                        "mode": "train",
                        "seq": seq,
                        "rank": rank,
                        "batch": batch_size,
                        "upcast": upcast,
                        "oom": True,
                    }
                )
        if chosen is None:
            record({"mode": "train", "seq": seq, "rank": rank, "upcast": upcast, "fits": False})
            return

        batches = packed_batches(tok, seq, chosen, steps + 4)
        torch.cuda.reset_peak_memory_stats()
        losses: list[float] = []
        times: list[float] = []
        for i, b in enumerate(batches[:steps]):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            losses.append(step(opt, b))
            torch.cuda.synchronize()
            if i >= 2:
                times.append(time.perf_counter() - t0)
        measured = vram()

        # Checkpoint: adapter + optimizer as safetensors, everything else JSON (NFR-8).
        folder = Path(tempfile.mkdtemp(prefix="s12-"))
        t0 = time.perf_counter()
        adapter = {
            k: v.detach().contiguous().cpu() for k, v in get_peft_model_state_dict(model).items()
        }
        save_file(adapter, str(folder / "adapter.safetensors"))
        opt_tensors, opt_other = flatten_optimizer(opt)
        save_file(opt_tensors, str(folder / "optimizer.safetensors"))
        (folder / "optimizer.json").write_text(json.dumps(opt_other))
        save_s = time.perf_counter() - t0
        sizes = {p.name: round(p.stat().st_size / 2**20, 2) for p in folder.iterdir()}

        # Resume: two more steps straight on, then again from the checkpoint; same weights?
        tail = batches[steps : steps + 2]
        straight_losses = [step(opt, b) for b in tail]
        straight = {
            k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()
        }
        saved_adapter = load_file(str(folder / "adapter.safetensors"))
        saved_opt = load_file(str(folder / "optimizer.safetensors"))
        saved_other = json.loads((folder / "optimizer.json").read_text())

        def resume_once() -> tuple[list[float], dict[str, torch.Tensor], Any, float, bool, float]:
            nonlocal opt
            result = set_peft_model_state_dict(model, saved_adapter)
            now = get_peft_model_state_dict(model)
            adapter_diff = max(
                float((saved_adapter[k] - now[k].detach().cpu()).abs().max()) for k in saved_adapter
            )
            opt = make_opt()
            opt.load_state_dict(unflatten_optimizer(saved_opt, saved_other))
            again, _ = flatten_optimizer(opt)
            keys_equal = sorted(again) == sorted(saved_opt)
            opt_diff = (
                max(float((again[k].float() - saved_opt[k].float()).abs().max()) for k in saved_opt)
                if keys_equal
                else float("nan")
            )
            losses_ = [step(opt, b) for b in tail]
            weights = {
                k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()
            }
            return losses_, weights, result, adapter_diff, keys_equal, opt_diff

        def compare(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, float]:
            diffs = torch.cat([(a[k] - b[k]).abs().flatten() for k in a])
            return {
                "max": float(diffs.max()),
                "mean": float(diffs.mean()),
                "share_over_1e-3": float((diffs > 1e-3).float().mean()),
            }

        (
            resumed_losses,
            resumed,
            load_result,
            adapter_reload_diff,
            opt_reload_keys_equal,
            opt_reload_diff,
        ) = resume_once()
        control_losses, control, *_ = resume_once()
        resume = {
            "unexpected_keys": len(getattr(load_result, "unexpected_keys", []) or []),
            "adapter_reload_diff": adapter_reload_diff,
            "opt_reload_keys_equal": opt_reload_keys_equal,
            "opt_reload_diff": opt_reload_diff,
            "straight_losses": [round(x, 5) for x in straight_losses],
            "resumed_losses": [round(x, 5) for x in resumed_losses],
            "control_losses": [round(x, 5) for x in control_losses],
            "straight_vs_resumed": compare(straight, resumed),
            "resumed_vs_control": compare(resumed, control),
        }

        # Held-out loss on unseen pairs, unpacked, before any training is not available here
        # (the adapter has moved); report the trained adapter's and the base's with it off.
        held = dolly_texts(4000)[-eval_texts:]

        def held_out() -> float:
            model.eval()
            total, count = 0.0, 0
            with torch.no_grad():
                for text in held:
                    ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"][
                        :, :seq
                    ].cuda()
                    out = model(input_ids=ids, labels=ids)
                    total += float(out.loss) * (ids.shape[1] - 1)
                    count += ids.shape[1] - 1
            model.train()
            return total / count

        with model.disable_adapter():
            base_loss = held_out()
        adapter_loss = held_out()

        mean = sum(times) / len(times)
        record(
            {
                "mode": "train",
                "seq": seq,
                "rank": rank,
                "batch": chosen,
                "fits": True,
                "upcast": upcast,
                "tied_embeddings": tied,
                "embed_dtype": embed_dtype,
                "load_s": round(load_s, 1),
                "trainable_params": trainable,
                "steps_timed": len(times),
                "step_s_mean": round(mean, 3),
                "step_s_max": round(max(times), 3),
                "tokens_per_s": round(seq * chosen / mean, 1),
                "loss_first": round(losses[0], 4),
                "loss_last": round(losses[-1], 4),
                "held_out_texts": eval_texts,
                "held_out_base": round(base_loss, 4),
                "held_out_adapter": round(adapter_loss, 4),
                "checkpoint_files_mib": sizes,
                "checkpoint_save_s": round(save_s, 2),
                "resume": resume,
                "anon_peak_mib": sampler.stop(),
                **cgroup_facts(),
                **measured,
            }
        )


def mode_template() -> None:
    tok = tokenizer()
    row = {"instruction": "Name a primary colour.", "input": "", "output": "Red."}
    messages = chat_messages(row)
    ours = qwen_chat_format(messages)
    theirs = tok.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    record({"mode": "template", "equal": ours == theirs, "ours": ours, "theirs": theirs})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["load", "train", "template"])
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--eval-texts", type=int, default=50)
    parser.add_argument("--batch", type=int, default=None, help="one batch size, else 4, 2, 1")
    parser.add_argument("--no-upcast", action="store_true", help="keep embeddings in bf16")
    args = parser.parse_args()
    if args.mode == "load":
        mode_load()
    elif args.mode == "train":
        mode_train(args.seq, args.rank, args.steps, args.eval_texts, args.batch, not args.no_upcast)
    else:
        mode_template()


if __name__ == "__main__":
    main()
