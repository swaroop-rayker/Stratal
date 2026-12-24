# pyright: basic, reportMissingImports=false
# A bundle's entry point; it runs on Kaggle or Colab, where stratal_lora/ sits beside it.
"""Train this bundle's image LoRA of Stable Diffusion 1.5 (Stratal, IMG-1.4, ADR-0027 rule 5).

    pip install -r requirements.txt
    python run.py            # first run
    python run.py --resume   # after a disconnect: continues from work/

It checks this folder against manifest.json; downloads SD 1.5's files at the pinned revision
and checks each hash; encodes the images and captions; trains with the bundle's settings and
seed (the same code Stratal trains with locally, in stratal_lora/); and writes output/ and
output.zip: the adapter, its config and result.json. Upload output.zip on Stratal's
Models -> Import LoRA.

``--tiny`` (Stratal's own test) builds a two-block SD from small configs with random weights
instead of downloading anything.
"""

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MIN_TORCH = (2, 5)


def say(message: str) -> None:
    print(message, flush=True)


def fail(message: str) -> None:
    say(f"STOPPED: {message}")
    sys.exit(2)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_oid(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_bundle(manifest: dict) -> None:
    """Rule 5.1: every file the manifest lists, with its size and SHA-256."""
    for item in manifest["files"]:
        path = HERE / item["path"]
        if (
            not path.is_file()
            or path.stat().st_size != item["bytes"]
            or sha256(path) != item["sha256"]
        ):
            fail(f"{item['path']} is missing or changed; unzip the bundle again.")
    say(f"Bundle {manifest['bundle_id']}: {len(manifest['files'])} files checked.")


MIN_TORCHAO = (0, 16)


def _leading_version(text: str) -> tuple[int, ...]:
    """(0, 10, 0) from "0.10.0", "0.17.0+cu128" or "0.16.0.dev1"."""
    parts: list[int] = []
    for piece in text.split("+")[0].split("."):
        digits = "".join(c for c in piece if c.isdigit()) if piece[:1].isdigit() else ""
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def check_packages(version_of=None) -> None:
    """Packages the platform ships that break the pinned ones (S-16, 2026-12-09).

    Colab ships torchao 0.10.0; PEFT 0.21.3 raises when an installed torchao is older than
    0.16, as soon as a LoRA layer is made, although the LoRA never uses torchao. Say so in one
    line, with the fix, before anything is downloaded. Nothing is uninstalled here: the
    runtime is the owner's.
    """
    from importlib import metadata

    lookup = version_of or metadata.version
    try:
        found = lookup("torchao")
    except metadata.PackageNotFoundError:
        return
    if _leading_version(found) < MIN_TORCHAO:
        fail(
            f"torchao {found} is installed and too old for PEFT (it needs 0.16 or later, "
            "and this run does not use it). Run `pip uninstall -y torchao`, then run.py again."
        )


def check_platform() -> str:
    """PyTorch is the platform's own (rule 6); 8-bit AdamW must run on its GPU (rule 5)."""
    import torch

    version = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if version < MIN_TORCH:
        fail(f"PyTorch {torch.__version__} is too old; this needs 2.5 or later.")
    if not torch.cuda.is_available():
        fail("No CUDA GPU. Choose a GPU accelerator (a T4) and run again.")
    try:
        import bitsandbytes as bnb

        probe = torch.nn.Parameter(torch.zeros(64, device="cuda"))
        optimizer = bnb.optim.AdamW8bit([probe], lr=1e-3)
        probe.grad = torch.ones_like(probe)
        optimizer.step()
    except Exception as error:
        fail(f"8-bit AdamW cannot run on this GPU ({error}). Pick a T4 and run again.")
    return torch.cuda.get_device_name(0)


def download_base(manifest: dict, folder: Path) -> Path:
    """Rule 5.2: SD 1.5's files at the pinned revision, each hash checked."""
    from huggingface_hub import hf_hub_download

    base = manifest["base"]
    for item in base["files"]:
        target = folder / item["path"]
        if not target.is_file() or target.stat().st_size != item["size"]:
            say(f"Downloading {item['path']} ({item['size'] / 2**20:.0f} MB)")
            hf_hub_download(
                base["repo_id"], item["path"], revision=base["revision"], local_dir=folder
            )
        ok = (
            sha256(target) == item["sha256"]
            if item.get("sha256")
            else git_oid(target) == item["git_oid"]
        )
        if not ok:
            fail(
                f"{item['path']} does not match the pinned revision; delete {folder} and run again."
            )
    say(f"SD 1.5 at {base['revision'][:7]}: {len(base['files'])} files checked.")
    return folder


def tiny_base(folder: Path) -> Path:
    """A two-block SD 1.5 with random weights and a byte-level tokenizer: no download."""
    import torch
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel

    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    chars = [chr(c) for c in range(33, 127)]
    vocab = {
        t: i
        for i, t in enumerate(
            [*chars, *(c + "</w>" for c in chars), "<|startoftext|>", "<|endoftext|>"]
        )
    }
    (folder / "tokenizer").mkdir(exist_ok=True)
    (folder / "tokenizer" / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (folder / "tokenizer" / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    (folder / "tokenizer" / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "CLIPTokenizer",
                "model_max_length": 77,
                "unk_token": "<|endoftext|>",
                "bos_token": "<|startoftext|>",
                "eos_token": "<|endoftext|>",
                "pad_token": "<|endoftext|>",
            }
        ),
        encoding="utf-8",
    )
    text = CLIPTextModel(
        CLIPTextConfig(
            vocab_size=len(vocab),
            hidden_size=32,
            intermediate_size=37,
            num_attention_heads=4,
            num_hidden_layers=2,
            max_position_embeddings=77,
            bos_token_id=vocab["<|startoftext|>"],
            eos_token_id=vocab["<|endoftext|>"],
            pad_token_id=vocab["<|endoftext|>"],
        )
    )
    unet = UNet2DConditionModel(
        sample_size=64,
        in_channels=4,
        out_channels=4,
        block_out_channels=(32, 64),
        layers_per_block=1,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=32,
    )
    vae = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        block_out_channels=(32, 32, 32, 32),
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        latent_channels=4,
        layers_per_block=1,
    )
    for name, model in (("text_encoder", text), ("unet", unet), ("vae", vae)):
        model.to(torch.float16).save_pretrained(
            folder / name, variant="fp16", safe_serialization=True
        )
    DDPMScheduler(
        beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012
    ).save_pretrained(folder / "scheduler")
    say("Built a tiny SD 1.5 with random weights (--tiny).")
    return folder


def encode(base: Path, manifest: dict, captions: dict[str, str]) -> tuple:
    """Rule 5.3: the images and captions, as Stratal's encode stage does."""
    import torch
    from stratal_lora.encode import encode_captions, encode_images, load_encoders
    from stratal_lora.lora_train import EncodedSet

    vae, text, tokenizer = load_encoders(base)
    sets = []
    for part in ("images", "validation"):
        files = sorted((HERE / part).glob("*.jpg"), key=lambda p: int(p.stem))
        mean, std, _ = encode_images(vae, files, manifest["config"]["size"])
        hidden = encode_captions(text, tokenizer, [captions[f"{part}/{p.name}"] for p in files])
        sets.append(EncodedSet(mean=mean, std=std, hidden=hidden))
        say(f"Encoded {len(files)} {'training' if part == 'images' else 'validation'} images.")
    del vae, text
    torch.cuda.empty_cache()
    return sets[0], sets[1]


def train(base: Path, manifest: dict, sets: tuple, work: Path, resume: bool) -> dict:
    """Rule 5.4: ADR-0026 rules 12–15, as the lora stage runs them, checkpointing in work/."""
    from peft.utils import get_peft_model_state_dict
    from stratal_lora import lora_checkpoint
    from stratal_lora.lora_plan import lr_factor, next_boundary
    from stratal_lora.lora_state import LoraSettings, LoraTrainingState
    from stratal_lora.lora_train import train_lora_steps, validation_loss

    config = manifest["config"]
    train_set, validation = sets
    per_epoch = train_set.rows // config["batch_size"]
    total = (per_epoch * config["epochs"] // config["accumulate"]) * config["accumulate"]
    if total == 0:
        fail("Too few training images for one update; export again with a smaller batch.")
    settings = LoraSettings(
        rank=config["rank"],
        alpha=config["alpha"],
        learning_rate=config["learning_rate"],
        weight_decay=config["weight_decay"],
        seed=config["seed"],
        targets=tuple(manifest["adapter"]["target_modules"]),
        vram_fraction=0.85,
    )
    state = LoraTrainingState(base, settings, batch_size=config["batch_size"])
    opened = state.open()
    parent = manifest.get("parent")
    if parent:  # ADR-0026 Addendum A4: continue that adapter; its hash was checked above
        import torch
        from peft.utils import set_peft_model_state_dict
        from safetensors.torch import load_file

        weights = load_file(str(Path(__file__).parent / parent["file"]), device="cuda")
        loaded = set_peft_model_state_dict(
            opened.unet, {k: v.to(torch.float32) for k, v in weights.items()}
        )
        missing = [k for k in loaded.missing_keys if "lora_" in k]
        if loaded.unexpected_keys or missing:
            fail(f"The adapter {parent['version_id']} does not fit this LoRA's rank and targets.")
        say(f"Continuing the adapter {parent['version_id']}.")
    folder = work / "checkpoints"
    step = update = 0
    history: list[dict] = []
    latest = lora_checkpoint.latest(folder) if resume else None
    if latest is not None:
        meta = lora_checkpoint.restore(latest, opened)
        if meta.get("bundle_id") != manifest["bundle_id"]:
            fail("work/ holds another bundle's checkpoints; delete it and run again.")
        step, update, history = int(meta["step"]), int(meta["update"]), list(meta["history"])
        say(f"Resuming at step {step:,} of {total:,}.")
    if not history:
        opened.unet.disable_adapters()
        base_val = validation_loss(opened, validation, seed=config["seed"])
        opened.unet.enable_adapters()
        history.append({"step": 0, "val_loss": round(base_val, 6), "base": True})
        say(f"Validation loss of the base: {base_val:.4f}")
    updates_total = total // config["accumulate"]
    every = [config["validate_every_steps"], config["checkpoint_every_steps"]]
    shown = [time.monotonic()]

    def on_update(report: object) -> None:
        if time.monotonic() - shown[0] > 30:
            shown[0] = time.monotonic()
            say(f"Step {report.step + 1:,}/{total:,} · loss {report.loss:.4f}")  # type: ignore[attr-defined]

    def lr_at(u: int) -> float:
        return config["learning_rate"] * lr_factor(
            u, total=updates_total, warmup=config["warmup_steps"], schedule=config["schedule"]
        )

    while step < total:
        end = next_boundary(step, total, config["accumulate"], every)
        done = train_lora_steps(
            opened,
            train_set,
            step,
            end,
            batch_size=config["batch_size"],
            accumulate=config["accumulate"],
            seed=config["seed"],
            lr_at=lr_at,
            on_update=on_update,
            should_stop=lambda: False,
        )
        step, update = done.next_step, update + done.updates
        if step < total and step % config["validate_every_steps"] == 0:
            value = validation_loss(opened, validation, seed=config["seed"])
            history.append({"step": step, "val_loss": round(value, 6)})
            say(f"Validation loss {value:.4f} at step {step:,}")
        if step < total and step % config["checkpoint_every_steps"] == 0:
            lora_checkpoint.save(
                folder,
                opened,
                step=step,
                update=update,
                history=history,
                extra={"bundle_id": manifest["bundle_id"]},
            )
            say(f"Checkpoint at step {step:,} (work/checkpoints)")
    final = validation_loss(opened, validation, seed=config["seed"])
    history.append({"step": step, "val_loss": round(final, 6)})
    say(f"Validation loss {final:.4f} after {step:,} steps (base {history[0]['val_loss']:.4f})")
    tensors = {
        k: v.detach().cpu().contiguous() for k, v in get_peft_model_state_dict(opened.unet).items()
    }
    state.close()
    return {"tensors": tensors, "steps": step, "history": history, "val_loss": final}


def write_output(manifest: dict, result: dict, out: Path, gpu: str, seconds: float) -> Path:
    """Rule 5.5 and 5.6: output/ and output.zip."""
    import diffusers
    import peft
    import torch
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    expected = manifest["adapter"]
    save_file(result["tensors"], str(out / "adapter_model.safetensors"))
    (out / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": expected["rank"],
                "lora_alpha": expected["alpha"],
                "target_modules": expected["target_modules"],
                "init_lora_weights": "gaussian",
                "base_model_name_or_path": manifest["base"]["model"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "result.json").write_text(
        json.dumps(
            {
                "bundle_id": manifest["bundle_id"],
                "steps": result["steps"],
                "history": result["history"],
                "base_val_loss": result["history"][0]["val_loss"],
                "val_loss": round(result["val_loss"], 6),
                "gpu": gpu,
                "seconds": round(seconds, 1),
                "versions": {
                    "torch": torch.__version__,
                    "diffusers": diffusers.__version__,
                    "peft": peft.__version__,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    archive = out.parent / "output.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in ("adapter_model.safetensors", "adapter_config.json", "result.json"):
            bundle.write(out / name, name)
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE / "output", help="where output/ goes")
    parser.add_argument("--work", type=Path, default=HERE / "work", help="the base and checkpoints")
    parser.add_argument("--resume", action="store_true", help="continue from work/checkpoints")
    parser.add_argument(
        "--tiny", action="store_true", help="Stratal's test: a tiny random SD, no download"
    )
    args = parser.parse_args()
    started = time.monotonic()
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    check_bundle(manifest)
    check_packages()
    gpu = check_platform()
    say(f"GPU: {gpu}")
    base = (
        tiny_base(args.work / "base-tiny")
        if args.tiny
        else download_base(manifest, args.work / "base")
    )
    captions = {}
    for line in (HERE / "captions.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        captions[row["file"]] = row["caption"]
    sets = encode(base, manifest, captions)
    result = train(base, manifest, sets, args.work, args.resume)
    archive = write_output(manifest, result, args.out, gpu, time.monotonic() - started)
    say(
        f"Done. Upload {archive.name} on Stratal: Models -> Import LoRA, "
        f"bundle {manifest['bundle_id']}."
    )


if __name__ == "__main__":
    main()
