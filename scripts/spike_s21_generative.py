"""Spike S-21: Measure GAN, gen_encode, DiT, and UNet VRAM, RssAnon, throughput & convergence.

Run inside worker-gpu:
    docker compose run --rm --no-deps -v ./src:/app/src:ro -v ./scripts:/app/scripts:ro \
        worker-gpu python /app/scripts/spike_s21_generative.py
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from stratal.build.arch_templates import build_template, spec_input_shapes
from stratal.build.compile_v2 import compile_graph_v2

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

MB = 2**20


def rss_anon_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return 0.0


def reset_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def vram_stats() -> tuple[float, float]:
    return (
        round(torch.cuda.max_memory_reserved() / MB, 1),
        round(torch.cuda.max_memory_allocated() / MB, 1),
    )


def bench_gan() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for loss_mode, dnorm in [
        ("non-saturating", "batch"),
        ("hinge", "spectral"),
        ("wgan-gp", "none"),
    ]:
        built = build_template(
            "gan",
            {"size": 64, "nz": 128, "ngf": 64, "ndf": 64, "dnorm": dnorm, "loss": loss_mode},
        )
        assert built.spec is not None
        for bs in (32, 64):
            reset_cuda()
            mod = compile_graph_v2(built.spec, spec_input_shapes(built.spec)).cuda()
            g_params = [p for n, p in mod.named_parameters() if n.startswith("nodes.g_")]
            d_params = [p for n, p in mod.named_parameters() if n.startswith("nodes.d_")]
            opt_g = torch.optim.Adam(g_params, lr=2e-4, betas=(0.5, 0.999))
            opt_d = torch.optim.Adam(d_params, lr=2e-4, betas=(0.5, 0.999))

            # Warmup + 10 timed steps
            times: list[float] = []
            for step in range(12):
                t0 = time.perf_counter()
                z = torch.randn(bs, 128, device="cuda")
                opt_d.zero_grad(set_to_none=True)
                out = mod({"z": z})
                d_loss = F.relu(1.0 + out["score"]).mean()
                d_loss.backward()
                opt_d.step()

                opt_g.zero_grad(set_to_none=True)
                out2 = mod({"z": z})
                g_loss = -out2["score"].mean()
                g_loss.backward()
                opt_g.step()
                torch.cuda.synchronize()
                if step >= 2:
                    times.append((time.perf_counter() - t0) * 1000.0)

            res_mb, alloc_mb = vram_stats()
            results.append(
                {
                    "family": "gan",
                    "loss": loss_mode,
                    "dnorm": dnorm,
                    "batch_size": bs,
                    "params": built.trainable_parameters,
                    "step_ms": round(sum(times) / len(times), 2),
                    "peak_vram_reserved_mb": res_mb,
                    "peak_vram_alloc_mb": alloc_mb,
                    "rss_anon_mb": rss_anon_mb(),
                }
            )
            del mod, opt_g, opt_d
            reset_cuda()
    return results


def bench_gen_encode() -> dict[str, Any]:
    from diffusers import AutoencoderKL
    from transformers import CLIPTextModel, CLIPTokenizerFast

    from stratal.pretrained.catalog import local_path
    from stratal.pretrained.status import models_dir

    data_dir = Path(os.environ.get("STRATAL_DATA_DIR", "/data"))
    sd_dir = local_path(models_dir(data_dir), "sd-1.5")
    clip_dir = local_path(models_dir(data_dir), "clip-vit-b-32-laion2b")

    reset_cuda()
    t0 = time.perf_counter()
    vae = AutoencoderKL.from_pretrained(
        sd_dir / "vae",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        local_files_only=True,
    ).cuda()
    vae.eval()
    n_imgs = 64
    with torch.no_grad():
        for _ in range(n_imgs // 8):
            imgs = torch.randn(8, 3, 256, 256, device="cuda", dtype=torch.float16)
            _ = vae.encode(imgs).latent_dist.mean * 0.18215
    torch.cuda.synchronize()
    vae_s = time.perf_counter() - t0
    vae_res, vae_alloc = vram_stats()
    vae_rss = rss_anon_mb()
    del vae
    reset_cuda()

    t1 = time.perf_counter()
    tok = CLIPTokenizerFast.from_pretrained(str(clip_dir), local_files_only=True)
    txt = CLIPTextModel.from_pretrained(
        str(clip_dir), torch_dtype=torch.float16, local_files_only=True
    ).cuda()
    txt.eval()
    prompts = ["a red bus driving on a rainy city street"] * 64
    with torch.no_grad():
        inp = tok(
            prompts, padding="max_length", truncation=True, max_length=77, return_tensors="pt"
        )
        _ = txt(input_ids=inp["input_ids"].cuda()).last_hidden_state
    torch.cuda.synchronize()
    clip_s = time.perf_counter() - t1
    clip_res, clip_alloc = vram_stats()
    del txt, tok
    reset_cuda()

    latent_bytes_per_img = 4 * 32 * 32 * 2  # fp16 mean only (or x2 with std)
    text_bytes_per_img = 77 * 512 * 2
    return {
        "n_imgs": n_imgs,
        "vae_img_per_s": round(n_imgs / max(vae_s, 1e-6), 1),
        "vae_peak_vram_reserved_mb": vae_res,
        "vae_peak_vram_alloc_mb": vae_alloc,
        "vae_rss_anon_mb": vae_rss,
        "clip_img_per_s": round(n_imgs / max(clip_s, 1e-6), 1),
        "clip_peak_vram_reserved_mb": clip_res,
        "clip_peak_vram_alloc_mb": clip_alloc,
        "coco1k_latent_mb": round(1000 * latent_bytes_per_img / MB, 1),
        "coco10k_latent_mb": round(7870 * latent_bytes_per_img / MB, 1),
        "coco10k_text_seq_mb": round(7870 * text_bytes_per_img / MB, 1),
    }


def bench_dit() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    # Build pixel-equivalent latent-grid DiT (4x32x32 directly, bypassing frozen VAE stub)
    built = build_template(
        "dit",
        {
            "space": "latent",
            "image": 256,
            "patch": 2,
            "d": 384,
            "layers": 12,
            "heads": 6,
            "ratio": 4,
            "cond": "none",
            "sigma": False,
        },
    )
    assert built.spec is not None
    # Strip frozen VAE nodes so DiT takes 4x32x32 latent directly (as ADR-0032 rule 5)
    from stratal.build.spec_v2 import EdgeV2, GraphSpecV2, InputSpec, OutputSpec

    nodes = [n for n in built.spec.nodes if n.id not in ("venc", "vdec", "vdec_slice")]
    edges = [
        EdgeV2(
            src="x" if e.src == "venc" else e.src,
            src_port=e.src_port,
            dst=e.dst,
            dst_port=e.dst_port,
        )
        for e in built.spec.edges
        if e.dst not in ("venc", "vdec", "vdec_slice") and e.src not in ("vdec", "vdec_slice")
    ]
    latent_spec = GraphSpecV2(
        label="dit_latent",
        inputs={
            "x": InputSpec(kind="image", dims=(4, 32, 32), source="x"),
            "timestep": InputSpec(kind="vector", dims=(1,), source="timestep"),
        },
        outputs={"noise": OutputSpec(source="unpatch", loss="mse", target="noise", metric="rmse")},
        blocks=built.spec.blocks,
        nodes=nodes,
        edges=edges,
    )

    for prec in ("bf16", "fp32"):
        for bs in (16, 32):
            reset_cuda()
            mod = compile_graph_v2(latent_spec, spec_input_shapes(latent_spec)).cuda()
            opt = torch.optim.AdamW(mod.parameters(), lr=3e-4)
            use_amp = prec == "bf16"
            times: list[float] = []
            # Convergence check on fixed structured latent
            x0 = torch.randn(bs, 4, 32, 32, device="cuda") * 0.5
            first_loss = 0.0
            last_loss = 0.0
            n_steps = 40 if (prec == "bf16" and bs == 16) else 8
            for step in range(n_steps):
                t0 = time.perf_counter()
                eps = torch.randn_like(x0)
                t = torch.rand(bs, 1, device="cuda")
                xt = (1.0 - t[:, :, None, None]) * x0 + t[:, :, None, None] * eps
                target = eps - x0
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    pred = mod({"x": xt, "timestep": t * 1000.0})["noise"]
                    loss = F.mse_loss(pred, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
                torch.cuda.synchronize()
                val = float(loss.item())
                if step == 0:
                    first_loss = val
                last_loss = val
                if step >= 2 and step < 10:
                    times.append((time.perf_counter() - t0) * 1000.0)
            res_mb, alloc_mb = vram_stats()
            results.append(
                {
                    "family": "dit_latent_256",
                    "precision": prec,
                    "batch_size": bs,
                    "params": sum(p.numel() for p in mod.parameters()),
                    "step_ms": round(sum(times) / max(len(times), 1), 2),
                    "peak_vram_reserved_mb": res_mb,
                    "peak_vram_alloc_mb": alloc_mb,
                    "rss_anon_mb": rss_anon_mb(),
                    "loss_start": round(first_loss, 4),
                    "loss_end": round(last_loss, 4),
                    "steps": n_steps,
                }
            )
            del mod, opt
            reset_cuda()
    return results


def bench_unet() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    built = build_template(
        "unet",
        {
            "space": "latent",
            "image": 256,
            "base": 128,
            "mults": "1,2,2",
            "lpb": 2,
            "attn": "all but the first",
            "heads": 4,
            "cond": "text",
            "xdim": 512,
            "pred": "epsilon",
        },
    )
    assert built.spec is not None
    for bs in (8, 16):
        reset_cuda()
        mod = compile_graph_v2(built.spec, spec_input_shapes(built.spec)).cuda()
        opt = torch.optim.AdamW(mod.parameters(), lr=2e-4)
        times: list[float] = []
        x0 = torch.randn(bs, 4, 32, 32, device="cuda") * 0.5
        ctx = torch.randn(bs, 77, 512, device="cuda")
        first_loss = 0.0
        last_loss = 0.0
        n_steps = 30 if bs == 8 else 8
        for step in range(n_steps):
            t0 = time.perf_counter()
            eps = torch.randn_like(x0)
            t = torch.rand(bs, 1, device="cuda")
            xt = (1.0 - t[:, :, None, None]) * x0 + t[:, :, None, None] * eps
            target = eps - x0
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = mod({"x": xt, "timestep": t * 1000.0, "context": ctx})["noise"]
                loss = F.mse_loss(pred, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            torch.cuda.synchronize()
            val = float(loss.item())
            if step == 0:
                first_loss = val
            last_loss = val
            if step >= 2 and step < 10:
                times.append((time.perf_counter() - t0) * 1000.0)
        res_mb, alloc_mb = vram_stats()
        results.append(
            {
                "family": "unet_latent_256_text",
                "precision": "bf16",
                "batch_size": bs,
                "params": sum(p.numel() for p in mod.parameters()),
                "step_ms": round(sum(times) / max(len(times), 1), 2),
                "peak_vram_reserved_mb": res_mb,
                "peak_vram_alloc_mb": alloc_mb,
                "rss_anon_mb": rss_anon_mb(),
                "loss_start": round(first_loss, 4),
                "loss_end": round(last_loss, 4),
                "steps": n_steps,
            }
        )
        del mod, opt
        reset_cuda()
    return results


def bench_pixel() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    built = build_template(
        "dit",
        {
            "space": "pixel",
            "image": 32,
            "patch": 4,
            "d": 256,
            "layers": 6,
            "heads": 4,
            "ratio": 4,
            "cond": "none",
            "sigma": False,
        },
    )
    assert built.spec is not None
    reset_cuda()
    mod = compile_graph_v2(built.spec, spec_input_shapes(built.spec)).cuda()
    opt = torch.optim.AdamW(mod.parameters(), lr=3e-4)
    bs = 32
    times: list[float] = []
    for step in range(10):
        t0 = time.perf_counter()
        x = torch.randn(bs, 3, 32, 32, device="cuda")
        t = torch.rand(bs, 1, device="cuda") * 1000.0
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = mod({"image": x, "timestep": t})["noise"]
            loss = F.mse_loss(pred, x)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        if step >= 2:
            times.append((time.perf_counter() - t0) * 1000.0)
    res_mb, alloc_mb = vram_stats()
    results.append(
        {
            "family": "dit_pixel_32",
            "precision": "bf16",
            "batch_size": bs,
            "params": sum(p.numel() for p in mod.parameters()),
            "step_ms": round(sum(times) / len(times), 2),
            "peak_vram_reserved_mb": res_mb,
            "peak_vram_alloc_mb": alloc_mb,
            "rss_anon_mb": rss_anon_mb(),
        }
    )
    del mod, opt
    reset_cuda()
    return results


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for Spike S-21"
    torch.cuda.set_per_process_memory_fraction(0.85, 0)
    out = {
        "device": torch.cuda.get_device_name(0),
        "gan": bench_gan(),
        "gen_encode": bench_gen_encode(),
        "dit": bench_dit(),
        "unet": bench_unet(),
        "pixel": bench_pixel(),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
