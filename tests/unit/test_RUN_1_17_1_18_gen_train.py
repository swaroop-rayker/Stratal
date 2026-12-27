# pyright: basic, reportMissingImports=false
"""End-to-end torch tests for GAN (RUN-1.17) and DiT/UNet (RUN-1.18) training engines."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from stratal.build.arch_templates import build_template, spec_input_shapes  # noqa: E402
from stratal.build.compile_v2 import (  # noqa: E402
    compile_gan_pair,
    compile_graph_v2,
    strip_frozen_vae_for_latent_training,
)

pytestmark = [pytest.mark.torch]


def test_RUN_1_17_compile_gan_pair_splits_and_applies_spectral_norm() -> None:
    built = build_template(
        "gan",
        {"size": 32, "nz": 32, "ngf": 16, "ndf": 16, "dnorm": "spectral", "loss": "hinge"},
    )
    assert built.spec is not None
    g_mod, d_mod = compile_gan_pair(built.spec, spec_input_shapes(built.spec))

    # Real spectral_norm parametrization attached to D Conv2d layers
    conv_nodes = [m for m in d_mod.nodes.values() if isinstance(m, nn.Conv2d)]
    assert len(conv_nodes) >= 2
    assert all(hasattr(m, "parametrizations") for m in conv_nodes)

    z = torch.randn(4, 32)
    fake = g_mod({"z": z})["generated"]
    assert fake.shape == (4, 3, 32, 32)
    score = d_mod({"image": fake})["score"]
    assert score.shape == (4, 1)


def test_RUN_1_18_strip_frozen_vae_compiles_latent_dit_directly() -> None:
    built = build_template(
        "dit",
        {
            "space": "latent",
            "image": 64,
            "patch": 2,
            "d": 64,
            "layers": 2,
            "heads": 4,
            "cond": "none",
            "sigma": False,
            "pred": "flow",
        },
    )
    assert built.spec is not None
    latent_spec = strip_frozen_vae_for_latent_training(built.spec)
    assert "x" in latent_spec.inputs
    assert "venc" not in {n.id for n in latent_spec.nodes}
    mod = compile_graph_v2(latent_spec, spec_input_shapes(latent_spec))
    x = torch.randn(2, 4, 8, 8)
    t = torch.tensor([[250.0], [750.0]])
    out = mod({"x": x, "timestep": t})["noise"]
    assert out.shape == (2, 4, 8, 8)


def test_RUN_1_18_gen_encode_saves_non_contiguous_latents(tmp_path: Path) -> None:
    from stratal.image.gen_encode_stage import _save_gen_encoded, load_gen_encoded

    # Simulate VAE moments.chunk(2, dim=1)[0] -> non-contiguous strided slice
    moments = torch.randn(4, 8, 8, 8, dtype=torch.float16)
    non_contig = moments[:, :4, :, :]
    assert not non_contig.is_contiguous()

    cache_file = tmp_path / "gen_cache.safetensors"
    _save_gen_encoded(
        cache_file,
        {"train_latents": non_contig, "val_latents": non_contig.transpose(2, 3)},
        {"train_keys": ["a", "b", "c", "d"], "val_keys": ["v1"]},
    )
    loaded, meta = load_gen_encoded(cache_file)
    assert torch.equal(loaded["train_latents"], non_contig.contiguous())
    assert torch.equal(loaded["val_latents"], non_contig.transpose(2, 3).contiguous())
    assert meta["train_keys"] == ["a", "b", "c", "d"]


def test_M18_all_generative_modules_import_cleanly() -> None:
    import stratal.eval.gen_eval
    import stratal.eval.gen_metrics
    import stratal.image.gen_encode_stage
    import stratal.image.sample_gen_stage
    import stratal.train.diffusion
    import stratal.train.gan_losses
    import stratal.train.gen_train

    assert callable(stratal.train.gen_train.run_generative_train)
    assert callable(stratal.image.gen_encode_stage.run_gen_encode)
    assert callable(stratal.image.sample_gen_stage.run_sample_gen)
    assert callable(stratal.eval.gen_eval.run_gen_eval)


def test_RUN_1_18_dit_class_and_unet_text_class_forward_backward_and_sample() -> None:
    from stratal.train.diffusion import NoiseSchedule, diffusion_training_loss, sample_ddim
    from stratal.train.gen_train import _class_embedding_info

    # 1. DiT with cond="class" (default has null_class=True)
    dit_built = build_template(
        "dit",
        {
            "space": "latent",
            "image": 64,
            "patch": 2,
            "d": 64,
            "layers": 1,
            "heads": 4,
            "cond": "class",
            "classes": 10,
            "sigma": True,
            "pred": "epsilon",
        },
    )
    assert dit_built.spec is not None
    dit_spec = strip_frozen_vae_for_latent_training(dit_built.spec)
    nc_dit, has_null_dit = _class_embedding_info(dit_spec, 10)
    assert nc_dit == 10 and has_null_dit is True
    dit_mod = compile_graph_v2(dit_spec, spec_input_shapes(dit_spec))
    sched = NoiseSchedule(num_steps=20, kind="linear")
    x0 = torch.randn(2, 4, 8, 8)
    lbl_ok = torch.tensor([[0], [10]], dtype=torch.long)  # includes null class 10
    loss, _ = diffusion_training_loss(
        lambda xt, t: dit_mod({"x": xt, "timestep": t, "label": lbl_ok})["noise"],
        x0,
        pred="epsilon",
        schedule=sched,
    )
    loss.backward()
    samp = sample_ddim(
        lambda xt, t: dit_mod(
            {"x": xt, "timestep": t, "label": torch.zeros((1, 1), dtype=torch.long)}
        )["noise"],
        (1, 4, 8, 8),
        schedule=sched,
        pred="epsilon",
        steps=2,
        guidance_scale=2.0,
        uncond_model_fn=lambda xt, t: dit_mod(
            {"x": xt, "timestep": t, "label": torch.full((1, 1), 10, dtype=torch.long)}
        )["noise"],
    )
    assert samp.shape == (1, 4, 8, 8)

    # 2. UNet with cond="class" (null_class=False -> must not use index == num_classes)
    unet_built = build_template(
        "unet",
        {
            "space": "latent",
            "image": 128,
            "base": 32,
            "mults": "1,2,2",
            "lpb": 1,
            "heads": 4,
            "attn": "none",
            "cond": "class",
            "classes": 10,
            "pred": "flow",
        },
    )
    assert unet_built.spec is not None
    nc_u, has_null_u = _class_embedding_info(unet_built.spec, 10)
    assert nc_u == 10 and has_null_u is False
    unet_mod = compile_graph_v2(unet_built.spec, spec_input_shapes(unet_built.spec))
    x0_u = torch.randn(2, 4, 16, 16)
    lbl_u = torch.tensor([[0], [9]], dtype=torch.long)
    loss_u, _ = diffusion_training_loss(
        lambda xt, t: unet_mod({"x": xt, "timestep": t, "label": lbl_u})["noise"],
        x0_u,
        pred="flow",
    )
    loss_u.backward()
