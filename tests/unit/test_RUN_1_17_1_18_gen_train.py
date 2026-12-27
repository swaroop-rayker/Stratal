# pyright: basic, reportMissingImports=false
"""End-to-end torch tests for GAN (RUN-1.17) and DiT/UNet (RUN-1.18) training engines."""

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
