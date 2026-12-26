# pyright: basic, reportMissingImports=false
# PyTorch is installed only in the worker images, so the type checker cannot see it here.
"""BUILD-2.6.AC1: every active library entry compiles to PyTorch with exact shape & param parity."""

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from stratal.build.compile_v2 import compile_graph_v2  # noqa: E402
from stratal.build.library import BY_TYPE, parse_layer_v2  # noqa: E402
from stratal.build.shapes import Shape  # noqa: E402
from stratal.build.spec_v2 import (  # noqa: E402
    EdgeV2,
    GraphSpecV2,
    InputSpec,
    NodeV2,
    OutputSpec,
    validate_graph_v2,
)

pytestmark = pytest.mark.torch

VEC = Shape("vector", (32,))
VEC_ODD = Shape("vector", (16,))
SEQ = Shape("sequence", (16, 32))
IMG = Shape("image", (32, 16, 16))
IMG_RGB = Shape("image", (3, 16, 16))
TOKENS = Shape("tokens", (16,), vocab=100)
TENSOR_1D = Shape("tensor", (16, 12))
SQUEEZABLE = Shape("tensor", (1, 16, 8))

FROZEN_TYPES = {"sd15_vae", "clip_b32_text", "clip_b32_image"}

CASES: dict[str, tuple[dict[str, Any], dict[str, Shape], list[tuple[str, str]], str]] = {
    "dataset_input": ({"type": "dataset_input"}, {"x": VEC}, [("x", "n")], "out"),
    "noise_input": ({"type": "noise_input", "dims": [16]}, {"x": VEC}, [], "out"),
    "constant_tensor": (
        {"type": "constant_tensor", "dims": [1, 16], "learnable": True},
        {"x": VEC},
        [],
        "out",
    ),
    "classify_head": ({"type": "classify_head", "num_classes": 5}, {"x": VEC}, [("x", "n")], "out"),
    "regress_head": ({"type": "regress_head", "out_features": 2}, {"x": VEC}, [("x", "n")], "out"),
    "next_token_head": (
        {"type": "next_token_head", "vocab_size": 100},
        {"x": SEQ},
        [("x", "n")],
        "out",
    ),
    "contrastive_head": (
        {"type": "contrastive_head"},
        {"img": VEC, "txt": VEC},
        [("img", "n.image"), ("txt", "n.text")],
        "out",
    ),
    "reconstruction_head": ({"type": "reconstruction_head"}, {"x": IMG}, [("x", "n")], "out"),
    "denoising_head": ({"type": "denoising_head"}, {"x": IMG}, [("x", "n")], "out"),
    "linear": ({"type": "linear", "out_features": 16}, {"x": VEC}, [("x", "n")], "out"),
    "bilinear": (
        {"type": "bilinear", "out_features": 12},
        {"a": VEC, "b": VEC_ODD},
        [("a", "n.a"), ("b", "n.b")],
        "out",
    ),
    "embedding": ({"type": "embedding", "embedding_dim": 16}, {"x": TOKENS}, [("x", "n")], "out"),
    "tied_linear": ({"type": "tied_linear", "out_features": 100}, {"x": SEQ}, [("x", "n")], "out"),
    "low_rank_linear": (
        {"type": "low_rank_linear", "out_features": 24, "rank": 4},
        {"x": VEC},
        [("x", "n")],
        "out",
    ),
    "conv1d": ({"type": "conv1d", "out_channels": 8}, {"x": TENSOR_1D}, [("x", "n")], "out"),
    "conv2d": ({"type": "conv2d", "out_channels": 8}, {"x": IMG_RGB}, [("x", "n")], "out"),
    "conv_transpose": (
        {"type": "conv_transpose", "dim": 2, "out_channels": 8},
        {"x": IMG},
        [("x", "n")],
        "out",
    ),
    "depthwise_conv2d": ({"type": "depthwise_conv2d"}, {"x": IMG}, [("x", "n")], "out"),
    "separable_conv2d": (
        {"type": "separable_conv2d", "out_channels": 16},
        {"x": IMG},
        [("x", "n")],
        "out",
    ),
    "dilated_conv2d": (
        {"type": "dilated_conv2d", "out_channels": 16, "dilation": 2, "padding": 2},
        {"x": IMG},
        [("x", "n")],
        "out",
    ),
    "pointwise_conv2d": (
        {"type": "pointwise_conv2d", "out_channels": 16},
        {"x": IMG},
        [("x", "n")],
        "out",
    ),
    "max_pool2d": ({"type": "max_pool2d"}, {"x": IMG}, [("x", "n")], "out"),
    "avg_pool2d": ({"type": "avg_pool2d"}, {"x": IMG}, [("x", "n")], "out"),
    "adaptive_pool2d": (
        {"type": "adaptive_pool2d", "output_size": 4},
        {"x": IMG},
        [("x", "n")],
        "out",
    ),
    "global_avg_pool": ({"type": "global_avg_pool"}, {"x": IMG}, [("x", "n")], "out"),
    "upsample": ({"type": "upsample", "scale_factor": 2}, {"x": IMG}, [("x", "n")], "out"),
    "pixel_shuffle": (
        {"type": "pixel_shuffle", "upscale_factor": 2},
        {"x": IMG},
        [("x", "n")],
        "out",
    ),
    "patchify": (
        {"type": "patchify", "patch_size": 4, "out_channels": 32},
        {"x": IMG_RGB},
        [("x", "n")],
        "out",
    ),
    "unpatchify": (
        {"type": "unpatchify", "patch_size": 2, "out_channels": 8},
        {"x": SEQ},
        [("x", "n")],
        "out",
    ),
    "batch_norm": ({"type": "batch_norm"}, {"x": IMG}, [("x", "n")], "out"),
    "layer_norm": ({"type": "layer_norm"}, {"x": SEQ}, [("x", "n")], "out"),
    "rms_norm": ({"type": "rms_norm"}, {"x": SEQ}, [("x", "n")], "out"),
    "group_norm": ({"type": "group_norm", "num_groups": 8}, {"x": IMG}, [("x", "n")], "out"),
    "instance_norm": ({"type": "instance_norm"}, {"x": IMG}, [("x", "n")], "out"),
    "adaln": (
        {"type": "adaln"},
        {"x": SEQ, "cond": VEC},
        [("x", "n.x"), ("cond", "n.cond")],
        "out",
    ),
    "spectral_norm": (
        {"type": "spectral_norm", "out_features": 16},
        {"x": VEC},
        [("x", "n")],
        "out",
    ),
    "weight_norm": ({"type": "weight_norm", "out_features": 16}, {"x": VEC}, [("x", "n")], "out"),
    "relu": ({"type": "relu"}, {"x": VEC}, [("x", "n")], "out"),
    "leaky_relu": ({"type": "leaky_relu"}, {"x": VEC}, [("x", "n")], "out"),
    "gelu": ({"type": "gelu"}, {"x": VEC}, [("x", "n")], "out"),
    "silu": ({"type": "silu"}, {"x": VEC}, [("x", "n")], "out"),
    "mish": ({"type": "mish"}, {"x": VEC}, [("x", "n")], "out"),
    "elu": ({"type": "elu"}, {"x": VEC}, [("x", "n")], "out"),
    "softplus": ({"type": "softplus"}, {"x": VEC}, [("x", "n")], "out"),
    "tanh": ({"type": "tanh"}, {"x": VEC}, [("x", "n")], "out"),
    "sigmoid": ({"type": "sigmoid"}, {"x": VEC}, [("x", "n")], "out"),
    "softmax": ({"type": "softmax"}, {"x": VEC}, [("x", "n")], "out"),
    "glu": ({"type": "glu"}, {"x": VEC}, [("x", "n")], "out"),
    "swiglu": ({"type": "swiglu", "hidden_dim": 48}, {"x": SEQ}, [("x", "n")], "out"),
    "geglu": ({"type": "geglu", "hidden_dim": 48}, {"x": SEQ}, [("x", "n")], "out"),
    "attention": ({"type": "attention", "num_heads": 4}, {"x": SEQ}, [("x", "n")], "out"),
    "causal_attention": (
        {"type": "causal_attention", "num_heads": 4},
        {"x": SEQ},
        [("x", "n")],
        "out",
    ),
    "cross_attention": (
        {"type": "cross_attention", "num_heads": 4},
        {"q": SEQ, "kv": SEQ},
        [("q", "n.q"), ("kv", "n.kv")],
        "out",
    ),
    "gqa": (
        {"type": "gqa", "num_heads": 4, "kv_heads": 2, "qk_norm": True, "use_rope": True},
        {"x": SEQ},
        [("x", "n")],
        "out",
    ),
    "window_attention": (
        {"type": "window_attention", "num_heads": 4, "window_size": 2},
        {"x": SEQ},
        [("x", "n")],
        "out",
    ),
    "linear_attention": (
        {"type": "linear_attention", "num_heads": 4},
        {"x": SEQ},
        [("x", "n")],
        "out",
    ),
    "learned_positions": ({"type": "learned_positions"}, {"x": SEQ}, [("x", "n")], "out"),
    "positional_encoding": ({"type": "positional_encoding"}, {"x": SEQ}, [("x", "n")], "out"),
    "rope": ({"type": "rope"}, {"x": SEQ}, [("x", "n")], "out"),
    "alibi": ({"type": "alibi", "num_heads": 4}, {"x": SEQ}, [("x", "n")], "out"),
    "positions_2d": ({"type": "positions_2d"}, {"x": SEQ}, [("x", "n")], "out"),
    "rnn": ({"type": "rnn", "hidden_size": 16}, {"x": SEQ}, [("x", "n")], "out"),
    "lstm": ({"type": "lstm", "hidden_size": 16}, {"x": SEQ}, [("x", "n")], "out"),
    "gru": ({"type": "gru", "hidden_size": 16}, {"x": SEQ}, [("x", "n")], "out"),
    "bidirectional": (
        {"type": "bidirectional", "cell": "gru", "hidden_size": 16},
        {"x": SEQ},
        [("x", "n")],
        "out",
    ),
    "reshape": ({"type": "reshape", "dims": [4, 8]}, {"x": VEC}, [("x", "n")], "out"),
    "flatten": ({"type": "flatten"}, {"x": IMG}, [("x", "n")], "out"),
    "unflatten": (
        {"type": "unflatten", "axis": 0, "sizes": [4, 8]},
        {"x": VEC},
        [("x", "n")],
        "out",
    ),
    "permute": ({"type": "permute", "order": [1, 0]}, {"x": SEQ}, [("x", "n")], "out"),
    "transpose": ({"type": "transpose", "dim0": 0, "dim1": 1}, {"x": SEQ}, [("x", "n")], "out"),
    "split": ({"type": "split", "sizes": [16, 16], "axis": -1}, {"x": VEC}, [("x", "n")], "out_0"),
    "chunk": ({"type": "chunk", "chunks": 2, "axis": -1}, {"x": VEC}, [("x", "n")], "out_0"),
    "slice": ({"type": "slice", "axis": 0, "start": 0, "end": 8}, {"x": SEQ}, [("x", "n")], "out"),
    "gather_tokens": (
        {"type": "gather_tokens", "indices": [0, 1]},
        {"x": SEQ},
        [("x", "n")],
        "out",
    ),
    "pad": ({"type": "pad", "axis": -1, "left": 1, "right": 2}, {"x": VEC}, [("x", "n")], "out"),
    "crop": ({"type": "crop", "height": 8, "width": 8}, {"x": IMG}, [("x", "n")], "out"),
    "squeeze_unsqueeze": (
        {"type": "squeeze_unsqueeze", "op": "squeeze", "axis": 0},
        {"x": SQUEEZABLE},
        [("x", "n")],
        "out",
    ),
    "repeat_expand": (
        {"type": "repeat_expand", "axis": 0, "times": 2},
        {"x": VEC},
        [("x", "n")],
        "out",
    ),
    "pool_tokens": ({"type": "pool_tokens", "mode": "mean"}, {"x": SEQ}, [("x", "n")], "out"),
    "scale": ({"type": "scale", "factor": 0.5, "learnable": True}, {"x": VEC}, [("x", "n")], "out"),
    "cast_precision": (
        {"type": "cast_precision", "dtype": "fp32"},
        {"x": VEC},
        [("x", "n")],
        "out",
    ),
    "stop_gradient": ({"type": "stop_gradient"}, {"x": VEC}, [("x", "n")], "out"),
    "branch": ({"type": "branch"}, {"x": VEC}, [("x", "n")], "out"),
    "add": ({"type": "add"}, {"a": VEC, "b": VEC}, [("a", "n.a"), ("b", "n.b")], "out"),
    "concat": (
        {"type": "concat", "axis": -1},
        {"a": VEC, "b": VEC},
        [("a", "n.a"), ("b", "n.b")],
        "out",
    ),
    "multiply": ({"type": "multiply"}, {"a": VEC, "b": VEC}, [("a", "n.a"), ("b", "n.b")], "out"),
    "stack": (
        {"type": "stack", "axis": 0},
        {"a": VEC, "b": VEC},
        [("a", "n.a"), ("b", "n.b")],
        "out",
    ),
    "gate": ({"type": "gate", "mode": "tanh_alpha"}, {"x": VEC}, [("x", "n")], "out"),
    "topk_router": (
        {"type": "topk_router", "num_experts": 4, "top_k": 2},
        {"x": SEQ},
        [("x", "n")],
        "out",
    ),
    "switch": (
        {"type": "switch", "active_branch": 0},
        {"a": VEC, "b": VEC},
        [("a", "n.a"), ("b", "n.b")],
        "out",
    ),
    "weighted_sum": (
        {"type": "weighted_sum", "learnable": True},
        {"a": VEC, "b": VEC},
        [("a", "n.a"), ("b", "n.b")],
        "out",
    ),
    "moe_ffn": (
        {"type": "moe_ffn", "hidden_dim": 32, "num_experts": 4, "top_k": 2, "shared_expert": True},
        {"x": SEQ},
        [("x", "n")],
        "out",
    ),
    "skip": ({"type": "skip"}, {"x": VEC}, [("x", "n")], "out"),
    "dropout": ({"type": "dropout", "p": 0.1}, {"x": VEC}, [("x", "n")], "out"),
    "drop_path": ({"type": "drop_path", "p": 0.1}, {"x": SEQ}, [("x", "n")], "out"),
    "gaussian_noise": ({"type": "gaussian_noise", "std": 0.05}, {"x": VEC}, [("x", "n")], "out"),
    "token_dropout": ({"type": "token_dropout", "p": 0.1}, {"x": SEQ}, [("x", "n")], "out"),
    "timestep_embedding": (
        {"type": "timestep_embedding", "freq_dim": 32, "out_dim": 64},
        {"x": Shape("vector", (1,))},
        [("x", "n")],
        "out",
    ),
    "class_embedding": (
        {"type": "class_embedding", "num_classes": 10, "embedding_dim": 32},
        {"x": Shape("vector", (1,))},
        [("x", "n")],
        "out",
    ),
    "noise_schedule": ({"type": "noise_schedule"}, {"x": IMG}, [("x", "n")], "out"),
    "reparameterise": (
        {"type": "reparameterise"},
        {"mu": VEC, "lv": VEC},
        [("mu", "n.mu"), ("lv", "n.logvar")],
        "out",
    ),
    "discriminator_head": ({"type": "discriminator_head"}, {"x": VEC}, [("x", "n")], "out"),
    "transformer_layer": (
        {
            "type": "transformer_layer",
            "num_heads": 4,
            "kv_heads": 2,
            "ff_dim": 64,
            "mlp": "swiglu",
            "norm": "rms",
        },
        {"x": SEQ},
        [("x", "n")],
        "out",
    ),
    "resnet_block": ({"type": "resnet_block", "out_channels": 32}, {"x": IMG}, [("x", "n")], "out"),
    "dit_block": (
        {"type": "dit_block", "num_heads": 4, "mlp_ratio": 2},
        {"x": SEQ, "c": VEC},
        [("x", "n.x"), ("c", "n.cond")],
        "out",
    ),
    "moe_layer": (
        {
            "type": "moe_layer",
            "num_heads": 4,
            "kv_heads": 2,
            "expert_ff": 32,
            "num_experts": 4,
            "top_k": 2,
        },
        {"x": SEQ},
        [("x", "n")],
        "out",
    ),
    "unet_level": (
        {"type": "unet_level", "out_channels": 32, "temb_dim": 32, "mode": "down"},
        {"x": IMG, "t": VEC},
        [("x", "n.x"), ("t", "n.temb")],
        "out",
    ),
    "fpn": ({"type": "fpn", "out_channels": 16}, {"x": IMG}, [("x", "n")], "out"),
    "encdec_pair": (
        {"type": "encdec_pair", "num_heads": 4, "ff_dim": 64},
        {"src": SEQ, "tgt": SEQ},
        [("src", "n.src"), ("tgt", "n.tgt")],
        "out",
    ),
    "sd15_vae": ({"type": "sd15_vae", "mode": "encode"}, {"x": IMG_RGB}, [("x", "n")], "out"),
    "clip_b32_text": ({"type": "clip_b32_text"}, {"x": TOKENS}, [("x", "n")], "out"),
    "clip_b32_image": (
        {"type": "clip_b32_image"},
        {"x": Shape("image", (3, 224, 224))},
        [("x", "n")],
        "out",
    ),
}


def _tensor(shape: Shape, batch: int = 2) -> Any:
    if shape.kind == "tokens":
        assert shape.vocab is not None
        return torch.randint(0, shape.vocab, (batch, *shape.dims))
    if shape.dims == (1,):
        return torch.ones((batch, 1))
    return torch.randn((batch, *shape.dims))


@pytest.mark.parametrize("layer_type", sorted(BY_TYPE))
def test_BUILD_2_6_every_library_entry_compiles_with_exact_shape_and_param_parity(
    layer_type: str,
) -> None:
    cfg, shapes, edges, out_port = CASES[layer_type]
    spec = GraphSpecV2(
        label=f"p_{layer_type}",
        inputs={k: InputSpec(kind=v.kind) for k, v in shapes.items()},
        nodes=[NodeV2(id="n", layer=parse_layer_v2(cfg))],
        edges=[EdgeV2.model_validate([src, dst]) for src, dst in edges],
        outputs={"out": OutputSpec(source="n", source_port=out_port, loss="mse", target="y")},
    )
    report = validate_graph_v2(spec, input_shapes=shapes)
    assert report.valid, (layer_type, report.problems)

    model = compile_graph_v2(spec, shapes).eval()
    if layer_type not in FROZEN_TYPES:
        actual = sum(p.numel() for p in model.parameters())
        assert actual == report.trainable_parameters, (
            f"{layer_type}: PyTorch has {actual}, "
            f"pure Python reported {report.trainable_parameters}"
        )

    with torch.no_grad():
        out = model({k: _tensor(v) for k, v in shapes.items()})["out"]

    if layer_type == "contrastive_head":
        assert tuple(out.shape) == (2, 2)
    else:
        expected_dims = tuple(report.outputs["out"]["dims"])
        assert tuple(out.shape[1:]) == expected_dims, (
            f"{layer_type}: PyTorch output {tuple(out.shape[1:])} != inferred {expected_dims}"
        )
