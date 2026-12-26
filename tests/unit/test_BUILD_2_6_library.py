"""BUILD-2.6: all 112 active library entries in 13 groups (+5 later), shape inference & frozen caps.

Pure-Python validation runs in ``dev``; PyTorch compilation & exact ``sum(p.numel())``
parity for all 112 entries lives in ``tests/unit/test_BUILD_2_6_parity.py`` (``worker-gpu``).
"""

from collections import Counter
from typing import Any

from stratal.build.library import (
    BY_TYPE,
    GROUP_ORDER,
    LATER_CATALOG,
    LIBRARY_TYPES,
    layer_catalog,
    parse_layer_v2,
    v2_layer_schema,
)
from stratal.build.shapes import Shape
from stratal.build.spec_v2 import (
    EdgeV2,
    GraphSpecV2,
    InputSpec,
    NodeV2,
    OutputSpec,
    validate_graph_v2,
)

# Representative valid configuration + input shapes for every single one of the 112 active entries
VEC = Shape("vector", (32,))
VEC_ODD = Shape("vector", (16,))
SEQ = Shape("sequence", (16, 32))  # 16 = 4x4 square tokens, 32 divisible by 4/8/2
IMG = Shape("image", (32, 16, 16))  # 32 channels (divisible by GroupNorm 32 & r^2=4)
IMG_RGB = Shape("image", (3, 16, 16))
TOKENS = Shape("tokens", (16,), vocab=100)
TENSOR_1D = Shape("tensor", (16, 12))  # (C, L) for Conv1d
SQUEEZABLE = Shape("tensor", (1, 16, 8))

LAYER_CASES: dict[str, tuple[dict[str, Any], dict[str, Shape], list[tuple[str, str]], str]] = {
    # 1. Inputs and outputs (9)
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
    # 2. Dense and embedding (5)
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
    # 3. Convolution and pooling (15)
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
    # 4. Normalisation (8)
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
    # 5. Activations (13)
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
    # 6. Attention and positions (11)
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
    # 7. Recurrent and state (4)
    "rnn": ({"type": "rnn", "hidden_size": 16}, {"x": SEQ}, [("x", "n")], "out"),
    "lstm": ({"type": "lstm", "hidden_size": 16}, {"x": SEQ}, [("x", "n")], "out"),
    "gru": ({"type": "gru", "hidden_size": 16}, {"x": SEQ}, [("x", "n")], "out"),
    "bidirectional": (
        {"type": "bidirectional", "cell": "gru", "hidden_size": 16},
        {"x": SEQ},
        [("x", "n")],
        "out",
    ),
    # 8. Transformations (17)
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
    # 9. Routes and merges (11)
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
    # 10. Regularisation (4)
    "dropout": ({"type": "dropout", "p": 0.1}, {"x": VEC}, [("x", "n")], "out"),
    "drop_path": ({"type": "drop_path", "p": 0.1}, {"x": SEQ}, [("x", "n")], "out"),
    "gaussian_noise": ({"type": "gaussian_noise", "std": 0.05}, {"x": VEC}, [("x", "n")], "out"),
    "token_dropout": ({"type": "token_dropout", "p": 0.1}, {"x": SEQ}, [("x", "n")], "out"),
    # 11. Generative parts (5)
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
    # 12. Template blocks (7)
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
    # 13. Pretrained, frozen (3)
    "sd15_vae": ({"type": "sd15_vae", "mode": "encode"}, {"x": IMG_RGB}, [("x", "n")], "out"),
    "clip_b32_text": ({"type": "clip_b32_text"}, {"x": TOKENS}, [("x", "n")], "out"),
    "clip_b32_image": (
        {"type": "clip_b32_image"},
        {"x": Shape("image", (3, 224, 224))},
        [("x", "n")],
        "out",
    ),
}


def build_single_layer_spec(layer_type: str) -> tuple[GraphSpecV2, dict[str, Shape]]:
    cfg, shapes, edges, out_port = LAYER_CASES[layer_type]
    spec = GraphSpecV2(
        label=f"t_{layer_type}",
        inputs={k: InputSpec(kind=v.kind) for k, v in shapes.items()},
        nodes=[NodeV2(id="n", layer=parse_layer_v2(cfg))],
        edges=[EdgeV2.model_validate([src, dst]) for src, dst in edges],
        outputs={"out": OutputSpec(source="n", source_port=out_port, loss="mse", target="y")},
    )
    return spec, shapes


def test_BUILD_2_6_catalog_has_all_112_active_entries_and_5_later_in_13_groups() -> None:
    """Matches mockup SCR-08freeform_v1 frame C: 117 total (112 active + 5 later) in 13 groups."""
    assert len(LIBRARY_TYPES) == 112
    assert len(BY_TYPE) == 112
    assert len(LATER_CATALOG) == 5
    full = layer_catalog(include_later=True)
    assert len(full) == 117

    counts = Counter(entry["group"] for entry in full)
    expected = {
        "Inputs and outputs": 9,
        "Dense and embedding": 5,
        "Convolution and pooling": 16,
        "Normalisation": 8,
        "Activations": 13,
        "Attention and positions": 12,
        "Recurrent and state": 5,
        "Transformations": 18,
        "Routes and merges": 11,
        "Regularisation": 4,
        "Generative parts": 6,
        "Template blocks": 7,
        "Pretrained, frozen": 3,
    }
    assert set(counts) == set(GROUP_ORDER)
    assert dict(counts) == expected
    assert set(LAYER_CASES) == set(BY_TYPE)


def test_BUILD_2_6_every_active_entry_validates_shape_and_schema() -> None:
    schema = v2_layer_schema()
    assert len(schema["$defs"]) == 112

    for layer_type in BY_TYPE:
        spec, shapes = build_single_layer_spec(layer_type)
        report = validate_graph_v2(spec, input_shapes=shapes)
        assert report.valid, (layer_type, report.problems)
        assert report.nodes[0].shape is not None
        assert report.trainable_parameters is not None and report.trainable_parameters >= 0


def test_BUILD_2_4_frozen_pretrained_parts_counted_apart_and_require_local_pull() -> None:
    """Frozen allow-list layers count in frozen_parameters (not trainable) and refuse
    training when the model is not pulled locally (NFR-7, BUILD-2.4)."""
    spec = GraphSpecV2(
        label="vae_plus_head",
        inputs={"x": InputSpec(kind="image")},
        nodes=[
            NodeV2(id="vae", layer=parse_layer_v2({"type": "sd15_vae", "mode": "encode"})),
            NodeV2(id="pool", layer=parse_layer_v2({"type": "global_avg_pool"})),
            NodeV2(id="head", layer=parse_layer_v2({"type": "classify_head", "num_classes": 10})),
        ],
        edges=[
            EdgeV2.model_validate(["x", "vae"]),
            EdgeV2.model_validate(["vae", "pool"]),
            EdgeV2.model_validate(["pool", "head"]),
        ],
        outputs={"out": OutputSpec(source="head", loss="cross_entropy", target="label")},
    )
    shapes = {"x": Shape("image", (3, 64, 64))}

    # Not pulled -> buildable, NOT trainable
    unpulled = validate_graph_v2(spec, input_shapes=shapes, pulled_models=[])
    assert unpulled.valid and unpulled.buildable
    assert not unpulled.trainable
    assert unpulled.frozen_parameters == 34_163_664
    assert unpulled.trainable_parameters == 4 * 10 + 10
    assert [p.code for p in unpulled.train_problems] == ["pretrained_not_pulled"]

    # Pulled -> trainable!
    pulled = validate_graph_v2(spec, input_shapes=shapes, pulled_models=["sd-1.5"])
    assert pulled.valid and pulled.trainable
    assert pulled.frozen_parameters == 34_163_664
