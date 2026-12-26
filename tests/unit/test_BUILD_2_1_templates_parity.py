"""BUILD-2.1.AC1 PyTorch parity tests: all 10 template defaults + all 12 presets on meta & CPU."""

from __future__ import annotations

from typing import Any, cast

import pytest

torch: Any = pytest.importorskip("torch")

from stratal.build.arch_templates import TEMPLATE_ORDER, build_template  # noqa: E402
from stratal.build.compile_v2 import compile_graph_v2  # noqa: E402
from stratal.build.shapes import Shape  # noqa: E402
from stratal.build.spec_v2 import GraphSpecV2  # noqa: E402

KNOWN_MODEL_COUNTS: list[tuple[str, str | None, int, int]] = [
    ("decoder", "GPT-2 small", 124_439_808, 0),
    ("decoder", "Qwen3-1.7B shape", 1_720_574_976, 0),
    ("moe", "Mixtral 8×7B shape", 46_702_792_704, 0),
    ("encoder", "BERT-base", 109_482_240, 0),
    ("encdec", None, 23_364_096, 0),
    ("vit", "ViT-B/16", 86_567_656, 0),
    ("multimodal", "CLIP ViT-B/32", 151_277_313, 0),
    ("gan", "DCGAN (PyTorch tutorial)", 6_342_272, 0),
    ("dit", "DiT-XL/2", 674_834_720, 294_912),
    ("unet", "Stable Diffusion 1.5 UNet", 859_520_964, 0),
    ("detect", "ResNet-18 (classify)", 11_689_512, 0),
    ("detect", "ResNet-34 (classify)", 21_797_672, 0),
]

pytestmark = pytest.mark.torch


def _input_shapes(spec: GraphSpecV2) -> dict[str, Shape]:
    out: dict[str, Shape] = {}
    for name, inp in spec.inputs.items():
        assert inp.dims is not None
        out[name] = Shape(inp.kind, tuple(inp.dims), vocab=inp.vocab)
    return out


def _trainable_numel(module: Any) -> int:
    seen: set[int] = set()
    total = 0
    for p in module.parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        total += int(p.numel())
    return total


@pytest.mark.parametrize("tid", TEMPLATE_ORDER)
def test_BUILD_2_1_AC1_default_compiled_numel_equals_template_count(tid: str) -> None:
    built = build_template(tid)
    assert built.spec is not None
    with torch.device("meta"):
        model = compile_graph_v2(built.spec, _input_shapes(built.spec))
        compiled = _trainable_numel(model)
    assert compiled == built.trainable_parameters, (
        f"{tid} default: compiled {compiled:,} != template {built.trainable_parameters:,}"
    )


@pytest.mark.parametrize(
    ("tid", "preset", "expected_trainable", "expected_fixed"), KNOWN_MODEL_COUNTS
)
def test_BUILD_2_1_AC1_preset_compiled_numel_equals_published_count(
    tid: str,
    preset: str | None,
    expected_trainable: int,
    expected_fixed: int,
) -> None:
    del expected_fixed
    built = build_template(tid, preset=preset)
    assert built.spec is not None
    with torch.device("meta"):
        model = compile_graph_v2(built.spec, _input_shapes(built.spec))
        compiled = _trainable_numel(model)
    assert compiled == expected_trainable, (
        f"{tid}/{preset}: compiled {compiled:,} != expected {expected_trainable:,}"
    )


@pytest.mark.parametrize(
    ("tid", "small_cfg"),
    [
        (
            "vit",
            {"image": 32, "patch": 8, "d": 32, "layers": 1, "heads": 2, "ff": 64, "classes": 4},
        ),
        ("detect", {"task": "classify", "backbone": "resnet18", "image": 64, "classes": 4}),
        (
            "detect",
            {
                "task": "detect",
                "backbone": "resnet18",
                "image": 64,
                "fpn": 32,
                "head": "fcos",
                "tower": 1,
                "classes": 4,
            },
        ),
        (
            "encoder",
            {"vocab": 128, "ctx": 16, "d": 32, "layers": 1, "heads": 2, "ff": 64, "classes": 4},
        ),
        ("decoder", {"vocab": 128, "ctx": 16, "d": 32, "layers": 1, "heads": 2, "kv": 1, "ff": 64}),
        ("encdec", {"vocab": 128, "ctx": 16, "d": 32, "enc": 1, "dec": 1, "heads": 2, "ff": 64}),
        (
            "moe",
            {
                "vocab": 128,
                "ctx": 16,
                "d": 32,
                "layers": 2,
                "heads": 2,
                "kv": 1,
                "ff": 64,
                "experts": 4,
                "topk": 2,
                "eff": 32,
                "every": 1,
            },
        ),
        ("gan", {"size": 32, "nz": 16, "ngf": 16, "ndf": 16}),
        (
            "dit",
            {
                "space": "pixel",
                "image": 32,
                "patch": 8,
                "d": 32,
                "layers": 1,
                "heads": 2,
                "ratio": 2,
                "classes": 4,
            },
        ),
        (
            "unet",
            {
                "space": "pixel",
                "image": 32,
                "base": 32,
                "mults": "1,2,2",
                "lpb": 1,
                "attn": "the last two",
                "heads": 4,
                "cond": "none",
            },
        ),
        (
            "multimodal",
            {
                "variant": "dual",
                "proj": 16,
                "image": 32,
                "patch": 8,
                "vd": 32,
                "vl": 1,
                "vh": 2,
                "vff": 64,
                "vocab": 128,
                "ctx": 16,
                "td": 32,
                "tl": 1,
                "th": 2,
                "tff": 64,
            },
        ),
        (
            "multimodal",
            {
                "variant": "caption",
                "proj": 16,
                "image": 32,
                "patch": 8,
                "vd": 32,
                "vl": 1,
                "vh": 2,
                "vff": 64,
                "vocab": 128,
                "ctx": 16,
                "td": 32,
                "tl": 1,
                "th": 2,
                "tff": 64,
            },
        ),
    ],
)
def test_BUILD_2_1_every_template_executes_forward_pass(
    tid: str, small_cfg: dict[str, object]
) -> None:
    built = build_template(tid, small_cfg)
    assert built.spec is not None and not built.problems
    shapes = _input_shapes(built.spec)
    model = compile_graph_v2(built.spec, shapes)
    assert _trainable_numel(model) == built.trainable_parameters
    batch: dict[str, Any] = {}
    for name, shp in shapes.items():
        if shp.kind == "tokens":
            batch[name] = torch.randint(0, shp.vocab or 100, (2, *shp.dims))
        elif name == "label":
            batch[name] = torch.zeros((2, 1), dtype=torch.long)
        else:
            batch[name] = torch.randn((2, *shp.dims))
    out = cast(dict[str, Any], model(batch))
    assert isinstance(out, dict)
    assert set(out.keys()) == set(built.spec.outputs.keys())
    for tensor in out.values():
        assert bool(torch.isfinite(tensor).all())
