"""BUILD-2.1–2.3 unit tests: 10 templates, 12 presets, cross-field checks & diagrams."""

from __future__ import annotations

import pytest

from stratal.build.arch_templates import (
    TEMPLATE_ORDER,
    TEMPLATES,
    build_template,
    check_template_config,
    list_templates,
    spec_input_shapes,
    template_fits_dataset,
)
from stratal.build.spec_v2 import validate_graph_v2

# Exact published / local-file-header parameter counts from SCR-08templates_v1.html (BUILD-2.1.AC1)
KNOWN_MODEL_COUNTS: list[tuple[str, str | None, int, int]] = [
    # (template_id, preset_name, expected_trainable, expected_fixed)
    ("decoder", "GPT-2 small", 124_439_808, 0),
    ("decoder", "Qwen3-1.7B shape", 1_720_574_976, 0),
    ("moe", "Mixtral 8×7B shape", 46_702_792_704, 0),
    ("encoder", "BERT-base", 109_482_240, 0),
    ("encdec", None, 23_364_096, 0),  # Stratal EVAL-1.4 model
    ("vit", "ViT-B/16", 86_567_656, 0),
    ("multimodal", "CLIP ViT-B/32", 151_277_313, 0),
    ("gan", "DCGAN (PyTorch tutorial)", 6_342_272, 0),
    ("dit", "DiT-XL/2", 674_834_720, 294_912),  # trainable + fixed = 675,129,632
    ("unet", "Stable Diffusion 1.5 UNet", 859_520_964, 0),
    ("detect", "ResNet-18 (classify)", 11_689_512, 0),
    ("detect", "ResNet-34 (classify)", 21_797_672, 0),
]


def test_BUILD_2_1_all_ten_templates_build_valid_v2_specs_at_defaults() -> None:
    assert len(TEMPLATE_ORDER) == 10
    summaries = list_templates()
    assert [s.id for s in summaries] == list(TEMPLATE_ORDER)
    for tid in TEMPLATE_ORDER:
        built = build_template(tid)
        assert not built.problems, f"{tid} default had problems: {built.problems}"
        assert built.spec is not None
        report = validate_graph_v2(built.spec, input_shapes=spec_input_shapes(built.spec))
        assert report.valid, f"{tid} spec invalid: {report.problems}"
        assert report.trainable_parameters == built.trainable_parameters, tid
        assert report.active_parameters == built.active_parameters, tid
        assert report.fixed_parameters == built.fixed_parameters, tid


@pytest.mark.parametrize(
    ("tid", "preset", "expected_trainable", "expected_fixed"), KNOWN_MODEL_COUNTS
)
def test_BUILD_2_1_AC1_twelve_known_models_match_exact_counts(
    tid: str,
    preset: str | None,
    expected_trainable: int,
    expected_fixed: int,
) -> None:
    built = build_template(tid, preset=preset)
    assert not built.problems, f"{tid}/{preset}: {built.problems}"
    assert built.spec is not None
    assert built.trainable_parameters == expected_trainable
    assert built.fixed_parameters == expected_fixed
    report = validate_graph_v2(built.spec, input_shapes=spec_input_shapes(built.spec))
    assert report.valid, f"{tid}/{preset}: {report.problems}"
    assert report.trainable_parameters == expected_trainable
    assert report.fixed_parameters == expected_fixed
    if tid == "dit" and preset == "DiT-XL/2":
        assert built.trainable_parameters + built.fixed_parameters == 675_129_632
        assert built.frozen_parameters == 83_653_863


@pytest.mark.parametrize("tid", TEMPLATE_ORDER)
def test_BUILD_2_3_AC1_diagram_block_counts_sum_to_total(tid: str) -> None:
    t = TEMPLATES[tid]
    variants: list[str | None] = [None, *t.presets.keys()]
    for preset in variants:
        built = build_template(tid, preset=preset)
        d_train, d_active, d_frozen, d_fixed = built.diagram.totals()
        assert d_train == built.trainable_parameters
        assert d_active == built.active_parameters
        assert d_frozen == built.frozen_parameters
        assert d_fixed == built.fixed_parameters


@pytest.mark.parametrize(
    ("tid", "overrides", "expected_field", "expected_code"),
    [
        ("decoder", {"d": 384, "heads": 5, "hd": 0}, "heads", "heads_do_not_divide"),
        ("decoder", {"heads": 6, "kv": 4}, "kv", "kv_heads_do_not_divide"),
        ("decoder", {"pos": "rope", "d": 384, "heads": 6, "hd": 63}, "hd", "odd_head_dim"),
        ("moe", {"experts": 4, "topk": 6}, "topk", "invalid_topk"),
        ("encoder", {"d": 256, "heads": 3}, "heads", "heads_do_not_divide"),
        ("encdec", {"d": 256, "heads": 5}, "heads", "heads_do_not_divide"),
        ("vit", {"image": 32, "patch": 5}, "patch", "patch_does_not_divide"),
        ("multimodal", {"image": 64, "patch": 6}, "patch", "patch_does_not_divide"),
        ("multimodal", {"vd": 256, "vh": 3}, "vh", "heads_do_not_divide"),
        ("multimodal", {"td": 256, "th": 5}, "th", "heads_do_not_divide"),
        ("dit", {"space": "latent", "image": 256, "patch": 3}, "patch", "patch_does_not_divide"),
        ("unet", {"base": 100}, "base", "groups_do_not_divide"),
        ("unet", {"space": "pixel", "image": 34, "mults": "1,2,2"}, "image", "grid_does_not_halve"),
        ("unet", {"base": 128, "heads": 5}, "heads", "heads_do_not_divide"),
        ("detect", {"image": 100}, "image", "image_not_divisible_by_32"),
    ],
)
def test_BUILD_2_2_AC1_cross_field_checks_name_the_field(
    tid: str,
    overrides: dict[str, object],
    expected_field: str,
    expected_code: str,
) -> None:
    built = build_template(tid, overrides)
    assert built.spec is None
    assert any(p.field == expected_field and p.code == expected_code for p in built.problems), (
        f"Expected ({expected_field}, {expected_code}) in {built.problems}"
    )
    # Diagram is still returned for SCR-08 Frame D
    assert built.diagram.cols


def test_BUILD_2_2_AC2_toggles_change_compiled_spec_and_counts() -> None:
    # Decoder: tie, norm, pos, mlp, bias, qk
    base_dec = build_template("decoder")
    untied = build_template("decoder", {"tie": False})
    assert untied.trainable_parameters > base_dec.trainable_parameters
    ln = build_template("decoder", {"norm": "layer"})
    assert ln.trainable_parameters > base_dec.trainable_parameters
    learned_pos = build_template("decoder", {"pos": "learned"})
    assert learned_pos.trainable_parameters > base_dec.trainable_parameters
    gelu = build_template("decoder", {"mlp": "gelu"})
    assert gelu.trainable_parameters < base_dec.trainable_parameters
    qk = build_template("decoder", {"qk": True})
    assert qk.trainable_parameters > base_dec.trainable_parameters

    # MoE: shared expert
    base_moe = build_template("moe")
    shared_moe = build_template("moe", {"shared": True})
    assert shared_moe.trainable_parameters > base_moe.trainable_parameters
    assert base_moe.active_parameters < base_moe.trainable_parameters

    # Multimodal: dual vs caption
    dual = build_template("multimodal", {"variant": "dual"})
    cap = build_template("multimodal", {"variant": "caption"})
    assert dual.spec is not None and cap.spec is not None
    assert "match" in dual.spec.outputs and "caption" in cap.spec.outputs

    # Detect: classify vs detect vs segment, fcos vs centernet
    det_fcos = build_template("detect", {"task": "detect", "head": "fcos"})
    det_cn = build_template("detect", {"task": "detect", "head": "centernet"})
    det_seg = build_template("detect", {"task": "segment"})
    det_cls = build_template("detect", {"task": "classify"})
    assert det_fcos.trainable_parameters != det_cn.trainable_parameters
    assert det_seg.spec is not None and "masks" in det_seg.spec.outputs
    assert det_cls.spec is not None and "logits" in det_cls.spec.outputs

    # Compatibility check
    ok_vit, _ = template_fits_dataset("vit", "labelled_images")
    bad_vit, reason_vit = template_fits_dataset("vit", "image_caption")
    assert ok_vit and not bad_vit and reason_vit is not None
    ok_cls, _ = template_fits_dataset("detect", "labelled_images", config={"task": "classify"})
    assert ok_cls
    # Range check returns out_of_range
    bad_range = check_template_config("vit", {**TEMPLATES["vit"].defaults, "layers": 999})
    assert any(p.field == "layers" and p.code == "out_of_range" for p in bad_range)


def test_BUILD_2_1_eligibility_gate_recommendations_and_dataset_reasons() -> None:
    """SCREENS v13 / ADR-0029 Addendum A: recommended template + dataset-specific reasons."""
    parallel = {
        t.id: t
        for t in list_templates(
            dataset_type="parallel_text", dataset_name="iitb50k", languages=("en", "hi")
        )
    }
    assert parallel["encdec"].compatible is True
    assert parallel["encdec"].recommended is True
    assert (
        parallel["encdec"].recommended_reason and "iitb50k" in parallel["encdec"].recommended_reason
    )
    assert parallel["vit"].compatible is False
    assert parallel["vit"].incompatible_reason is not None
    assert "iitb50k" in parallel["vit"].incompatible_reason
    assert "en → hi" in parallel["vit"].incompatible_reason

    images = {
        t.id: t for t in list_templates(dataset_type="labelled_images", dataset_name="cifar10")
    }
    assert images["detect"].compatible is True
    assert images["detect"].recommended is True
    assert images["detect"].defaults["task"] == "classify"
    assert images["vit"].compatible is True
    assert images["encdec"].compatible is False
    assert (
        images["encdec"].incompatible_reason and "cifar10" in images["encdec"].incompatible_reason
    )
