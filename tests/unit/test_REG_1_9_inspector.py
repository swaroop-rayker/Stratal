"""REG-1.9 & REG-1.10 unit tests: pure-Python safetensors/GGUF header-only inspector."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any

import pytest

from stratal.build.arch_templates import build_template
from stratal.core.errors import (
    HeaderTooLarge,
    MalformedHeader,
    PathOutsideRoot,
    PickleRefused,
)
from stratal.pretrained.inspect import (
    MAX_HEADER_BYTES,
    inspect_path,
    inspect_pretrained_model,
    list_inspect_files,
    read_gguf_header,
    read_safetensors_header,
    resolve_contained,
)


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    """Write a minimal valid safetensors file with exact header offsets and zero-byte body."""
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        # Use zero-byte spans so synthetic large shapes stay valid for header-only tests.
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset]}
    raw_hdr = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr)


def _write_gguf_v3(
    path: Path,
    *,
    meta: dict[str, tuple[int, Any]],
    tensors: list[tuple[str, list[int], int]],
    big_array_len: int = 0,
) -> None:
    """Write a minimal valid GGUF v3 header (no weight payload needed for header-only reader)."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)  # version 3
    buf += struct.pack("<Q", len(tensors))
    kv_count = len(meta) + (1 if big_array_len > 0 else 0)
    buf += struct.pack("<Q", kv_count)

    def _wstr(s: str) -> None:
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)) + b)

    for k, (vtype, val) in meta.items():
        _wstr(k)
        buf += struct.pack("<I", vtype)
        if vtype == 8:
            _wstr(str(val))
        elif vtype == 4:
            buf += struct.pack("<I", int(val))
        else:
            raise ValueError(vtype)

    if big_array_len > 0:
        _wstr("tokenizer.ggml.tokens")
        buf += struct.pack("<I", 9)  # ARRAY
        buf += struct.pack("<I", 8)  # STRING elements
        buf += struct.pack("<Q", big_array_len)
        for i in range(big_array_len):
            _wstr(f"t{i}")

    for name, dims, ggml_type in tensors:
        _wstr(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<I", ggml_type)
        buf += struct.pack("<Q", 0)  # offset

    path.write_bytes(bytes(buf))


def test_REG_1_9_AC1_safetensors_refuses_pickle_oversize_malformed_and_escapes(
    tmp_path: Path,
) -> None:
    # 1. Pickle extensions refused immediately
    for ext in (".bin", ".pt", ".pth", ".pkl"):
        p = tmp_path / f"model{ext}"
        p.write_bytes(b"anything")
        with pytest.raises(PickleRefused):
            read_safetensors_header(p)

    # 2. Pickle/ZIP magic disguised as .safetensors refused
    fake_zip = tmp_path / "disguised.safetensors"
    fake_zip.write_bytes(b"PK\x03\x04" + b"\x00" * 32)
    with pytest.raises(PickleRefused):
        read_safetensors_header(fake_zip)

    # 3. Oversize header (>100 MiB declared) refused before reading body
    huge = tmp_path / "huge.safetensors"
    huge.write_bytes(struct.pack("<Q", MAX_HEADER_BYTES + 1) + b"{}")
    with pytest.raises(HeaderTooLarge):
        read_safetensors_header(huge)

    # 4. Truncated / malformed JSON refused
    trunc = tmp_path / "trunc.safetensors"
    trunc.write_bytes(struct.pack("<Q", 500) + b"{}")
    with pytest.raises(MalformedHeader):
        read_safetensors_header(trunc)

    # 5. Path traversal and symlink escape refused
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"x")
    root = tmp_path / "inspect"
    root.mkdir()
    with pytest.raises(PathOutsideRoot):
        resolve_contained(root, "../outside.safetensors")

    link = root / "escape.safetensors"
    try:
        os.symlink(outside, link)
    except OSError:
        pass
    else:
        with pytest.raises(PathOutsideRoot):
            resolve_contained(root, "escape.safetensors")


def test_REG_1_9_AC1_gguf_v3_reads_metadata_skips_giant_arrays_and_maps_decoder(
    tmp_path: Path,
) -> None:
    gpath = tmp_path / "tiny-qwen3.gguf"
    _write_gguf_v3(
        gpath,
        meta={
            "general.architecture": (8, "qwen3"),
            "qwen3.block_count": (4, 2),
            "qwen3.embedding_length": (4, 64),
            "qwen3.attention.head_count": (4, 4),
            "qwen3.attention.head_count_kv": (4, 2),
            "qwen3.attention.key_length": (4, 16),
            "qwen3.feed_forward_length": (4, 128),
            "qwen3.context_length": (4, 256),
        },
        tensors=[
            ("token_embd.weight", [64, 512], 12),  # Q4_K
            ("blk.0.attn_q.weight", [64, 64], 12),
            ("blk.1.attn_q.weight", [64, 64], 12),
            ("blk.0.attn_q_norm.weight", [16], 0),
            ("blk.1.attn_q_norm.weight", [16], 0),
        ],
        big_array_len=5000,  # > 4096 -> skipped cleanly
    )
    gh = read_gguf_header(gpath)
    assert gh.version == 3
    assert gh.metadata["tokenizer.ggml.tokens"] == "<skipped: 5,000 items>"
    assert len(gh.tensors) == 5

    rep = inspect_path(
        gpath, source_kind="inspect_file", source_id=gpath.name, display_name=gpath.name
    )
    assert rep.format == "GGUF v3"
    assert rep.builder_template is not None
    assert rep.builder_template.template_id == "decoder"
    assert rep.builder_template.params["qk"] is True
    assert any(g.pattern == "blk.N.attn_q.weight" and g.count == 2 for g in rep.tensor_groups)


def test_REG_1_10_AC1_qwen3_safetensors_maps_to_decoder_and_matches_builder_count(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "tiny-qwen3"
    model_dir.mkdir()
    # Small Qwen3 shape with tied lm_head.weight stored redundantly in shard 2
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": 256,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 128,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000,
        "tie_word_embeddings": True,
        "max_position_embeddings": 128,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    tensors: dict[str, tuple[str, list[int]]] = {
        "model.embed_tokens.weight": ("BF16", [256, 64]),
        "model.norm.weight": ("BF16", [64]),
        "lm_head.weight": ("BF16", [256, 64]),  # duplicated tied weight
    }
    for i in range(2):
        tensors[f"model.layers.{i}.input_layernorm.weight"] = ("BF16", [64])
        tensors[f"model.layers.{i}.post_attention_layernorm.weight"] = ("BF16", [64])
        tensors[f"model.layers.{i}.self_attn.q_proj.weight"] = ("BF16", [64, 64])
        tensors[f"model.layers.{i}.self_attn.k_proj.weight"] = ("BF16", [32, 64])
        tensors[f"model.layers.{i}.self_attn.v_proj.weight"] = ("BF16", [32, 64])
        tensors[f"model.layers.{i}.self_attn.o_proj.weight"] = ("BF16", [64, 64])
        tensors[f"model.layers.{i}.self_attn.q_norm.weight"] = ("BF16", [16])
        tensors[f"model.layers.{i}.self_attn.k_norm.weight"] = ("BF16", [16])
        tensors[f"model.layers.{i}.mlp.gate_proj.weight"] = ("BF16", [128, 64])
        tensors[f"model.layers.{i}.mlp.up_proj.weight"] = ("BF16", [128, 64])
        tensors[f"model.layers.{i}.mlp.down_proj.weight"] = ("BF16", [64, 128])

    _write_safetensors(model_dir / "model.safetensors", tensors)
    rep = inspect_path(
        model_dir, source_kind="inspect_file", source_id="tiny-qwen3", display_name="tiny-qwen3"
    )

    assert rep.template_match is True
    assert rep.template_delta == 0
    assert len(rep.adjustments) == 1
    assert rep.adjustments[0].name == "lm_head.weight"
    assert rep.builder_template is not None
    assert rep.builder_template.template_id == "decoder"
    assert rep.builder_template.total_parameters == rep.unique_parameters

    # REG-1.10.AC1: opening in builder produces identical parameter count
    rebuilt = build_template(rep.builder_template.template_id, rep.builder_template.params)
    assert rebuilt.trainable_parameters == rep.unique_parameters


def test_REG_1_9_unmapped_architecture_builds_module_tree_fallback(tmp_path: Path) -> None:
    model_dir = tmp_path / "florence"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {"architectures": ["Florence2ForConditionalGeneration"], "model_type": "florence2"}
        ),
        encoding="utf-8",
    )
    _write_safetensors(
        model_dir / "model.safetensors",
        {
            "vision_tower.convs.0.weight": ("F16", [64, 3, 3, 3]),
            "vision_tower.blocks.0.weight": ("F16", [64, 64]),
            "language_model.encoder.weight": ("F16", [128, 64]),
            "language_model.decoder.weight": ("F16", [128, 64]),
        },
    )
    rep = inspect_path(
        model_dir, source_kind="inspect_file", source_id="florence", display_name="Florence"
    )
    assert rep.builder_template is None
    assert rep.diagram is not None
    assert rep.module_tree
    paths = {n.path for n in rep.module_tree}
    assert "vision_tower" in paths and "language_model" in paths
    from stratal.build.arch_templates import TemplateDiagram

    diag = TemplateDiagram.model_validate(rep.diagram)
    assert len(diag.cols) >= 2
    assert diag.totals()[0] == rep.unique_parameters


def test_REG_1_9_list_inspect_files_reports_ready_and_refused(tmp_path: Path) -> None:
    (tmp_path / "bad.bin").write_bytes(b"pickle")
    (tmp_path / "huge.safetensors").write_bytes(struct.pack("<Q", MAX_HEADER_BYTES + 1) + b"{}")
    _write_safetensors(tmp_path / "good.safetensors", {"w": ("F32", [10, 10])})

    items = {e.name: e for e in list_inspect_files(tmp_path)}
    assert items["bad.bin"].status == "refused"
    assert items["bad.bin"].refusal_code == "pickle_refused"
    assert items["huge.safetensors"].status == "refused"
    assert items["huge.safetensors"].refusal_code == "header_too_large"
    assert items["good.safetensors"].status == "ready"


def test_E043_inspect_pretrained_uses_models_dir_and_revision(tmp_path: Path) -> None:
    """E-043 guard: inspect_pretrained_model resolves ``data_dir/models/<name>/<revision>``."""
    from stratal.pretrained.catalog import STAMP, get_model, model_dir
    from stratal.pretrained.status import models_dir

    target = model_dir(models_dir(tmp_path), get_model("opus-mt-hi-en"))
    target.mkdir(parents=True)
    (target / STAMP).write_text('{"name":"opus-mt-hi-en"}', encoding="utf-8")
    _write_safetensors(target / "model.safetensors", {"encoder.weight": ("F32", [16, 16])})
    rep = inspect_pretrained_model(tmp_path, "opus-mt-hi-en")
    assert rep.unique_parameters == 256
    assert rep.source_id == "opus-mt-hi-en"


def test_REG_1_11_AC1_generates_exact_diagram_for_unique_complex_hybrid_model(
    tmp_path: Path,
) -> None:
    """REG-1.11.AC1: arbitrary multi-branch hybrid model with identical repeats AND heterogeneous
    stages generates a multi-column diagram with exact parameter counts and no template match."""
    from stratal.build.arch_templates import DiagramGroup, TemplateDiagram

    model_dir = tmp_path / "custom_tri_hybrid"
    model_dir.mkdir()
    tensors: dict[str, tuple[str, list[int]]] = {
        "audio_encoder.stem.weight": ("F16", [64, 1, 7]),
        "audio_encoder.stem.bias": ("F16", [64]),
        "vision_branch.stages.0.conv.weight": ("F16", [32, 3, 3, 3]),
        "vision_branch.stages.0.norm.weight": ("F16", [32]),
        "vision_branch.stages.1.conv.weight": ("F16", [64, 32, 3, 3]),
        "vision_branch.stages.1.norm.weight": ("F16", [64]),
        "fusion_head.proj.weight": ("F16", [128, 128]),
        "fusion_head.proj.bias": ("F16", [128]),
        "fusion_head.out.weight": ("F16", [10, 128]),
    }
    for i in range(3):
        tensors[f"audio_encoder.blocks.{i}.attn.q_proj.weight"] = ("F16", [64, 64])
        tensors[f"audio_encoder.blocks.{i}.attn.k_proj.weight"] = ("F16", [64, 64])
        tensors[f"audio_encoder.blocks.{i}.attn.v_proj.weight"] = ("F16", [64, 64])
        tensors[f"audio_encoder.blocks.{i}.ffn.w1.weight"] = ("F16", [256, 64])
        tensors[f"audio_encoder.blocks.{i}.ffn.w2.weight"] = ("F16", [64, 256])
        tensors[f"audio_encoder.blocks.{i}.norm.weight"] = ("F16", [64])

    _write_safetensors(model_dir / "model.safetensors", tensors)
    (model_dir / "config.json").write_text(
        json.dumps({"architectures": ["NovelTriModalHybridV9"]}), encoding="utf-8"
    )

    rep = inspect_path(
        model_dir,
        source_kind="inspect_file",
        source_id="custom_tri_hybrid",
        display_name="custom_tri_hybrid",
    )
    assert rep.builder_template is None
    assert rep.diagram is not None

    diag = TemplateDiagram.model_validate(rep.diagram)
    assert len(diag.cols) == 3
    audio_col = next(c for c in diag.cols if c.key == "audio_encoder")
    audio_groups = [it for it in audio_col.items if isinstance(it, DiagramGroup)]
    assert any(g.count == 3 for g in audio_groups)
    vis_col = next(c for c in diag.cols if c.key == "vision_branch")
    vis_groups = [it for it in vis_col.items if isinstance(it, DiagramGroup)]
    assert len(vis_groups) == 2
    assert all(g.count == 1 for g in vis_groups)
    assert len(diag.links) >= 2
    assert diag.totals()[0] == rep.unique_parameters


def test_REG_1_9_AC2_pulled_models_on_disk_match_headers() -> None:
    """Check every pulled allow-list model mounted under /data/models (if any exist)."""
    from stratal.build.arch_templates import TemplateDiagram
    from stratal.pretrained.status import states

    data_dir = Path("/data")
    if not (data_dir / "models").is_dir():
        return
    for st in states(data_dir):
        if not st.pulled:
            continue
        rep = inspect_pretrained_model(data_dir, st.model.name)
        assert rep.unique_parameters == rep.headers_total + sum(a.delta for a in rep.adjustments)
        assert rep.tensor_count > 0
        assert rep.header_bytes_read <= MAX_HEADER_BYTES
        assert rep.diagram is not None
        diag = TemplateDiagram.model_validate(rep.diagram)
        assert diag.cols
        assert diag.totals()[0] == rep.unique_parameters
