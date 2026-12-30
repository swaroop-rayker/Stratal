"""Unit tests for external model onboarding — Hub propose & Local PC import (REG-1.6, E-034)."""

from __future__ import annotations

import base64
import io
import json
import struct
from pathlib import Path
from typing import Any, BinaryIO, get_args

from stratal.pretrained.catalog import Role
from stratal.pretrained.local_import import (
    PreflightFile,
    list_local_folders,
    preflight_upload,
    receive_upload_file,
    scan_local_folder,
)
from stratal.pretrained.propose import propose_hf_model
from stratal.pretrained.status import ROLE_STAGES, STOPS, USES


def _make_safetensors_bytes(tensors: dict[str, tuple[str, list[int], bytes]]) -> bytes:
    header: dict[str, Any] = {}
    body = bytearray()
    offset = 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        body.extend(raw)
        offset += len(raw)
    hdr = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + bytes(body)


def _fake_hub(responses: dict[str, bytes]) -> Any:
    def opener(url: str) -> BinaryIO:
        for needle, payload in responses.items():
            if needle in url:
                return io.BytesIO(payload)
        raise AssertionError(f"Unexpected URL requested: {url}")

    return opener


def test_REG_1_6_every_new_role_is_in_uses_stops_and_stages() -> None:
    """E-034 guard: encoder_base, vision_base, and seq2seq_base exist in all three tables."""
    roles = set(get_args(Role))
    assert {"encoder_base", "vision_base", "seq2seq_base"} <= roles
    assert set(USES) == roles
    assert set(STOPS) == roles
    assert set(ROLE_STAGES) == roles


def test_REG_1_6_hf_propose_distilbert_metadata_only() -> None:
    sha = "1" * 40
    info = {
        "sha": sha,
        "gated": False,
        "cardData": {"license": "apache-2.0"},
    }
    tree = [
        {"type": "file", "path": "config.json", "size": 512, "oid": "a" * 40},
        {
            "type": "file",
            "path": "model.safetensors",
            "size": 268_000_000,
            "lfs": {"oid": "b" * 64, "size": 268_000_000},
        },
        {"type": "file", "path": "pytorch_model.bin", "size": 268_000_000, "oid": "c" * 40},
        {"type": "file", "path": "tokenizer.json", "size": 466_000, "oid": "d" * 40},
    ]
    cfg = {
        "model_type": "distilbert",
        "dim": 768,
        "n_layers": 6,
        "hidden_dim": 3072,
        "n_heads": 12,
        "vocab_size": 30522,
    }
    opener = _fake_hub(
        {
            "/api/models/distilbert/distilbert-base-uncased/tree/": json.dumps(tree).encode(),
            "/api/models/distilbert/distilbert-base-uncased": json.dumps(info).encode(),
            "/resolve/": json.dumps(cfg).encode(),
        }
    )
    prop = propose_hf_model("distilbert/distilbert-base-uncased", opener=opener)
    assert prop.approved_for_catalog is True
    assert prop.role == "encoder_base"
    assert prop.family == "distilbert"
    assert prop.licence == "apache-2.0"
    assert any(f.path == "model.safetensors" for f in prop.included_files)
    assert any(rf.path == "pytorch_model.bin" for rf in prop.refused_files)
    assert "PretrainedModel(" in prop.catalog_snippet


def test_REG_1_6_AC1_hf_refuses_pickle_remote_code_gated_unsupported_and_oversize() -> None:
    sha = "2" * 40
    # 1. Pickle-only + gated + auto_map + unsupported model_type
    info = {"sha": sha, "gated": "manual", "tags": ["license:mit"]}
    tree = [
        {"type": "file", "path": "config.json", "size": 200, "oid": "a" * 40},
        {"type": "file", "path": "pytorch_model.bin", "size": 100_000, "oid": "b" * 40},
        {"type": "file", "path": "modeling_custom.py", "size": 12_000, "oid": "c" * 40},
    ]
    opener = _fake_hub(
        {
            "/tree/": json.dumps(tree).encode(),
            "/api/models/org/bad-model": json.dumps(info).encode(),
        }
    )
    prop = propose_hf_model("org/bad-model", opener=opener)
    codes = {i.code for i in prop.issues}
    assert prop.approved_for_catalog is False
    assert {"gated_repo", "no_safetensors"} <= codes
    assert any(rf.path == "modeling_custom.py" for rf in prop.refused_files)

    # 2. Ungated with auto_map and unsupported architecture
    info2 = {"sha": sha, "gated": False}
    tree2 = [
        {"type": "file", "path": "config.json", "size": 200, "oid": "a" * 40},
        {
            "type": "file",
            "path": "model.safetensors",
            "size": 50_000_000,
            "lfs": {"oid": "e" * 64, "size": 50_000_000},
        },
    ]
    cfg2 = {"model_type": "exotic_net", "auto_map": {"AutoModel": "modeling.Exotic"}}
    opener2 = _fake_hub(
        {
            "/tree/": json.dumps(tree2).encode(),
            "/api/models/org/remote-code": json.dumps(info2).encode(),
            "/resolve/": json.dumps(cfg2).encode(),
        }
    )
    prop2 = propose_hf_model("org/remote-code", opener=opener2)
    codes2 = {i.code for i in prop2.issues}
    assert prop2.approved_for_catalog is False
    assert {"remote_code_required", "unsupported_architecture"} <= codes2

    # 3. Oversized 14B LLM exceeds NFR-1 VRAM cap
    tree3 = [
        {"type": "file", "path": "config.json", "size": 300, "oid": "a" * 40},
        {
            "type": "file",
            "path": "model.safetensors",
            "size": 28_000_000_000,
            "lfs": {"oid": "f" * 64, "size": 28_000_000_000},
        },
    ]
    cfg3 = {
        "model_type": "llama",
        "hidden_size": 5120,
        "num_hidden_layers": 40,
        "intermediate_size": 13824,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "vocab_size": 128256,
    }
    opener3 = _fake_hub(
        {
            "/tree/": json.dumps(tree3).encode(),
            "/api/models/org/huge-14b": json.dumps(info2).encode(),
            "/resolve/": json.dumps(cfg3).encode(),
        }
    )
    prop3 = propose_hf_model("org/huge-14b", opener=opener3)
    assert prop3.approved_for_catalog is False
    assert any(i.code == "exceeds_vram_budget" for i in prop3.issues)


def test_REG_1_6_diffusers_pipeline_is_inspectable_only_with_clear_reason() -> None:
    """Multi-component diffusers repos (e.g. Qwen/Qwen-Image-2.1) can be inspected without
    downloading, reporting real pipeline metadata and disabling download with one clear reason."""
    sha = "3" * 40
    info = {
        "sha": sha,
        "gated": False,
        "library_name": "diffusers",
        "pipeline_tag": "text-to-image",
        "cardData": {"license": "apache-2.0"},
    }
    tree = [
        {"type": "file", "path": "model_index.json", "size": 420, "oid": "a" * 40},
        {
            "type": "file",
            "path": "transformer/diffusion_pytorch_model.safetensors",
            "size": 12_000_000_000,
            "lfs": {"oid": "b" * 64, "size": 12_000_000_000},
        },
        {
            "type": "file",
            "path": "vae/diffusion_pytorch_model.safetensors",
            "size": 335_000_000,
            "lfs": {"oid": "c" * 64, "size": 335_000_000},
        },
    ]
    model_index = {
        "_class_name": "QwenImagePipeline",
        "_diffusers_version": "0.35.0",
        "transformer": ["diffusers", "QwenImageTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "text_encoder": ["transformers", "Qwen2_5_VLForConditionalGeneration"],
    }
    opener = _fake_hub(
        {
            "/tree/": json.dumps(tree).encode(),
            "/api/models/Qwen/Qwen-Image-2.1": json.dumps(info).encode(),
            "model_index.json": json.dumps(model_index).encode(),
        }
    )
    prop = propose_hf_model("Qwen/Qwen-Image-2.1", opener=opener)
    assert prop.approved_for_catalog is False
    assert prop.role == ""
    assert prop.weights_bytes == 12_335_000_000
    assert prop.config_summary["pipeline_class"] == "QwenImagePipeline"
    assert prop.config_summary["components"] == ["text_encoder", "transformer", "vae"]
    assert [i.code for i in prop.issues] == ["diffusers_pipeline_not_supported"]
    assert "5.1 GB" in prop.issues[0].detail


def test_REG_1_6_local_folder_scan_and_disguised_pickle_refusal(tmp_path: Path) -> None:
    root = tmp_path / "local-models"
    good = root / "my-vit"
    good.mkdir(parents=True)
    st_bytes = _make_safetensors_bytes({"weight": ("F32", [2, 2], b"\x00" * 16)})
    (good / "model.safetensors").write_bytes(st_bytes)
    (good / "pytorch_model.bin").write_bytes(b"PK\x03\x04fake-pickle")
    (good / "config.json").write_text(
        json.dumps(
            {
                "model_type": "vit",
                "hidden_size": 768,
                "num_hidden_layers": 12,
                "intermediate_size": 3072,
                "num_attention_heads": 12,
                "image_size": 224,
                "patch_size": 16,
            }
        ),
        encoding="utf-8",
    )
    (good / "LICENSE").write_text("Apache License, Version 2.0", encoding="utf-8")

    folders = list_local_folders([("local_models", root)])
    assert len(folders) == 1 and folders[0].name == "my-vit" and folders[0].has_safetensors

    prop = scan_local_folder(root, "my-vit")
    assert prop.approved_for_catalog is True
    assert prop.role == "vision_base"
    assert prop.family == "vit"
    assert prop.licence == "Apache-2.0"
    assert any(rf.path == "pytorch_model.bin" for rf in prop.refused_files)

    # Disguised pickle renamed to .safetensors must be refused!
    bad = root / "sneaky"
    bad.mkdir(parents=True)
    (bad / "model.safetensors").write_bytes(b"PK\x03\x04renamed-zip-pickle-payload")
    (bad / "config.json").write_text(json.dumps({"model_type": "vit"}), encoding="utf-8")
    bad_prop = scan_local_folder(root, "sneaky")
    assert bad_prop.approved_for_catalog is False
    assert any(i.code == "pickle_disguised" for i in bad_prop.issues)


def test_REG_1_6_browser_upload_preflight_and_stream_receive(tmp_path: Path) -> None:
    st_bytes = _make_safetensors_bytes({"w": ("F32", [2, 2], b"\x00" * 16)})
    cfg = {
        "model_type": "distilbert",
        "dim": 768,
        "n_layers": 6,
        "hidden_dim": 3072,
        "n_heads": 12,
        "vocab_size": 30522,
    }
    prop, session_id = preflight_upload(
        tmp_path,
        folder_name="local-distilbert",
        files=[
            PreflightFile(
                "model.safetensors",
                len(st_bytes),
                head_b64=base64.b64encode(st_bytes[:64]).decode("ascii"),
            ),
            PreflightFile("config.json", 120),
            PreflightFile("pytorch_model.bin", 9999),
        ],
        config_json=cfg,
        license_text="MIT License\nPermission is hereby granted, free of charge...",
    )
    assert prop.approved_for_catalog is True
    assert session_id is not None
    assert prop.licence == "MIT"
    assert any(rf.path == "pytorch_model.bin" for rf in prop.refused_files)

    r1 = receive_upload_file(
        tmp_path, session_id, "model.safetensors", [st_bytes[:10], st_bytes[10:]]
    )
    assert r1["size"] == len(st_bytes)
    assert r1["received_count"] == 1
