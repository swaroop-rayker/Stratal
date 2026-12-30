"""Unit tests for remote header-only Hugging Face model inspection via HTTP Range
(REG-1.6 / REG-1.9 / REG-1.11)."""

from __future__ import annotations

import io
import json
import struct
from typing import Any, BinaryIO

import pytest

from stratal.core.errors import HeaderTooLarge, PickleRefused, ValidationFailed
from stratal.pretrained.remote_inspect import (
    inspect_hf_repo,
    read_remote_safetensors_header,
)


def _make_safetensors_bytes(tensors: dict[str, tuple[str, list[int], int]]) -> bytes:
    """Build a synthetic safetensors file with valid header and zero-padded body."""
    header: dict[str, Any] = {}
    offset = 0
    for name, (dtype, shape, nbytes) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    hdr = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + (b"\x00" * offset)


def _range_opener_for(blobs: dict[str, bytes], calls: list[tuple[str, int, int]]) -> Any:
    def fetch(url: str, start: int, end_inclusive: int) -> bytes:
        calls.append((url, start, end_inclusive))
        for needle, data in blobs.items():
            if needle in url:
                return data[start : end_inclusive + 1]
        raise AssertionError(f"Unexpected range URL: {url}")

    return fetch


def _opener_for(responses: dict[str, bytes]) -> Any:
    def opener(url: str) -> BinaryIO:
        for needle, data in responses.items():
            if needle in url:
                return io.BytesIO(data)
        raise AssertionError(f"Unexpected URL: {url}")

    return opener


def test_REG_1_9_remote_safetensors_range_reads_header_only_and_handles_two_rtt() -> None:
    # Small header: single 64 KiB probe suffices; zero weight bytes beyond header needed
    st = _make_safetensors_bytes({"fc.weight": ("BF16", [16, 16], 512)})
    calls: list[tuple[str, int, int]] = []
    # Pretend the remote file is 10 GB on disk, with the valid header at offset 0
    fake_total_size = 10 * 1024 * 1024 * 1024
    sh = read_remote_safetensors_header(
        "https://huggingface.co/org/model/resolve/sha/model.safetensors",
        file_size=fake_total_size,
        name="model.safetensors",
        range_opener=_range_opener_for({"model.safetensors": st}, calls),
    )
    assert len(calls) == 1
    assert calls[0][1] == 0 and calls[0][2] == 65535
    assert sh.tensors[0].name == "fc.weight"
    assert sh.tensors[0].parameters == 256

    # Large header > 64 KiB: triggers second exact Range request for remaining header bytes only
    big_tensors = {f"layers.{i}.proj.weight": ("BF16", [8, 8], 128) for i in range(1200)}
    big_st = _make_safetensors_bytes(big_tensors)
    hdr_len = struct.unpack("<Q", big_st[:8])[0]
    assert 8 + hdr_len > 65536
    calls2: list[tuple[str, int, int]] = []
    sh2 = read_remote_safetensors_header(
        "https://huggingface.co/org/big/resolve/sha/model.safetensors",
        file_size=len(big_st) + 5_000_000_000,
        name="model.safetensors",
        range_opener=_range_opener_for({"model.safetensors": big_st}, calls2),
    )
    assert len(calls2) == 2
    assert calls2[1][1] == 65536
    assert calls2[1][2] == 8 + hdr_len - 1
    assert len(sh2.tensors) == 1200


def test_REG_1_9_remote_safetensors_refuses_pickle_magic_and_oversize_header() -> None:
    calls: list[tuple[str, int, int]] = []
    with pytest.raises(PickleRefused):
        read_remote_safetensors_header(
            "https://huggingface.co/org/bad/resolve/sha/model.safetensors",
            file_size=1024,
            name="model.safetensors",
            range_opener=_range_opener_for(
                {"model.safetensors": b"PK\x03\x04fake-pickle-data"}, calls
            ),
        )

    huge_hdr = struct.pack("<Q", 200 * 1024 * 1024) + b"{" * 32
    with pytest.raises(HeaderTooLarge):
        read_remote_safetensors_header(
            "https://huggingface.co/org/huge/resolve/sha/model.safetensors",
            file_size=500 * 1024 * 1024,
            name="model.safetensors",
            range_opener=_range_opener_for({"model.safetensors": huge_hdr}, calls),
        )


def test_REG_1_11_inspect_hf_diffusers_pipeline_switches_components_with_zero_weight_download() -> (
    None
):
    sha = "a" * 40
    info = {
        "sha": sha,
        "gated": False,
        "library_name": "diffusers",
        "pipeline_tag": "text-to-image",
        "cardData": {"license": "apache-2.0"},
    }
    tx_st = _make_safetensors_bytes(
        {
            "transformer_blocks.0.attn.to_q.weight": ("BF16", [128, 128], 32768),
            "transformer_blocks.0.attn.to_v.weight": ("BF16", [128, 128], 32768),
            "transformer_blocks.1.attn.to_q.weight": ("BF16", [128, 128], 32768),
            "transformer_blocks.1.attn.to_v.weight": ("BF16", [128, 128], 32768),
            "proj_out.weight": ("BF16", [64, 128], 16384),
        }
    )
    vae_st = _make_safetensors_bytes(
        {
            "encoder.conv_in.weight": ("BF16", [64, 3, 3, 3], 3456),
            "decoder.conv_out.weight": ("BF16", [3, 64, 3, 3], 3456),
        }
    )
    tree = [
        {"type": "file", "path": "model_index.json", "size": 300},
        {"type": "file", "path": "transformer/config.json", "size": 200},
        {
            "type": "file",
            "path": "transformer/diffusion_pytorch_model.safetensors",
            "lfs": {"size": 20_000_000_000, "oid": "1" * 64},
        },
        {"type": "file", "path": "vae/config.json", "size": 150},
        {
            "type": "file",
            "path": "vae/diffusion_pytorch_model.safetensors",
            "lfs": {"size": 335_000_000, "oid": "2" * 64},
        },
    ]
    model_index = {
        "_class_name": "QwenImagePipeline",
        "transformer": ["diffusers", "QwenImageTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
    }
    tx_cfg = {"_class_name": "QwenImageTransformer2DModel", "num_layers": 60, "in_channels": 64}
    vae_cfg = {"_class_name": "AutoencoderKL", "latent_channels": 16}

    opener = _opener_for(
        {
            "/tree/": json.dumps(tree).encode(),
            "/api/models/Qwen/Qwen-Image-2.1": json.dumps(info).encode(),
            "model_index.json": json.dumps(model_index).encode(),
            "transformer/config.json": json.dumps(tx_cfg).encode(),
            "vae/config.json": json.dumps(vae_cfg).encode(),
        }
    )
    calls: list[tuple[str, int, int]] = []
    range_opener = _range_opener_for(
        {
            "transformer/diffusion_pytorch_model.safetensors": tx_st,
            "vae/diffusion_pytorch_model.safetensors": vae_st,
        },
        calls,
    )

    # Default selects 'transformer'
    rep = inspect_hf_repo("Qwen/Qwen-Image-2.1", opener=opener, range_opener=range_opener)
    assert rep.source_kind == "huggingface"
    assert rep.active_component == "transformer"
    assert [c.name for c in rep.components] == ["transformer", "vae"]
    assert rep.unique_parameters == 4 * 128 * 128 + 64 * 128
    assert rep.diagram is not None and len(rep.diagram["cols"]) > 0
    assert rep.metadata["pipeline_class"] == "QwenImagePipeline"
    assert rep.metadata["raw_config"]["num_layers"] == 60
    assert rep.header_bytes_read < 100_000
    assert rep.disk_bytes > 20_000_000_000
    # Only the transformer header was probed via Range
    assert len(calls) == 1 and "transformer/" in calls[0][0]

    # Switching component to 'vae' inspects only VAE
    rep_vae = inspect_hf_repo(
        "Qwen/Qwen-Image-2.1", component="vae", opener=opener, range_opener=range_opener
    )
    assert rep_vae.active_component == "vae"
    assert rep_vae.unique_parameters == 2 * (64 * 3 * 3 * 3)
    assert rep_vae.metadata["raw_config"]["latent_channels"] == 16


def test_REG_1_9_inspect_hf_refuses_gated_repo() -> None:
    opener = _opener_for(
        {
            "/api/models/org/private": json.dumps({"sha": "b" * 40, "gated": "manual"}).encode(),
        }
    )
    with pytest.raises(ValidationFailed, match="gated"):
        inspect_hf_repo("org/private", opener=opener)
