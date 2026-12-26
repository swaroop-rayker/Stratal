"""BUILD-2.10: read-only PyTorch code generation and safe JSON import/export (ADR-0029 §7).

Pure-Python tests run in ``dev``. Generated code is parsed with ``ast.parse`` for syntax
validity and NEVER executed (NFR-8).
"""

import ast
import json
from typing import Any

import pytest

from stratal.build import layers as L1
from stratal.build.codegen import generate_pytorch_code, import_spec_json
from stratal.build.library import parse_layer_v2
from stratal.build.shapes import Shape
from stratal.build.spec import chain, structure_hash
from stratal.build.spec_v2 import (
    BlockCall,
    BlockDef,
    EdgeV2,
    GraphSpecV2,
    InputSpec,
    NodeAdvanced,
    NodeV2,
    OutputSpec,
    structure_hash_v2,
    validate_graph_v2,
)
from stratal.core.errors import ValidationFailed


def _node(nid: str, layer: dict[str, Any], *, advanced: NodeAdvanced | None = None) -> NodeV2:
    return NodeV2(id=nid, layer=parse_layer_v2(layer), advanced=advanced or NodeAdvanced())


def _sample_v2_spec() -> GraphSpecV2:
    blk = BlockDef.model_validate(
        {
            "params": [{"name": "heads", "type": "int", "default": 4}],
            "inputs": ["x"],
            "outputs": ["y"],
            "nodes": [
                {"id": "norm", "layer": {"type": "layer_norm"}},
                {"id": "attn", "layer": {"type": "attention", "num_heads": {"$param": "heads"}}},
                {"id": "add", "layer": {"type": "add"}},
            ],
            "edges": [
                ["x", "norm"],
                ["norm", "attn"],
                ["x", "add.a"],
                ["attn", "add.b"],
                ["add", "y"],
            ],
        }
    )
    return GraphSpecV2(
        label="image_text_moe",
        inputs={
            "image": InputSpec(kind="image", dims=(3, 64, 64), source="image"),
            "caption": InputSpec(kind="tokens", dims=(48,), vocab=16_000, source="caption"),
        },
        blocks={"ImgBlock": blk},
        nodes=[
            _node("patchify", {"type": "patchify", "patch_size": 8, "out_channels": 128}),
            NodeV2(id="img_enc", block=BlockCall(name="ImgBlock", repeat=4, args={"heads": 4})),
            _node("embed", {"type": "embedding", "embedding_dim": 128}),
            _node("fuse", {"type": "cross_attention", "num_heads": 4, "norm": "pre_layer"}),
            _node(
                "lm_head",
                {"type": "linear", "out_features": 16_000, "bias": False},
                advanced=NodeAdvanced(share_weights_with="embed"),
            ),
            _node("img_pool", {"type": "pool_tokens", "mode": "mean"}),
            _node("txt_pool", {"type": "pool_tokens", "mode": "last"}),
            _node("match", {"type": "contrastive_head"}),
        ],
        edges=[
            EdgeV2.model_validate(["image", "patchify"]),
            EdgeV2.model_validate(["patchify", "img_enc"]),
            EdgeV2.model_validate(["img_enc", "fuse.kv"]),
            EdgeV2.model_validate(["caption", "embed"]),
            EdgeV2.model_validate(["embed", "fuse.q"]),
            EdgeV2.model_validate(["fuse", "lm_head"]),
            EdgeV2.model_validate(["img_enc", "img_pool"]),
            EdgeV2.model_validate(["fuse", "txt_pool"]),
            EdgeV2.model_validate(["img_pool", "match.image"]),
            EdgeV2.model_validate(["txt_pool", "match.text"]),
        ],
        outputs={
            "lm_head": OutputSpec(
                source="lm_head", loss="next_token", target="caption", weight=0.5
            ),
            "match": OutputSpec(source="match", loss="contrastive", target="pair", weight=1.0),
        },
    )


def test_BUILD_2_10_codegen_emits_readable_valid_python_for_v2_and_v1() -> None:
    """Pure-Python codegen produces syntactically valid, readable nn.Module code for v2 & v1."""
    spec_v2 = _sample_v2_spec()
    shapes = {
        "image": Shape("image", (3, 64, 64)),
        "caption": Shape("tokens", (48,), vocab=16_000),
    }
    report = validate_graph_v2(spec_v2, input_shapes=shapes)
    assert report.valid
    code_v2 = generate_pytorch_code(spec_v2, report=report)

    # Valid Python syntax (parsed only, never executed!)
    ast.parse(code_v2)
    assert "class ImageTextMoe(nn.Module):" in code_v2
    assert "read only" in code_v2
    assert "Repeat(" in code_v2
    assert (
        "def forward(self, caption, image):" in code_v2
        or "def forward(self, image, caption):" in code_v2
    )
    assert "q=" in code_v2 and "kv=" in code_v2
    assert '"lm_head"' in code_v2 and '"match"' in code_v2
    assert "self.embed.weight" in code_v2

    spec_v1 = chain("tiny_cnn", L1.Conv2d(out_channels=16), L1.ReLU(), L1.GlobalAvgPool())
    code_v1 = generate_pytorch_code(spec_v1)
    ast.parse(code_v1)
    assert "class TinyCnn(nn.Module):" in code_v1
    assert "nn.Conv2d" in code_v1


def test_BUILD_2_10_AC1_export_import_round_trip_preserves_structure_hash() -> None:
    """BUILD-2.10.AC1: exporting a v2 (or v1) spec to JSON and re-importing preserves hash."""
    spec = _sample_v2_spec()
    expected_hash = structure_hash_v2(spec)
    exported = json.dumps(spec.model_dump(mode="json"), indent=2)

    imported, imported_hash = import_spec_json(exported)
    assert isinstance(imported, GraphSpecV2)
    assert imported_hash == expected_hash
    assert structure_hash_v2(imported) == expected_hash

    v1 = chain("small_mlp", L1.Flatten(), L1.Linear(out_features=32), L1.ReLU())
    v1_hash = structure_hash(v1)
    _imp_v1, imp_v1_hash = import_spec_json(json.dumps(v1.model_dump(mode="json")))
    assert imp_v1_hash == v1_hash


@pytest.mark.parametrize(
    "payload",
    [
        "import os; os.system('echo pwned')",
        "class Foo(nn.Module):\n    pass",
        "{not valid json",
        "[]",
        '{"spec_version": 2, "label": "bad", "extra_field": 1}',
        json.dumps(
            {
                "spec_version": 2,
                "inputs": {"x": {"kind": "vector"}},
                "nodes": [{"id": "a", "layer": {"type": "__import__"}}],
                "edges": [],
                "outputs": {"o": {"source": "a"}},
            }
        ),
    ],
)
def test_BUILD_2_10_import_refuses_invalid_or_python_code_without_executing(payload: str) -> None:
    """NFR-8: Python code, malformed JSON, unknown fields & unknown layers are refused cleanly."""
    with pytest.raises(ValidationFailed):
        import_spec_json(payload)
