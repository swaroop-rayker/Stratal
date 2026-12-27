"""Tests for M17 Part 4: held-out LM BPB evaluation (EVAL-1.7)."""

import array
import json
import sys
from pathlib import Path

import pytest

from stratal.data.records import content_hash
from stratal.data.tokenizer_stage import SampleTokenizer
from stratal.eval.lm_eval import extract_test_prefixes
from stratal.storage.manifest import COLUMNS, STATUS_ACCEPTED, Row, write_manifest


def _write_split_manifest(path: Path) -> None:
    docs = [
        ("train", "This is a training document about mountains and rivers in winter."),
        ("test", "The first railway line across the northern valley opened in 1879 linking towns."),
        (
            "test",
            "After the treaty was signed, the regional council voted to restore trade routes.",
        ),
    ]
    rows: list[Row] = []
    for idx, (split, text) in enumerate(docs):
        r: Row = {c: None for c in COLUMNS}
        r["row_key"] = f"doc_{idx:03d}.txt"
        r["status"] = STATUS_ACCEPTED
        r["split"] = split
        r["sha256"] = content_hash(text)
        r["text"] = text
        rows.append(r)
    write_manifest(path, rows, metadata={"stratal.stage": "train_tokenizer"})


def test_EVAL_1_7_extract_test_prefixes_is_deterministic(tmp_path: Path) -> None:
    manifest = tmp_path / "m.parquet"
    _write_split_manifest(manifest)
    p1 = extract_test_prefixes(manifest, limit=5)
    p2 = extract_test_prefixes(manifest, limit=5)
    assert p1 == p2
    assert len(p1) == 2
    assert p1[0]["prompt"].startswith("The first railway")
    assert len(p1[0]["reference"]) > 0


@pytest.mark.torch
def test_EVAL_1_7_evaluate_lm_model_computes_bpb_and_router_health(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from stratal.build import arch_templates
    from stratal.build.compile_v2 import compile_graph_v2
    from stratal.eval.lm_eval import evaluate_lm_model
    from stratal.train.lm_data import PackedTokenDataset

    built = arch_templates.build_template(
        "moe",
        {
            "vocab": 128,
            "ctx": 16,
            "d": 32,
            "layers": 2,
            "heads": 4,
            "kv": 2,
            "experts": 4,
            "top_k": 2,
            "ffn": 64,
        },
    )
    assert built.spec is not None
    spec = built.spec
    torch.manual_seed(0)
    model = compile_graph_v2(spec, input_shapes=arch_templates.spec_input_shapes(spec))

    blob = tmp_path / "test.bin"
    arr = array.array("I", [(i % 32) + 4 for i in range(64)])
    if sys.byteorder != "little":
        arr.byteswap()
    blob.write_bytes(arr.tobytes())

    out_key = next(iter(spec.outputs))
    ds = PackedTokenDataset(
        blob, ctx_len=16, utf8_bytes=200, input_name="tokens", output_name=out_key
    )

    tok_json = json.dumps(
        {
            "added_tokens": [{"id": 2, "content": "<eos>"}],
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "vocab": {chr(97 + i): i + 4 for i in range(26)} | {"<eos>": 2, "<unk>": 3},
                "merges": [],
            },
        }
    )
    tok = SampleTokenizer.from_json(tok_json)

    res = evaluate_lm_model(
        model,
        ds,
        tokenizer=tok,
        eos_id=2,
        ctx_len=16,
        prefixes=[{"index": 0, "prompt": "abc", "reference": "def"}],
        max_new_tokens=6,
        device="cpu",
    )
    assert res["bpb"] > 0.0
    assert res["perplexity"] > 1.0
    assert res["test_bytes"] == 200
    assert res["router_health"] is not None
    assert res["router_health"]["num_experts"] == 4
    assert len(res["completions"]) == 1
