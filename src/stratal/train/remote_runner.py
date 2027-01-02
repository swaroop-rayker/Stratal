# pyright: basic, reportMissingImports=false
# PyTorch, transformers, PEFT, diffusers, safetensors and PyArrow exist in worker/remote runtimes.
"""Standalone remote training, eval, and batch-inference engine (RUN-1.14, RUN-1.15, EVAL-1.6).

Zero imports from ``stratal.db``, ``stratal.runtime``, ``stratal.api``, or ``stratal.mon``.
Copied byte-identically into ``stratal_remote/remote_runner.py`` inside every ``format: 2``
bundle (ADR-0035 §4, RUN-1.14.AC1), and shared directly by local spot-checks and tests.

Supports:
- Families: ``builder`` (full or LoRA), ``encoder_adapter``, ``vision_adapter``,
  ``seq2seq_adapter``, ``qlora``. (``image_lora`` format 1 keeps ``stratal_lora/``.)
- Modes: ``train`` (with safetensors+JSON checkpoints & ``--resume``), ``eval`` (per-row
  outputs in ``per_row.parquet`` + optional base comparison), ``infer`` (batch predictions).
- Precision: auto-selects ``fp16`` + ``GradScaler`` on CUDA SM < 8.0 (Kaggle/Colab T4 SM 7.5)
  and ``bf16`` on SM >= 8.0 (RTX 4050 / L4 / A100).
"""

from __future__ import annotations

import contextlib
import gc
import json
import math
import random
import shutil
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

ZIP_AUTO_LIMIT_BYTES = 190 * 2**20
"""Zip output automatically when <= 190 MB; larger results instruct folder import (.\\remote\\)."""


def resolve_device_and_precision(
    requested_precision: str = "bf16",
    requested_device: str = "auto",
) -> tuple[str, Any, str, bool]:
    """Return ``(device_str, torch_amp_dtype, precision_label, use_grad_scaler)``.

    Automatically switches ``bf16`` to ``fp16`` + ``GradScaler`` on Turing/Pascal CUDA
    devices (SM < 8.0, e.g., Kaggle/Colab T4) where ``bf16`` lacks native Tensor Cores.
    """
    import torch

    if requested_device == "cpu" or not torch.cuda.is_available():
        return "cpu", torch.float32, "fp32", False

    major, _minor = torch.cuda.get_device_capability(0)
    req = requested_precision.lower()
    if req == "fp32":
        return "cuda", torch.float32, "fp32", False
    if req == "bf16" and major >= 8:
        return "cuda", torch.bfloat16, "bf16", False
    return "cuda", torch.float16, "fp16", True


def set_all_seeds(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------- data loading


def read_pack_rows(data_root: Path) -> list[dict[str, Any]]:
    """Stream rows from ``rows.parquet`` (``pre_buffer=False``) or ``rows.jsonl``."""
    pq_file = data_root / "rows.parquet"
    if pq_file.is_file():
        import pyarrow.parquet as pq

        rows: list[dict[str, Any]] = []
        with pq.ParquetFile(pq_file, pre_buffer=False) as reader:
            for batch in reader.iter_batches(batch_size=2_000, use_threads=False):
                rows.extend(batch.to_pylist())
        return rows
    jsonl_file = data_root / "rows.jsonl"
    if jsonl_file.is_file():
        return [
            json.loads(line)
            for line in jsonl_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    raise FileNotFoundError(f"Neither rows.parquet nor rows.jsonl found under {data_root}.")


def write_per_row_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write per-row evaluation or inference outputs as a Parquet table."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot write empty per_row.parquet.")
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)


def _split_rows(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train = [r for r in rows if r.get("split") == "train"]
    val = [r for r in rows if r.get("split") == "val"]
    test = [r for r in rows if r.get("split") == "test"]
    if not train and not val and not test:
        train = rows
    if not val:
        val = test or train[: max(1, min(16, len(train)))]
    if not test:
        test = val
    return train, val, test


def _row_text(row: dict[str, Any], text_column: str | None = None) -> str:
    if text_column and row.get("record"):
        try:
            rec = json.loads(str(row["record"]))
            if isinstance(rec, dict) and text_column in rec:
                return str(rec[text_column])
        except ValueError:
            pass
    for key in ("text", "caption", "record"):
        if row.get(key) is not None:
            return str(row[key])
    return ""


def _row_pair(row: dict[str, Any]) -> tuple[str, str]:
    raw = str(row.get("text") or "")
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            src = str(
                parsed.get("source")
                or parsed.get("instruction")
                or parsed.get("prompt")
                or parsed.get("src")
                or ""
            )
            inp = str(parsed.get("input") or parsed.get("context") or "")
            if inp:
                src = f"{src}\n{inp}"
            tgt = str(
                parsed.get("target")
                or parsed.get("response")
                or parsed.get("output")
                or parsed.get("tgt")
                or ""
            )
            return src, tgt
    except ValueError:
        pass
    if "\t" in raw:
        a, b = raw.split("\t", 1)
        return a, b
    return raw, str(row.get("label") or row.get("caption") or raw)


def _load_image_tensor(data_root: Path, row: dict[str, Any], size: int) -> Any:
    import torch
    from PIL import Image

    rel = row.get("file_rel")
    if rel and (data_root / str(rel)).is_file():
        with Image.open(data_root / str(rel)) as opened:
            img = opened.convert("RGB").resize((size, size))
            raw = torch.ByteTensor(list(img.tobytes())).view(size, size, 3)
            return raw.permute(2, 0, 1).float() / 255.0
    # Deterministic synthetic fallback for tiny unit tests without image blobs.
    h = abs(hash(str(row.get("row_key", "0")))) % 1000
    g = torch.Generator().manual_seed(h)
    return torch.rand((3, size, size), generator=g)


def _tabular_vector(row: dict[str, Any], dim: int) -> list[float]:
    vals: list[float] = []
    rec_raw = row.get("record")
    if isinstance(rec_raw, str) and rec_raw:
        try:
            rec = json.loads(rec_raw)
            if isinstance(rec, dict):
                for k in sorted(rec):
                    v = rec[k]
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                        vals.append(float(v))
        except ValueError:
            pass
    if len(vals) < dim:
        vals.extend([0.0] * (dim - len(vals)))
    return vals[:dim]


# ---------------------------------------------------------------------------- tiny offline bases


def build_tiny_pretrained(family: str, folder: Path, *, num_labels: int = 2) -> Path:
    """Create a tiny random Hugging Face model + tokenizer/preprocessor on disk (zero download)."""
    import torch
    from transformers import (
        DistilBertConfig,
        DistilBertForSequenceClassification,
        MarianConfig,
        MarianMTModel,
        Qwen2Config,
        Qwen2ForCausalLM,
        ViTConfig,
        ViTForImageClassification,
    )

    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    if family == "encoder_adapter":
        cfg = DistilBertConfig(
            vocab_size=256,
            dim=32,
            n_layers=2,
            n_heads=2,
            hidden_dim=64,
            max_position_embeddings=128,
            num_labels=max(1, num_labels),
        )
        model = DistilBertForSequenceClassification(cfg)
        model.save_pretrained(folder, safe_serialization=True)
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [f"tok{i}" for i in range(251)]
        (folder / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
        (folder / "tokenizer_config.json").write_text(
            json.dumps({"tokenizer_class": "DistilBertTokenizer", "model_max_length": 128}),
            encoding="utf-8",
        )
        return folder

    if family == "vision_adapter":
        cfg = ViTConfig(
            image_size=32,
            patch_size=8,
            num_channels=3,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            num_labels=max(1, num_labels),
        )
        model = ViTForImageClassification(cfg)
        model.save_pretrained(folder, safe_serialization=True)
        (folder / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "image_processor_type": "ViTImageProcessor",
                    "size": {"height": 32, "width": 32},
                    "image_mean": [0.5, 0.5, 0.5],
                    "image_std": [0.5, 0.5, 0.5],
                }
            ),
            encoding="utf-8",
        )
        return folder

    if family == "seq2seq_adapter":
        cfg = MarianConfig(
            vocab_size=256,
            d_model=32,
            encoder_layers=2,
            decoder_layers=2,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=64,
            decoder_ffn_dim=64,
            max_position_embeddings=128,
            pad_token_id=0,
            eos_token_id=1,
            decoder_start_token_id=0,
        )
        model = MarianMTModel(cfg)
        model.save_pretrained(folder, safe_serialization=True)
        return folder

    if family == "qlora":
        cfg = Qwen2Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=128,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        model = Qwen2ForCausalLM(cfg)
        model.save_pretrained(folder, safe_serialization=True)
        return folder

    raise ValueError(f"Unsupported tiny pretrained family: {family!r}.")


def _simple_encode_ids(text: str, *, vocab_size: int = 256, max_len: int = 64) -> list[int]:
    """Deterministic byte-level token IDs used when running offline ``--tiny`` tests."""
    raw = text.encode("utf-8", errors="replace")[: max(1, max_len - 2)]
    ids = [2] + [(b % max(4, vocab_size - 4)) + 3 for b in raw] + [1]
    return ids[:max_len]


def _load_tokenizer_or_none(base_dir: Path, *, tiny: bool) -> Any:
    if tiny:
        return None
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(base_dir, local_files_only=True)


def _tokenize_batch(
    tokenizer: Any,
    texts: list[str],
    *,
    max_len: int,
    vocab_size: int,
    device: str,
) -> tuple[Any, Any]:
    import torch

    if tokenizer is not None:
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        return enc["input_ids"].to(device), enc["attention_mask"].to(device)
    seqs = [_simple_encode_ids(t, vocab_size=vocab_size, max_len=max_len) for t in texts]
    pad_len = max(len(s) for s in seqs)
    ids = torch.zeros((len(seqs), pad_len), dtype=torch.long)
    mask = torch.zeros((len(seqs), pad_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = 1
    return ids.to(device), mask.to(device)


# ---------------------------------------------------------------------------- checkpoints


def save_remote_checkpoint(
    ckpt_dir: Path,
    *,
    tensors: dict[str, Any],
    bundle_id: str,
    epoch: int,
    step: int,
    history: list[dict[str, Any]],
) -> Path:
    """Save safetensors + JSON checkpoint atomically (zero pickle, NFR-8)."""
    from safetensors.torch import save_file

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    snap = ckpt_dir / f"step_{step:08d}"
    partial = ckpt_dir / f".step_{step:08d}.part"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in tensors.items()},
        str(partial / "weights.safetensors"),
    )
    (partial / "state.json").write_text(
        json.dumps(
            {
                "bundle_id": bundle_id,
                "epoch": epoch,
                "step": step,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if snap.exists():
        shutil.rmtree(snap)
    partial.rename(snap)
    # Keep only the latest 2 checkpoints to bound disk use.
    snaps = sorted(p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.startswith("step_"))
    for old in snaps[:-2]:
        shutil.rmtree(old, ignore_errors=True)
    return snap


def load_latest_checkpoint(
    ckpt_dir: Path, *, bundle_id: str
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Return ``(state_meta, tensors)`` for the newest matching checkpoint, or ``None``."""
    from safetensors.torch import load_file

    if not ckpt_dir.is_dir():
        return None
    snaps = sorted(p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.startswith("step_"))
    if not snaps:
        return None
    latest = snaps[-1]
    meta = json.loads((latest / "state.json").read_text(encoding="utf-8"))
    if meta.get("bundle_id") != bundle_id:
        raise RuntimeError(
            f"Checkpoint in {latest} belongs to {meta.get('bundle_id')}, not {bundle_id}."
        )
    tensors = load_file(str(latest / "weights.safetensors"))
    return meta, tensors


# ------------------------------------------------------------------ builder & pretrained loaders


def _build_builder_model(
    manifest: dict[str, Any], weights_dir: Path | None, *, device: str
) -> tuple[Any, dict[str, Any]]:
    from safetensors.torch import load_file

    cfg = manifest["config"]
    meta = manifest.get("model_meta") or {}
    model_spec = cfg.get("model") or meta.get("model_spec") or {"name": "mlp"}
    input_shape_list = list(meta.get("input_shape") or [3, 32, 32])
    classes = list(meta.get("classes") or [])
    task = str(meta.get("task") or "classification")
    num_out = (
        len(classes)
        if task == "classification" and classes
        else max(1, int(meta.get("num_outputs", 1)))
    )

    raw_graph = model_spec.get("graph")
    input_kind = str(meta.get("input_kind") or "")
    vocab_val: int | None = int(meta["vocab"]) if meta.get("vocab") else None

    if not input_kind:
        has_embedding = isinstance(raw_graph, dict) and any(
            isinstance(n, dict)
            and isinstance(n.get("layer"), dict)
            and n["layer"].get("type") == "embedding"
            for n in (raw_graph.get("nodes") or [])
        )
        if vocab_val is not None or has_embedding:
            input_kind = "tokens"
        elif len(input_shape_list) == 3:
            input_kind = "image"
        else:
            input_kind = "vector"

    # If weights are present and vocab wasn't recorded in manifest metadata, infer from embedding.
    if input_kind == "tokens" and vocab_val is None and weights_dir is not None:
        w_probe = weights_dir / "model.safetensors"
        if not w_probe.is_file() and (weights_dir / "weights" / "model.safetensors").is_file():
            w_probe = weights_dir / "weights" / "model.safetensors"
        if w_probe.is_file():
            from safetensors import safe_open

            with safe_open(str(w_probe), framework="pt", device="cpu") as sf:
                for k in sf.keys():  # noqa: SIM118
                    if k.endswith(".weight") and len(sf.get_slice(k).get_shape()) == 2:
                        vocab_val = int(sf.get_slice(k).get_shape()[0])
                        break
    if input_kind == "tokens" and vocab_val is None:
        vocab_val = 20_000

    if model_spec.get("name") == "graph" and isinstance(raw_graph, dict):
        graph_data: dict[str, Any] = raw_graph
        from stratal.build.shapes import Shape

        if graph_data.get("spec_version") == 2 or graph_data.get("version") == 2:
            from stratal.build.compile_v2 import compile_graph_v2
            from stratal.build.spec_v2 import GraphSpecV2

            spec_v2 = GraphSpecV2.model_validate(graph_data)
            in_shapes: dict[str, Shape] = {}
            for inp_name, inp_spec in spec_v2.inputs.items():
                if inp_spec.dims is not None:
                    in_shapes[inp_name] = Shape(
                        inp_spec.kind,
                        tuple(int(x) for x in inp_spec.dims),
                        vocab=inp_spec.vocab or (vocab_val if inp_spec.kind == "tokens" else None),
                    )
                else:
                    in_shapes[inp_name] = Shape(
                        input_kind,  # type: ignore[arg-type]
                        tuple(int(x) for x in input_shape_list),
                        vocab=vocab_val if input_kind == "tokens" else None,
                    )
            model: Any = compile_graph_v2(spec_v2, in_shapes)
        else:
            from stratal.build.compile import compile_graph
            from stratal.build.spec import GraphSpec

            spec_v1 = GraphSpec.model_validate(graph_data)
            shape = Shape(
                input_kind,  # type: ignore[arg-type]
                tuple(int(x) for x in input_shape_list),
                vocab=vocab_val if input_kind == "tokens" else None,
            )
            model = compile_graph(spec_v1, shape, num_out)
    else:
        from torch import nn

        ref_name = str(model_spec.get("name", "mlp"))
        if ref_name == "small_cnn" and len(input_shape_list) == 3:
            c_in = int(input_shape_list[0])
            model = nn.Sequential(
                nn.Conv2d(c_in, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.Conv2d(128, 128, 3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(128, num_out),
            )
        elif len(input_shape_list) == 3:
            c_in, h, w = (int(x) for x in input_shape_list)
            model = nn.Sequential(
                nn.Flatten(),
                nn.Linear(c_in * h * w, 256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, num_out),
            )
        else:
            d_in = max(1, int(input_shape_list[0]))
            model = nn.Sequential(
                nn.Linear(d_in, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, num_out),
            )

    if weights_dir is not None:
        w_file = weights_dir / "model.safetensors"
        if not w_file.is_file() and (weights_dir / "weights" / "model.safetensors").is_file():
            w_file = weights_dir / "weights" / "model.safetensors"
        if w_file.is_file():
            state = load_file(str(w_file))
            model.load_state_dict(state, strict=False)

    return model.to(device), {
        "task": task,
        "classes": classes,
        "input_shape": input_shape_list,
        "input_kind": input_kind,
        "vocab": vocab_val,
        "num_outputs": num_out,
    }


def _builder_forward(model: Any, x: Any) -> Any:
    """Invoke v1 ``GraphModule``, single-input v2 ``GraphModuleV2``, or PEFT-wrapped builder."""
    base = getattr(model, "base_model", None)
    inner = getattr(base, "model", model)
    input_names = getattr(inner, "input_names", None)
    if isinstance(input_names, list | tuple) and len(input_names) == 1:
        out = model({str(input_names[0]): x})
    else:
        out = model(x)
    if isinstance(out, dict):
        return next(iter(out.values()))
    return out


def _parse_token_ids(raw: Any, seq_len: int, vocab: int | None) -> list[int]:
    """Decode space-separated or JSON-list integer token IDs, padded/truncated to ``seq_len``."""
    ids: list[int] = []
    if isinstance(raw, list):
        ids = [int(v) for v in raw]
    elif isinstance(raw, str) and raw.strip():
        text = raw.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    ids = [int(v) for v in parsed]
            except Exception:
                ids = []
        else:
            for tok in text.split():
                try:
                    ids.append(int(tok))
                except ValueError:
                    ids.append(1)
    if vocab is not None and vocab > 0:
        cap = vocab - 1
        ids = [max(0, min(cap, v)) for v in ids]
    else:
        ids = [max(0, v) for v in ids]
    if len(ids) < seq_len:
        ids.extend([0] * (seq_len - len(ids)))
    return ids[:seq_len]


def _builder_batch(
    data_root: Path,
    batch_rows: list[dict[str, Any]],
    *,
    input_shape: list[int],
    task: str,
    classes: list[str],
    device: str,
    input_kind: str = "vector",
    vocab: int | None = None,
) -> tuple[Any, Any]:
    import torch

    xs = []
    ys = []
    is_tokens = input_kind == "tokens"
    is_image = input_kind == "image" or (not is_tokens and len(input_shape) == 3)
    img_size = int(input_shape[1]) if is_image else 32
    vec_dim = int(input_shape[0]) if not is_image else 1
    class_idx = {c: i for i, c in enumerate(classes)}

    for row in batch_rows:
        if is_tokens:
            xs.append(
                torch.tensor(_parse_token_ids(row.get("tokens"), vec_dim, vocab), dtype=torch.long)
            )
        elif is_image:
            xs.append(_load_image_tensor(data_root, row, img_size))
        else:
            xs.append(torch.tensor(_tabular_vector(row, vec_dim), dtype=torch.float32))
        if task == "regression":
            ys.append(float(row.get("target_value") or 0.0))
        else:
            ys.append(class_idx.get(str(row.get("label") or ""), 0))

    x_tensor = torch.stack(xs, dim=0).to(device)
    if task == "regression":
        y_tensor = torch.tensor(ys, dtype=torch.float32, device=device)
    else:
        y_tensor = torch.tensor(ys, dtype=torch.long, device=device)
    return x_tensor, y_tensor


def _load_pretrained_for_family(
    family: str,
    base_dir: Path,
    *,
    manifest: dict[str, Any],
    device: str,
    amp_dtype: Any,
    tiny: bool,
) -> tuple[Any, Any, list[str], str]:
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageClassification,
        AutoModelForSeq2SeqLM,
        AutoModelForSequenceClassification,
    )

    meta = manifest.get("model_meta") or {}
    task = str(
        meta.get("task") or ("lm" if family in ("qlora", "seq2seq_adapter") else "classification")
    )
    classes = list(meta.get("classes") or [])
    num_labels = 1 if task == "regression" else max(2, len(classes))
    load_dtype = torch.float32 if device == "cpu" else amp_dtype

    if family == "encoder_adapter":
        kwargs: dict[str, Any] = {
            "num_labels": num_labels,
            "local_files_only": True,
            "ignore_mismatched_sizes": True,
        }
        if task == "regression":
            kwargs["problem_type"] = "regression"
        model = AutoModelForSequenceClassification.from_pretrained(base_dir, **kwargs).to(device)
        tok = _load_tokenizer_or_none(base_dir, tiny=tiny)
        return model, tok, classes, task

    if family == "vision_adapter":
        kwargs = {
            "num_labels": num_labels,
            "local_files_only": True,
            "ignore_mismatched_sizes": True,
        }
        if task == "regression":
            kwargs["problem_type"] = "regression"
        model = AutoModelForImageClassification.from_pretrained(base_dir, **kwargs).to(device)
        return model, None, classes, task

    if family == "seq2seq_adapter":
        model = AutoModelForSeq2SeqLM.from_pretrained(base_dir, local_files_only=True).to(device)
        tok = _load_tokenizer_or_none(base_dir, tiny=tiny)
        return model, tok, classes, "text"

    if family == "qlora":
        if device == "cuda" and not tiny:
            from transformers import BitsAndBytesConfig

            cfg = manifest["config"]
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=str(cfg.get("quant_type", "nf4")),
                bnb_4bit_use_double_quant=bool(cfg.get("double_quant", True)),
                bnb_4bit_compute_dtype=load_dtype,
            )
            model = AutoModelForCausalLM.from_pretrained(
                base_dir,
                quantization_config=qcfg,
                device_map={"": 0},
                dtype=load_dtype,
                local_files_only=True,
            )
            for p in model.parameters():
                p.requires_grad_(False)
            model.activation_checkpointing_enable(
                activation_checkpointing_kwargs={"use_reentrant": False}
            )
            model.enable_input_require_grads()
            model.config.use_cache = False
        else:
            model = AutoModelForCausalLM.from_pretrained(base_dir, local_files_only=True).to(device)
            model.config.use_cache = False
        tok = _load_tokenizer_or_none(base_dir, tiny=tiny)
        return model, tok, classes, "loss"

    raise ValueError(f"Unsupported family {family!r}.")


def _resolve_existing_targets(model: Any, requested: list[str]) -> list[str]:
    import torch.nn as nn

    linear_leaves = {
        name.rsplit(".", 1)[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, (nn.Linear, nn.Conv2d))
    }
    matched = [t for t in requested if t.rsplit(".", 1)[-1] in linear_leaves]
    if matched:
        return matched
    preferred = [
        n
        for n in (
            "q_proj",
            "v_proj",
            "k_proj",
            "out_proj",
            "o_proj",
            "q_lin",
            "v_lin",
            "query",
            "value",
        )
        if n in linear_leaves
    ]
    if preferred:
        return preferred[:4]
    return sorted(linear_leaves)[:4]


def _save_output_archive(out_dir: Path, files: list[str]) -> Path | None:
    total = sum((out_dir / f).stat().st_size for f in files if (out_dir / f).is_file())
    if total > ZIP_AUTO_LIMIT_BYTES:
        return None
    archive = out_dir.parent / "output.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in files:
            p = out_dir / rel
            if p.is_file():
                zf.write(p, rel)
    return archive


# ---------------------------------------------------------------------------- TRAIN (RUN-1.14)


def run_train_v2(
    *,
    manifest: dict[str, Any],
    data_root: Path,
    weights_dir: Path | None,
    base_dir: Path | None,
    work_dir: Path,
    out_dir: Path,
    resume: bool = False,
    tiny: bool = False,
    requested_device: str = "auto",
    say: Callable[[str], None] = print,
    max_steps_override: int | None = None,
) -> dict[str, Any]:
    """Execute remote ``train`` for any ``format: 2`` family with ``--resume`` checkpoints."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file, save_file

    started = time.monotonic()
    bundle_id = str(manifest["bundle_id"])
    family = str(manifest["family"])
    cfg = dict(manifest["config"])
    seed = int(manifest.get("seed", cfg.get("seed", 0)))
    set_all_seeds(seed)

    device, amp_dtype, prec_label, use_scaler = resolve_device_and_precision(
        str(cfg.get("precision", "bf16")), requested_device
    )
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.85)

    rows = read_pack_rows(data_root)
    train_rows, val_rows, _ = _split_rows(rows)
    if not train_rows:
        raise RuntimeError("Dataset has zero train rows.")

    is_adapter = family != "builder" or bool(cfg.get("lora"))
    epochs = int(cfg.get("epochs", 1))
    batch_size = max(1, min(int(cfg.get("batch_size", 8)), len(train_rows)))
    lr = float(cfg.get("learning_rate", 5e-4))
    max_tokens = int(cfg.get("max_tokens", 128))
    ckpt_every_s = int(cfg.get("checkpoint_every_s", 600))
    text_column = cfg.get("text_column")

    adapter_cfg_out: dict[str, Any] | None = None
    tokenizer: Any = None
    classes: list[str] = []
    task = "classification"
    input_shape: list[int] = [3, 32, 32]
    input_kind = "vector"
    builder_vocab: int | None = None
    img_size = 32

    if family == "builder":
        model, meta = _build_builder_model(manifest, weights_dir, device=device)
        task = meta["task"]
        classes = meta["classes"]
        input_shape = meta["input_shape"]
        input_kind = str(meta.get("input_kind") or "vector")
        builder_vocab = meta.get("vocab")
        if cfg.get("lora"):
            lora_cfg = dict(cfg["lora"])
            try:
                from stratal_remote.adapter_core import resolve_builder_target_modules
            except ImportError:
                from stratal.train.adapter_core import resolve_builder_target_modules

            targets = resolve_builder_target_modules(
                model, target_kinds=tuple(lora_cfg.get("target_kinds", ["linear"]))
            )
            peft_cfg = LoraConfig(
                r=int(lora_cfg.get("rank", 8)),
                lora_alpha=int(lora_cfg.get("alpha", 16)),
                lora_dropout=float(lora_cfg.get("dropout", 0.05)),
                target_modules=sorted(targets),
            )
            model = get_peft_model(model, peft_cfg).to(device)
            adapter_cfg_out = {
                "peft_type": "LORA",
                "r": int(lora_cfg.get("rank", 8)),
                "lora_alpha": int(lora_cfg.get("alpha", 16)),
                "target_modules": sorted(targets),
                "modules_to_save": [],
                "base_model_name_or_path": str(manifest.get("base", {}).get("model", "builder")),
            }
    else:
        assert base_dir is not None
        base_model, tokenizer, classes, task = _load_pretrained_for_family(
            family,
            base_dir,
            manifest=manifest,
            device=device,
            amp_dtype=amp_dtype,
            tiny=tiny,
        )
        if family == "vision_adapter":
            img_size = int(getattr(base_model.config, "image_size", 224))
        expected_adapter = manifest.get("adapter") or {}
        req_targets = list(
            expected_adapter.get("target_modules") or cfg.get("target_modules") or []
        )
        targets = _resolve_existing_targets(base_model, req_targets)
        modules_to_save = list(expected_adapter.get("modules_to_save") or [])
        if family in ("encoder_adapter", "vision_adapter") and not modules_to_save:
            modules_to_save = [
                n for n in ("pre_classifier", "classifier", "score") if hasattr(base_model, n)
            ]
        rank = int(expected_adapter.get("rank", cfg.get("rank", 8)))
        alpha = int(expected_adapter.get("alpha", cfg.get("alpha", rank * 2)))
        peft_cfg = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=float(cfg.get("dropout", 0.05)),
            target_modules=sorted(targets),
            modules_to_save=modules_to_save or None,
        )
        model = get_peft_model(base_model, peft_cfg).to(device)
        adapter_cfg_out = {
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": alpha,
            "target_modules": sorted(targets),
            "modules_to_save": sorted(modules_to_save),
            "base_model_name_or_path": str(manifest.get("base", {}).get("model", family)),
        }
        # Optional parent adapter continuation (RUN-1.10.AC4).
        if weights_dir is not None:
            parent_st = weights_dir / "adapter_model.safetensors"
            if not parent_st.is_file():
                parent_st = weights_dir / "weights" / "adapter_model.safetensors"
            if parent_st.is_file():
                loaded_t = load_file(str(parent_st))
                set_peft_model_state_dict(model, loaded_t)

    def _current_tensors() -> dict[str, Any]:
        if is_adapter:
            return {
                k: v.detach().cpu().contiguous()
                for k, v in get_peft_model_state_dict(model).items()
            }
        return {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}

    def _load_tensors(tensors: dict[str, Any]) -> None:
        if is_adapter:
            set_peft_model_state_dict(model, tensors)
        else:
            model.load_state_dict(tensors, strict=False)

    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 256))
    class_idx = {c: i for i, c in enumerate(classes)}

    def _compute_loss(batch: list[dict[str, Any]]) -> Any:
        if family == "builder":
            x, y = _builder_batch(
                data_root,
                batch,
                input_shape=input_shape,
                task=task,
                classes=classes,
                device=device,
                input_kind=input_kind,
                vocab=builder_vocab,
            )
            logits = _builder_forward(model, x)
            if task == "regression":
                return F.mse_loss(logits.squeeze(-1), y)
            return F.cross_entropy(logits, y)
        if family == "encoder_adapter":
            texts = [_row_text(r, text_column) for r in batch]
            ids, mask = _tokenize_batch(
                tokenizer, texts, max_len=max_tokens, vocab_size=vocab_size, device=device
            )
            if task == "regression":
                labels = torch.tensor(
                    [float(r.get("target_value") or 0.0) for r in batch],
                    dtype=torch.float32,
                    device=device,
                )
            else:
                labels = torch.tensor(
                    [class_idx.get(str(r.get("label") or ""), 0) for r in batch],
                    dtype=torch.long,
                    device=device,
                )
            return model(input_ids=ids, attention_mask=mask, labels=labels).loss
        if family == "vision_adapter":
            px = torch.stack([_load_image_tensor(data_root, r, img_size) for r in batch]).to(device)
            labels = torch.tensor(
                [class_idx.get(str(r.get("label") or ""), 0) for r in batch],
                dtype=torch.long,
                device=device,
            )
            return model(pixel_values=px, labels=labels).loss
        if family == "seq2seq_adapter":
            pairs = [_row_pair(r) for r in batch]
            src_ids, src_mask = _tokenize_batch(
                tokenizer,
                [p[0] for p in pairs],
                max_len=max_tokens,
                vocab_size=vocab_size,
                device=device,
            )
            tgt_ids, _ = _tokenize_batch(
                tokenizer,
                [p[1] for p in pairs],
                max_len=max_tokens,
                vocab_size=vocab_size,
                device=device,
            )
            return model(input_ids=src_ids, attention_mask=src_mask, labels=tgt_ids).loss
        if family == "qlora":
            pairs = [_row_pair(r) for r in batch]
            joined = [f"{s}\n{t}".strip() for s, t in pairs]
            ids, mask = _tokenize_batch(
                tokenizer, joined, max_len=max_tokens, vocab_size=vocab_size, device=device
            )
            return model(input_ids=ids, attention_mask=mask, labels=ids).loss
        raise ValueError(f"Unsupported family {family!r}.")

    def _eval_val_loss() -> float:
        model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for i in range(0, len(val_rows), batch_size):
                batch = val_rows[i : i + batch_size]
                amp_ctx = (
                    torch.amp.autocast("cuda", dtype=amp_dtype)
                    if device == "cuda" and amp_dtype != torch.float32
                    else contextlib.nullcontext()
                )
                with amp_ctx:
                    loss_t = _compute_loss(batch)
                losses.append(float(loss_t.detach().cpu().item()))
        model.train()
        return sum(losses) / max(1, len(losses))

    ckpt_dir = work_dir / "checkpoints"
    start_epoch = 0
    global_step = 0
    history: list[dict[str, Any]] = []
    if resume:
        loaded = load_latest_checkpoint(ckpt_dir, bundle_id=bundle_id)
        if loaded is not None:
            meta_ck, tensors_ck = loaded
            _load_tensors(tensors_ck)
            start_epoch = int(meta_ck["epoch"])
            global_step = int(meta_ck["step"])
            history = list(meta_ck["history"])
            say(f"Resumed {bundle_id} from epoch {start_epoch}, step {global_step}.")

    if not history:
        if is_adapter and hasattr(model, "disable_adapter"):
            with model.disable_adapter():
                base_val = _eval_val_loss()
        else:
            base_val = _eval_val_loss()
        history.append({"epoch": 0, "step": 0, "val_loss": round(base_val, 6), "base": True})
        say(f"Base val_loss: {base_val:.4f}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=lr, weight_decay=float(cfg.get("weight_decay", 0.0))
    )
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    last_ckpt = time.monotonic()

    model.train()
    stop_early = False
    for epoch in range(start_epoch, epochs):
        order = list(range(len(train_rows)))
        random.Random(seed + epoch).shuffle(order)
        ep_losses: list[float] = []
        for idx in range(0, len(order), batch_size):
            batch = [train_rows[j] for j in order[idx : idx + batch_size]]
            optimizer.zero_grad(set_to_none=True)
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if device == "cuda" and amp_dtype != torch.float32
                else contextlib.nullcontext()
            )
            with amp_ctx:
                loss_t = _compute_loss(batch)
            if scaler is not None:
                scaler.scale(loss_t).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss_t.backward()
                optimizer.step()
            global_step += 1
            ep_losses.append(float(loss_t.detach().cpu().item()))
            if time.monotonic() - last_ckpt >= ckpt_every_s:
                save_remote_checkpoint(
                    ckpt_dir,
                    tensors=_current_tensors(),
                    bundle_id=bundle_id,
                    epoch=epoch,
                    step=global_step,
                    history=history,
                )
                last_ckpt = time.monotonic()
            if max_steps_override is not None and global_step >= max_steps_override:
                stop_early = True
                break

        val_loss = _eval_val_loss()
        history.append(
            {
                "epoch": epoch + 1,
                "step": global_step,
                "train_loss": round(sum(ep_losses) / max(1, len(ep_losses)), 6),
                "val_loss": round(val_loss, 6),
            }
        )
        save_remote_checkpoint(
            ckpt_dir,
            tensors=_current_tensors(),
            bundle_id=bundle_id,
            epoch=epoch + 1,
            step=global_step,
            history=history,
        )
        last_ckpt = time.monotonic()
        say(f"Epoch {epoch + 1}/{epochs} · step {global_step} · val_loss {val_loss:.4f}")
        if stop_early:
            break

    final_tensors = _current_tensors()
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    if is_adapter:
        save_file(final_tensors, str(out_dir / "adapter_model.safetensors"))
        written.append("adapter_model.safetensors")
        assert adapter_cfg_out is not None
        (out_dir / "adapter_config.json").write_text(
            json.dumps(adapter_cfg_out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        written.append("adapter_config.json")
    else:
        save_file(final_tensors, str(out_dir / "model.safetensors"))
        written.append("model.safetensors")

    (out_dir / "model.json").write_text(
        json.dumps(
            {
                "family": family,
                "task": task,
                "classes": classes,
                "input_shape": input_shape,
                "is_adapter": is_adapter,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    written.append("model.json")

    elapsed = round(time.monotonic() - started, 2)
    versions = {"torch": torch.__version__}
    for pkg in ("transformers", "peft", "bitsandbytes", "diffusers"):
        with contextlib.suppress(Exception):
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))

    result_payload = {
        "bundle_id": bundle_id,
        "format": 2,
        "kind": "train",
        "family": family,
        "steps": global_step,
        "history": history,
        "base_val_loss": float(history[0]["val_loss"]),
        "val_loss": float(history[-1]["val_loss"]),
        "gpu": gpu_name,
        "precision": prec_label,
        "seconds": elapsed,
        "versions": versions,
    }
    (out_dir / "result.json").write_text(
        json.dumps(result_payload, indent=2) + "\n", encoding="utf-8"
    )
    written.append("result.json")

    archive = _save_output_archive(out_dir, written)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"result": result_payload, "archive": archive, "files": written}


# ------------------------------------------------------------ EVAL & INFER (EVAL-1.6, RUN-1.15)


def run_eval_or_infer_v2(
    *,
    mode: str,
    manifest: dict[str, Any],
    data_root: Path,
    weights_dir: Path | None,
    base_dir: Path | None,
    out_dir: Path,
    tiny: bool = False,
    requested_device: str = "auto",
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Execute remote ``eval`` (EVAL-1.6) or ``infer`` (RUN-1.15), emitting ``per_row.parquet``."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from peft.utils import set_peft_model_state_dict
    from safetensors.torch import load_file

    started = time.monotonic()
    bundle_id = str(manifest["bundle_id"])
    family = str(manifest["family"])
    cfg = dict(manifest["config"])
    seed = int(manifest.get("seed", cfg.get("seed", 0)))
    set_all_seeds(seed)

    device, amp_dtype, prec_label, _ = resolve_device_and_precision(
        str(cfg.get("precision", "bf16")), requested_device
    )
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.85)

    all_rows = read_pack_rows(data_root)
    if mode == "eval":
        target_rows = [r for r in all_rows if r.get("split") == "test"] or all_rows
    else:
        split_filter = cfg.get("split")
        target_rows = (
            [r for r in all_rows if r.get("split") == split_filter] if split_filter else all_rows
        )
    if not target_rows:
        raise RuntimeError(f"No rows selected for remote {mode}.")

    batch_size = max(1, int(cfg.get("batch_size", 16)))
    max_tokens = int(cfg.get("max_tokens", 128))
    text_column = cfg.get("text_column")
    include_base = bool(cfg.get("include_base", False)) and mode == "eval"

    tokenizer: Any = None
    classes: list[str] = []
    task = "classification"
    input_shape: list[int] = [3, 32, 32]
    input_kind = "vector"
    builder_vocab: int | None = None
    img_size = 32
    has_adapter = False

    if family == "builder":
        model, meta = _build_builder_model(manifest, weights_dir, device=device)
        task = meta["task"]
        classes = meta["classes"]
        input_shape = meta["input_shape"]
        input_kind = str(meta.get("input_kind") or "vector")
        builder_vocab = meta.get("vocab")
    else:
        assert base_dir is not None
        base_model, tokenizer, classes, task = _load_pretrained_for_family(
            family, base_dir, manifest=manifest, device=device, amp_dtype=amp_dtype, tiny=tiny
        )
        if family == "vision_adapter":
            img_size = int(getattr(base_model.config, "image_size", 224))
        model = base_model
        if weights_dir is not None:
            ad_cfg_path = weights_dir / "adapter_config.json"
            ad_st_path = weights_dir / "adapter_model.safetensors"
            if not ad_cfg_path.is_file():
                ad_cfg_path = weights_dir / "weights" / "adapter_config.json"
                ad_st_path = weights_dir / "weights" / "adapter_model.safetensors"
            if ad_cfg_path.is_file() and ad_st_path.is_file():
                ad_cfg = json.loads(ad_cfg_path.read_text(encoding="utf-8"))
                peft_cfg = LoraConfig(
                    r=int(ad_cfg.get("r", 8)),
                    lora_alpha=int(ad_cfg.get("lora_alpha", 16)),
                    target_modules=list(ad_cfg.get("target_modules") or []),
                    modules_to_save=list(ad_cfg.get("modules_to_save") or []) or None,
                )
                model = get_peft_model(base_model, peft_cfg).to(device)
                set_peft_model_state_dict(model, load_file(str(ad_st_path)))
                has_adapter = True

    model.eval()
    vocab_size = int(getattr(getattr(model, "config", None), "vocab_size", 256))

    def _predict_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=amp_dtype)
            if device == "cuda" and amp_dtype != torch.float32
            else contextlib.nullcontext()
        )
        with torch.no_grad(), amp_ctx:
            if family == "builder":
                x, _ = _builder_batch(
                    data_root,
                    batch,
                    input_shape=input_shape,
                    task=task,
                    classes=classes,
                    device=device,
                    input_kind=input_kind,
                    vocab=builder_vocab,
                )
                logits = _builder_forward(model, x).float()
                if task == "regression":
                    preds = logits.squeeze(-1).cpu().tolist()
                    if isinstance(preds, float):
                        preds = [preds]
                    return [{"prediction": float(p)} for p in preds]
                probs = F.softmax(logits, dim=-1).cpu().tolist()
                out_list: list[dict[str, Any]] = []
                for pr in probs:
                    idx = max(range(len(pr)), key=lambda i: pr[i])
                    lbl = classes[idx] if idx < len(classes) else str(idx)
                    out_list.append(
                        {
                            "prediction": lbl,
                            "confidence": float(pr[idx]),
                            "probabilities": [round(float(v), 6) for v in pr],
                        }
                    )
                return out_list

            if family in ("encoder_adapter", "vision_adapter"):
                if family == "encoder_adapter":
                    texts = [_row_text(r, text_column) for r in batch]
                    ids, mask = _tokenize_batch(
                        tokenizer, texts, max_len=max_tokens, vocab_size=vocab_size, device=device
                    )
                    logits = model(input_ids=ids, attention_mask=mask).logits.float()
                else:
                    px = torch.stack(
                        [_load_image_tensor(data_root, r, img_size) for r in batch]
                    ).to(device)
                    logits = model(pixel_values=px).logits.float()
                if task == "regression":
                    preds = logits.squeeze(-1).cpu().tolist()
                    if isinstance(preds, float):
                        preds = [preds]
                    return [{"prediction": float(p)} for p in preds]
                probs = F.softmax(logits, dim=-1).cpu().tolist()
                out_list = []
                for pr in probs:
                    idx = max(range(len(pr)), key=lambda i: pr[i])
                    lbl = classes[idx] if idx < len(classes) else str(idx)
                    out_list.append(
                        {
                            "prediction": lbl,
                            "confidence": float(pr[idx]),
                            "probabilities": [round(float(v), 6) for v in pr],
                        }
                    )
                return out_list

            if family == "qlora":
                out_list = []
                for r in batch:
                    s, t = _row_pair(r)
                    ids, mask = _tokenize_batch(
                        tokenizer,
                        [f"{s}\n{t}".strip()],
                        max_len=max_tokens,
                        vocab_size=vocab_size,
                        device=device,
                    )
                    loss_val = float(
                        model(input_ids=ids, attention_mask=mask, labels=ids)
                        .loss.detach()
                        .cpu()
                        .item()
                    )
                    out_list.append({"loss": round(loss_val, 6), "tokens": int(mask.sum().item())})
                return out_list

            if family == "seq2seq_adapter":
                pairs = [_row_pair(r) for r in batch]
                src_ids, src_mask = _tokenize_batch(
                    tokenizer,
                    [p[0] for p in pairs],
                    max_len=max_tokens,
                    vocab_size=vocab_size,
                    device=device,
                )
                gen = model.generate(
                    input_ids=src_ids, attention_mask=src_mask, max_new_tokens=32, do_sample=False
                )
                out_list = []
                for seq in gen.cpu().tolist():
                    if tokenizer is not None:
                        txt = str(tokenizer.decode(seq, skip_special_tokens=True))
                    else:
                        txt = " ".join(str(x) for x in seq[:12])
                    out_list.append({"prediction": txt})
                return out_list

        raise ValueError(f"Unsupported family {family!r}.")

    per_row: list[dict[str, Any]] = []
    for i in range(0, len(target_rows), batch_size):
        batch = target_rows[i : i + batch_size]
        preds = _predict_batch(batch)
        base_preds: list[dict[str, Any]] | None = None
        if include_base and has_adapter and hasattr(model, "disable_adapter"):
            with model.disable_adapter():
                base_preds = _predict_batch(batch)
        for j, row in enumerate(batch):
            rec: dict[str, Any] = {
                "row_key": str(row["row_key"]),
                "split": str(row.get("split") or ""),
            }
            if mode == "eval":
                if task == "regression":
                    rec["target"] = float(row.get("target_value") or 0.0)
                elif task == "text":
                    rec["target"] = _row_pair(row)[1]
                elif task == "classification":
                    rec["target"] = str(row.get("label") or "")
            rec.update(preds[j])
            if base_preds is not None:
                if "prediction" in base_preds[j]:
                    rec["base_prediction"] = base_preds[j]["prediction"]
                if "loss" in base_preds[j]:
                    rec["base_loss"] = base_preds[j]["loss"]
            per_row.append(rec)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_per_row_parquet(out_dir / "per_row.parquet", per_row)
    elapsed = round(time.monotonic() - started, 2)
    versions = {"torch": torch.__version__}
    for pkg in ("transformers", "peft", "bitsandbytes"):
        with contextlib.suppress(Exception):
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))

    result_payload = {
        "bundle_id": bundle_id,
        "format": 2,
        "kind": mode,
        "family": family,
        "task": task,
        "rows_scored": len(per_row),
        "gpu": gpu_name,
        "precision": prec_label,
        "seconds": elapsed,
        "versions": versions,
    }
    (out_dir / "result.json").write_text(
        json.dumps(result_payload, indent=2) + "\n", encoding="utf-8"
    )
    written = ["per_row.parquet", "result.json"]
    archive = _save_output_archive(out_dir, written)
    say(
        f"Remote {mode} complete: {len(per_row):,} rows on {gpu_name} "
        f"({prec_label}) in {elapsed:.1f}s."
    )
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"result": result_payload, "archive": archive, "files": written}
