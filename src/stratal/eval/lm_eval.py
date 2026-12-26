# pyright: basic, reportMissingImports=false
# PyTorch lives in the GPU/ML images (DECISIONS.md).
"""Held-out language model evaluation stage (``lm_eval``, EVAL-1.7, ADR-0031 §4).

Evaluates one or more from-scratch LM/MoE versions on their held-out ``test``
split packed token windows, computing:
- exact mean NLL per token,
- capped perplexity,
- exact tokenizer-independent **bits-per-byte (BPB)** = ``total_nll / (test_bytes * ln(2))``,
- throughput (``tokens_per_s``) and peak VRAM,
- MoE test router health (if the model contains ``TopKRouter`` layers),
- 5 deterministic held-out test prefix completions (greedy, seed 0).

Multiple models trained on the same underlying ``text_corpus`` split — even with
different ``train_tokenizer`` vocab sizes — are ranked fairly by ``bpb`` (lower
is better).
"""

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from stratal.core.errors import NotFound, StratalError, WeightsDeleted
from stratal.data import registry
from stratal.data.tokenizer_stage import SampleTokenizer, tokenizer_metadata
from stratal.db.models import EvalReport, ModelLineage
from stratal.eval.lm_metrics import compute_lm_metrics, compute_router_health
from stratal.registry import store
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows

STAGE = "lm_eval"
NUM_PREFIXES = 5
PREFIX_CHARS = 80
REF_CHARS = 120


class LmEvalConfig(BaseModel):
    """Settings for the ``lm_eval`` report stage (EVAL-1.7, ADR-0031 §4)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_version_id: str = Field(pattern=r"^mv_[0-9a-f]{12}$")
    others: list[str] = Field(default_factory=lambda: list[str](), max_length=6)
    max_new_tokens: int = Field(default=48, ge=8, le=256)
    seed: int = Field(default=0, ge=0)


def extract_test_prefixes(manifest: Path, *, limit: int = NUM_PREFIXES) -> list[dict[str, Any]]:
    """Deterministically extract up to ``limit`` (prompt, reference) pairs from test documents."""
    test_docs: list[tuple[str, str]] = []
    for row in iter_rows(manifest, columns=["row_key", "status", "split", "text"]):
        if row["status"] != STATUS_ACCEPTED or row["split"] != "test":
            continue
        text = str(row["text"] or "").strip()
        if len(text) >= 40:
            test_docs.append((str(row["row_key"]), text))
    test_docs.sort(key=lambda item: item[0])

    prefixes: list[dict[str, Any]] = []
    for idx, (_, text) in enumerate(test_docs[:limit]):
        cut = min(PREFIX_CHARS, max(20, len(text) // 2))
        # Snap to nearest word boundary
        space = text.rfind(" ", 0, cut + 1)
        if space > 16:
            cut = space
        prompt = text[:cut].strip()
        reference = text[cut : cut + REF_CHARS].strip()
        prefixes.append({"index": idx, "prompt": prompt, "reference": reference})
    return prefixes


def evaluate_lm_model(
    model: Any,
    test_dataset: Any,
    *,
    tokenizer: SampleTokenizer,
    eos_id: int | None,
    ctx_len: int,
    prefixes: Sequence[dict[str, Any]],
    max_new_tokens: int = 48,
    device: str = "cpu",
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate one compiled ``GraphModuleV2`` LM on ``test_dataset`` and ``prefixes``."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    from stratal.train.generate import generate_tokens

    model = model.to(device).eval()
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    total_nll = 0.0
    total_tokens = 0
    router_accum: list[list[float]] | None = None

    started = time.monotonic()
    with torch.no_grad():
        for x_dict, y_dict in loader:
            x_dev = {k: v.to(device) for k, v in x_dict.items()}
            y_dev = next(iter(y_dict.values())).to(device)
            outputs = model(x_dev)
            logits = next(iter(outputs.values()))
            # (B, L, V) vs (B, L)
            loss_sum = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y_dev.reshape(-1),
                reduction="sum",
            )
            total_nll += float(loss_sum.item())
            total_tokens += int(y_dev.numel())

            layer_counts = [
                [float(c) for c in mod.last_expert_counts.detach().cpu().tolist()]
                for mod in model.modules()
                if getattr(mod, "last_expert_counts", None) is not None
                and not hasattr(mod, "router")
            ]
            if layer_counts:
                if router_accum is None:
                    router_accum = [[0.0] * len(c) for c in layer_counts]
                for li, counts in enumerate(layer_counts):
                    for ei, val in enumerate(counts):
                        router_accum[li][ei] += val

    elapsed = max(time.monotonic() - started, 1e-6)
    utf8_bytes = int(getattr(test_dataset, "utf8_bytes", 0))
    lm = compute_lm_metrics(total_nll=total_nll, token_count=total_tokens, utf8_bytes=utf8_bytes)
    router_health = (
        compute_router_health(router_accum).to_dict() if router_accum is not None else None
    )

    completions: list[str] = []
    for item in prefixes:
        prompt_ids = tokenizer.encode_ids(str(item["prompt"]))
        if not prompt_ids:
            prompt_ids = [1]
        res = generate_tokens(
            model,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_id=eos_id,
            ctx_len=ctx_len,
            temperature=0.0,
        )
        completions.append(tokenizer.decode(res.generated_tokens))

    peak_vram_mb = 0.0
    if device == "cuda" and torch.cuda.is_available():
        peak_vram_mb = round(torch.cuda.max_memory_reserved() / (2**20), 1)

    return {
        "test_loss": round(lm.loss, 5),
        "perplexity": round(lm.perplexity, 4),
        "bpb": round(lm.bpb, 5),
        "test_tokens": lm.token_count,
        "test_bytes": lm.utf8_bytes,
        "tokens_per_s": round(total_tokens / elapsed, 1),
        "peak_vram_reserved_mb": peak_vram_mb,
        "router_health": router_health,
        "completions": completions,
    }


def run_lm_eval(run: Any) -> Any:
    """Execute ``lm_eval`` on one or more trained LM versions and store an ``EvalReport``."""
    import torch

    from stratal.build.compile_v2 import compile_graph_v2
    from stratal.build.shapes import Shape
    from stratal.build.spec_v2 import GraphSpecV2
    from stratal.runtime.stages import StageResult
    from stratal.train.config import ModelSpec
    from stratal.train.lm_data import load_lm_datasets
    from stratal.train.weights import read_tensors

    config = LmEvalConfig.model_validate(run.config)
    version_ids = [
        config.model_version_id,
        *(v for v in config.others if v != config.model_version_id),
    ]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with Session(run.engine) as session:
        primary = store.get_version(session, config.model_version_id)
        if primary.dataset_version_id is None:
            raise StratalError(f"{primary.id} has no dataset_version_id.")
        _, primary_manifest = registry.manifest_for(
            session, run.data_dir, primary.dataset_version_id
        )
        prefixes = extract_test_prefixes(primary_manifest)

    systems: list[dict[str, Any]] = []
    samples_by_idx: list[dict[str, Any]] = [
        {"index": p["index"], "prompt": p["prompt"], "reference": p["reference"], "outputs": {}}
        for p in prefixes
    ]

    for vid in version_ids:
        with Session(run.engine) as session:
            ver = store.get_version(session, vid)
            lineage = session.get(ModelLineage, ver.lineage_id)
            if ver.weights_status != "present" or ver.weights_path is None:
                raise WeightsDeleted(f"Weights of {vid} are not present on disk.")
            if ver.dataset_version_id is None:
                raise NotFound(f"{vid} has no dataset_version_id.")
            _, manifest = registry.manifest_for(session, run.data_dir, ver.dataset_version_id)
            folder = run.data_dir / ver.weights_path
            meta = json.loads((folder / store.META_FILE).read_text(encoding="utf-8"))
            label = lineage.name if lineage is not None else vid
            params = int(lineage.parameters) if lineage is not None else 0

        tok_meta = meta.get("tokenizer_meta") or tokenizer_metadata(manifest)
        if tok_meta is None:
            raise StratalError(f"{vid} has no tokenizer metadata for lm_eval.")
        tok_blob = BlobStore(run.data_dir).path_for(str(tok_meta["sha256"]))
        tok = SampleTokenizer.from_json(tok_blob.read_text(encoding="utf-8"))

        model_spec = ModelSpec.model_validate(meta["model"])
        if not isinstance(model_spec.graph, GraphSpecV2):
            raise StratalError(f"{vid} is not a v2 GraphSpec LM.")
        in_key = next(iter(model_spec.graph.inputs))
        out_key = next(iter(model_spec.graph.outputs))
        shape = Shape.from_json(meta["input"])
        ctx_len = int(meta.get("ctx_len") or tok_meta["max_length"])

        _, _, test_ds, _ = load_lm_datasets(
            manifest,
            run.data_dir,
            ctx_len=ctx_len,
            input_name=in_key,
            output_name=out_key,
        )
        model = compile_graph_v2(model_spec.graph, input_shapes={in_key: shape})
        tensors = read_tensors(
            folder / store.WEIGHTS_FILE, suggested_action="Re-train the version (REG-2.7)."
        )
        model.load_state_dict(tensors, strict=True)
        del tensors

        run.ctx.emit(
            stage=STAGE,
            substage="evaluate",
            message=f"Evaluating {label} ({vid}) on held-out test split ({len(test_ds)} windows)",
            metrics={"model_version_id": vid},
        )
        res = evaluate_lm_model(
            model,
            test_ds,
            tokenizer=tok,
            eos_id=int(tok_meta.get("eos_id", 2)),
            ctx_len=ctx_len,
            prefixes=prefixes,
            max_new_tokens=config.max_new_tokens,
            device=device,
        )
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

        for idx, text in enumerate(res.pop("completions")):
            samples_by_idx[idx]["outputs"][vid] = text

        systems.append(
            {
                "version_id": vid,
                "label": label,
                "parameters": params,
                "tokenizer_kind": tok_meta.get("kind"),
                "vocab_size": int(tok_meta.get("actual_vocab_size", 0)),
                **res,
            }
        )

    systems.sort(key=lambda s: float(s["bpb"]))
    best = systems[0]
    report_body: dict[str, Any] = {
        "kind": STAGE,
        "dataset_version_id": primary.dataset_version_id,
        "best_version_id": best["version_id"],
        "systems": systems,
        "samples": samples_by_idx,
    }

    with Session(run.engine) as session, session.begin():
        row = EvalReport(
            version_id=str(primary.dataset_version_id),
            kind=STAGE,
            report=report_body,
            job_id=run.ctx.job_id,
            model_version_id=primary.id,
        )
        session.add(row)
        session.flush()
        report_id = int(row.id)

    run.ctx.emit(
        stage=STAGE,
        substage="finish",
        message=f"LM evaluation complete: best BPB {best['bpb']:.4f} ({best['version_id']})",
        metrics={
            "report_id": report_id,
            "best_bpb": best["bpb"],
            "best_perplexity": best["perplexity"],
        },
    )
    return StageResult(
        metrics={
            "report_id": report_id,
            "best_bpb": best["bpb"],
            "best_perplexity": best["perplexity"],
        }
    )
