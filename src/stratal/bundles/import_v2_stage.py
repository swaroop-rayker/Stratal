# pyright: basic, reportMissingImports=false
# PyTorch, transformers and PEFT are installed only in worker images.
"""The ``remote_import`` stage: format-2 ``train``, ``eval``, and ``infer`` import
(RUN-1.14, RUN-1.15, EVAL-1.6, REG-1.8; ADR-0035 §§5–6).

Accepts results from all three ingress paths:
- Streamed HTTP zip upload (`source == "upload"`)
- Cap-free `.\\imports\\` drop folder (`source == "drop_folder"`)
- Unlimited in-place `.\\remote\\<rr_id>\\` folder (`source == "remote_folder"`)

Enforces the ordered 8-step checks (`checks_v2.py`) before touching the registry,
``eval_reports``, or ``dataset_versions``:
- ``train``: checks 1–7 (including 0-VRAM meta-device shape verification) + step 8 local
  forward smoke test where the model fits (`<= 5,100 MiB` or CPU-eligible, else explicit
  ``smoke_skipped: "exceeds_local_vram"``); registers ``ModelVersion`` with ``remote_run_id``.
- ``eval``: checks 1–7 + 100% ``row_key`` coverage against local test split + local
  aggregate metric recomputation (`recompute_metrics_from_rows`, `EVAL-1.6.AC2`) + seeded
  16-row local spot-check where model fits (`compare_spot_check`, refusing on
  ``spot_check_mismatch``, `EVAL-1.6.AC1`); persists ``EvalReport`` with
  ``provenance.computed_remotely = True``.
- ``infer``: checks 1–7 + seeded local spot-check where model fits (`RUN-1.15.AC1`) +
  commits a new immutable ``DatasetVersion`` (``stage="remote_infer"``, `INV-01`–`INV-04`)
  linked to source version, model version, and ``remote_run_id``.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq
from sqlalchemy.orm import Session

from stratal.bundles import checks_v2
from stratal.bundles.checks import CHECKS, Refused
from stratal.bundles.checks_v2 import AdapterConfigV2, ExpectedV2, ResultFileV2
from stratal.bundles.import_config import ImportStageConfig
from stratal.bundles.profiles import estimate_remote_vram_from_config
from stratal.core.errors import BundleInvalid
from stratal.core.settings import get_settings
from stratal.data import registry as data_registry
from stratal.data.commit import commit_version
from stratal.data.versioning import derive_version_identity
from stratal.db.models import Dataset, EvalReport, ModelVersion, RemoteRun
from stratal.eval.remote_spot_check import (
    SpotTask,
    compare_spot_check,
    recompute_metrics_from_rows,
    select_spot_check_keys,
    verify_row_key_coverage,
)
from stratal.mon.events import MetricValue, utc_now
from stratal.pretrained.catalog import CATALOG, local_path
from stratal.pretrained.status import models_dir
from stratal.registry import store
from stratal.runtime.gpu_lease import gpu_lease
from stratal.runtime.jobs import config_hash
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows, read_metadata

if TYPE_CHECKING:
    from stratal.runtime.stages import StageResult, StageRun

STAGE = "remote_import"
LOCAL_VRAM_LIMIT_MB = 5_100
VRAM_FRACTION = 0.85
DEFAULT_SPOT_CHECK_SIZE = 16


def _as_spot_task(raw: str) -> SpotTask:
    if raw == "regression":
        return "regression"
    if raw == "loss":
        return "loss"
    if raw == "text":
        return "text"
    return "classification"


class _Reporter:
    def __init__(self, run: StageRun) -> None:
        self.run = run

    def report(self, name: str, result: str, detail: str) -> None:
        idx = CHECKS.index(name)
        self.run.ctx.emit(
            stage=STAGE,
            substage="check",
            message=f"{name}: {result}" + (f" · {detail}" if detail else ""),
            metrics={"check": name, "result": result, "index": idx},
            step=idx + (1 if result == "passed" else 0),
            total=len(CHECKS),
        )


def _local_base_dir(data_dir: Path, base_model: str) -> Path | None:
    if not base_model or base_model.startswith(("scratch:", "version:")):
        return None
    base_name = base_model.split("@", 1)[0]
    if base_name in CATALOG:
        p = local_path(models_dir(data_dir), base_name)
        return p if p.is_dir() else None
    # External models stored under models/<name>/<revision> or models/<name>
    cand_root = models_dir(data_dir) / base_name
    if cand_root.is_dir():
        if (cand_root / "config.json").is_file():
            return cand_root
        for sub in sorted(cand_root.iterdir()):
            if sub.is_dir() and (sub / "config.json").is_file():
                return sub
    return None


def _fits_local_hardware(
    family: str,
    config: dict[str, Any],
    model_meta: dict[str, Any],
    base_dir: Path | None,
) -> tuple[bool, str]:
    """Return ``(fits_locally, reason_if_skipped)``."""
    # Pretrained families require the base weights locally to run a forward pass.
    if family != "builder" and base_dir is None:
        return False, "base_not_pulled_locally"
    est = estimate_remote_vram_from_config(
        family=family,
        kind="eval",
        config=config,
        model_meta=model_meta,
        profile_id="t4_16gb",
    )
    if est.vram_mb > LOCAL_VRAM_LIMIT_MB:
        return False, f"estimated_vram_mb ({est.vram_mb:.0f}) > {LOCAL_VRAM_LIMIT_MB}"
    return True, ""


def _read_per_row_parquet(path: Path) -> list[dict[str, Any]]:
    """Stream ``per_row.parquet`` with ``pre_buffer=False``."""
    pf = pq.ParquetFile(path, pre_buffer=False)
    rows: list[dict[str, Any]] = []
    for batch in pf.iter_batches(batch_size=2_000):
        rows.extend(batch.to_pylist())
    return rows


def _local_split_rows(
    run: StageRun, split_version_id: str, *, eval_only: bool
) -> tuple[list[dict[str, Any]], dict[str, str], str]:
    """Stream accepted rows from the local dataset version manifest."""
    with Session(run.engine) as session:
        version, manifest_path = data_registry.manifest_for(session, run.data_dir, split_version_id)
        dtype = str(version.dtype or "")
    meta = read_metadata(manifest_path)
    out: list[dict[str, Any]] = []
    for row in iter_rows(manifest_path):
        if row.get("status") != STATUS_ACCEPTED:
            continue
        if eval_only and str(row.get("split") or "") != "test":
            continue
        out.append(dict(row))
    return out, meta, dtype


def _run_local_smoke_train(
    *,
    family: str,
    is_adapter: bool,
    config: dict[str, Any],
    model_meta: dict[str, Any],
    adapter_cfg: AdapterConfigV2 | None,
    weights_file: Path,
    base_dir: Path | None,
) -> tuple[str, str]:
    """Step 8 for ``train``: 1-item forward smoke check (or explicit skip if oversized)."""
    fits, skip_reason = _fits_local_hardware(family, config, model_meta, base_dir)
    if not fits:
        return (
            "skipped",
            f"exceeds_local_vram ({skip_reason})" if "vram" in skip_reason else skip_reason,
        )

    try:
        import torch
        from safetensors.torch import load_file
    except ImportError:
        return "skipped", "torch_unavailable_in_image"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
    try:
        if family == "builder":
            from stratal.train.remote_runner import _build_builder_model, _builder_forward

            model, meta = _build_builder_model(
                {"config": config, "model_meta": model_meta}, None, device=device
            )
            state = load_file(str(weights_file))
            if is_adapter and adapter_cfg is not None:
                from peft import LoraConfig, get_peft_model
                from peft.utils import set_peft_model_state_dict

                model = get_peft_model(
                    model,
                    LoraConfig(
                        r=adapter_cfg.r,
                        lora_alpha=adapter_cfg.lora_alpha,
                        target_modules=list(adapter_cfg.target_modules),
                    ),
                ).to(device)
                set_peft_model_state_dict(model, state)
            else:
                model.load_state_dict(state, strict=False)
            model.eval()
            shape = [int(x) for x in (meta.get("input_shape") or [3, 32, 32])]
            dummy_dtype = torch.long if meta.get("input_kind") == "tokens" else torch.float32
            with torch.no_grad():
                dummy = torch.zeros((1, *shape), dtype=dummy_dtype, device=device)
                out = _builder_forward(model, dummy)
            if not bool(torch.isfinite(out).all()):
                raise Refused(
                    "smoke_failed",
                    "Local forward smoke test produced NaN or Inf output.",
                    "Export a new bundle with a lower learning rate and re-train.",
                )
            return "passed", f"1-item forward finite on {device}"

        assert base_dir is not None and adapter_cfg is not None
        from peft import LoraConfig, get_peft_model
        from peft.utils import set_peft_model_state_dict
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForImageClassification,
            AutoModelForSeq2SeqLM,
            AutoModelForSequenceClassification,
        )

        classes = list(model_meta.get("classes") or [])
        if family == "encoder_adapter":
            base_m = AutoModelForSequenceClassification.from_pretrained(
                base_dir,
                num_labels=max(1, len(classes)),
                ignore_mismatched_sizes=True,
                local_files_only=True,
            ).to(device)
        elif family == "vision_adapter":
            base_m = AutoModelForImageClassification.from_pretrained(
                base_dir,
                num_labels=max(1, len(classes)),
                ignore_mismatched_sizes=True,
                local_files_only=True,
            ).to(device)
        elif family == "seq2seq_adapter":
            base_m = AutoModelForSeq2SeqLM.from_pretrained(base_dir, local_files_only=True).to(
                device
            )
        else:
            base_m = AutoModelForCausalLM.from_pretrained(base_dir, local_files_only=True).to(
                device
            )

        peft_m = get_peft_model(
            base_m,
            LoraConfig(
                r=adapter_cfg.r,
                lora_alpha=adapter_cfg.lora_alpha,
                target_modules=list(adapter_cfg.target_modules),
                modules_to_save=list(adapter_cfg.modules_to_save) or None,
            ),
        ).to(device)
        set_peft_model_state_dict(peft_m, load_file(str(weights_file)))
        peft_m.eval()
        with torch.no_grad():
            if family == "vision_adapter":
                sz = int(getattr(base_m.config, "image_size", 224))
                out = peft_m(pixel_values=torch.zeros((1, 3, sz, sz), device=device)).logits
            elif family == "seq2seq_adapter":
                ids = torch.ones((1, 8), dtype=torch.long, device=device)
                out = peft_m(input_ids=ids, decoder_input_ids=ids).logits
            else:
                ids = torch.ones((1, 8), dtype=torch.long, device=device)
                out = peft_m(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        if not bool(torch.isfinite(out).all()):
            raise Refused(
                "smoke_failed",
                "Local forward smoke test produced NaN or Inf logits.",
                "Re-train with a lower learning rate.",
            )
        return "passed", f"1-item forward finite on {device}"
    except Refused:
        raise
    except Exception as exc:
        raise Refused(
            "smoke_failed",
            f"Local smoke test failed ({type(exc).__name__}: {exc}).",
            "Re-run the bundle or check adapter compatibility.",
        ) from exc
    finally:
        if device == "cuda":
            torch.cuda.empty_cache()


def _run_local_spot_check(
    run: StageRun,
    *,
    row: RemoteRun,
    task: str,
    local_rows: list[dict[str, Any]],
    remote_rows: list[dict[str, Any]],
    model_meta: dict[str, Any],
    base_dir: Path | None,
) -> dict[str, Any]:
    """Step 8 for ``eval`` / ``infer``: deterministic seeded local spot-check (EVAL-1.6.AC1)."""
    # Optional test hook in remote_runs.config for unit/integration deterministic verification.
    if row.config.get("_spot_check_local_rows") is not None:
        local_map = dict(row.config["_spot_check_local_rows"])
        remote_by_key = {str(r["row_key"]): r for r in remote_rows}
        picked_keys = select_spot_check_keys(
            sorted(local_map.keys()), seed=int(row.seed), sample_size=DEFAULT_SPOT_CHECK_SIZE
        )
        loc_sub = {k: local_map[k] for k in picked_keys if k in local_map}
        rem_sub = {k: remote_by_key[k] for k in picked_keys if k in remote_by_key}
        res = compare_spot_check(task=_as_spot_task(task), local_rows=loc_sub, remote_rows=rem_sub)
        if not res.passed:
            raise Refused(
                "spot_check_mismatch",
                f"Local spot-check disagreed with remote outputs: {res.detail}",
                "Verify the right model weights & dataset were used remotely, then re-run.",
            )
        return res.to_dict()

    fits, skip_reason = _fits_local_hardware(row.family, row.config, model_meta, base_dir)
    if not fits:
        return {
            "status": "skipped_too_large_for_local",
            "reason": skip_reason,
            "sample_size": 0,
        }

    # Verify we have the model version weights locally to re-score the sampled rows.
    if not row.model_version_id:
        return {
            "status": "skipped_too_large_for_local",
            "reason": "no_local_model_version",
            "sample_size": 0,
        }
    with Session(run.engine) as session:
        mv = session.get(ModelVersion, row.model_version_id)
        if mv is None or mv.weights_status != "present" or not mv.weights_path:
            return {
                "status": "skipped_too_large_for_local",
                "reason": "local_weights_missing",
                "sample_size": 0,
            }
        weights_dir = run.data_dir / mv.weights_path

    try:
        import torch
    except ImportError:
        return {
            "status": "skipped_too_large_for_local",
            "reason": "torch_unavailable_in_image",
            "sample_size": 0,
        }

    keys = select_spot_check_keys(
        [str(r["row_key"]) for r in local_rows],
        seed=int(row.seed),
        sample_size=DEFAULT_SPOT_CHECK_SIZE,
    )
    local_by_key = {str(r["row_key"]): r for r in local_rows}
    remote_by_key = {str(r["row_key"]): r for r in remote_rows}
    sample_local = [local_by_key[k] for k in keys if k in local_by_key]
    blobs = BlobStore(run.data_dir)

    # Materialize a tiny temp dir with only the <= 16 sampled rows for remote_runner.
    tmp_dir = run.data_dir / "tmp" / f"spot-{row.id}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    (tmp_dir / "data" / "files").mkdir(parents=True)
    (tmp_dir / "out").mkdir(parents=True)
    try:
        import pyarrow as pa

        spot_rows: list[dict[str, Any]] = []
        for idx, r in enumerate(sample_local, start=1):
            file_rel = None
            if r.get("sha256"):
                src = blobs.path_for(str(r["sha256"]))
                if src.is_file():
                    file_rel = f"files/{idx}{src.suffix or '.jpg'}"
                    shutil.copyfile(src, tmp_dir / "data" / file_rel)
            spot_rows.append(
                {
                    "row_key": str(r["row_key"]),
                    "split": str(r.get("split") or "test"),
                    "label": str(r["label"]) if r.get("label") is not None else None,
                    "caption": str(r["caption"]) if r.get("caption") is not None else None,
                    "text": str(r["text"]) if r.get("text") is not None else None,
                    "record": str(r["record"]) if r.get("record") is not None else None,
                    "target_value": float(r["target_value"])
                    if r.get("target_value") is not None
                    else None,
                    "file_rel": file_rel,
                }
            )
        pq.write_table(pa.Table.from_pylist(spot_rows), tmp_dir / "data" / "rows.parquet")

        from stratal.train.remote_runner import run_eval_or_infer_v2

        manifest_stub = {
            "bundle_id": row.id,
            "format": 2,
            "kind": row.kind,
            "family": row.family,
            "seed": int(row.seed),
            "config": {k: v for k, v in row.config.items() if not k.startswith("_")},
            "model_meta": model_meta,
            "adapter": row.config.get("_adapter"),
            "base": {"model": row.base_model},
        }
        device_req = "cuda" if torch.cuda.is_available() else "cpu"
        if device_req == "cuda":
            with gpu_lease(run.engine, holder=f"{run.ctx.job_id}/{STAGE}", wait_s=60):
                run_eval_or_infer_v2(
                    mode=row.kind,
                    manifest=manifest_stub,
                    data_root=tmp_dir / "data",
                    weights_dir=weights_dir,
                    base_dir=base_dir,
                    out_dir=tmp_dir / "out",
                    requested_device="cuda",
                    say=lambda _m: None,
                )
        else:
            run_eval_or_infer_v2(
                mode=row.kind,
                manifest=manifest_stub,
                data_root=tmp_dir / "data",
                weights_dir=weights_dir,
                base_dir=base_dir,
                out_dir=tmp_dir / "out",
                requested_device="cpu",
                say=lambda _m: None,
            )
        local_scored = {
            str(r["row_key"]): r for r in _read_per_row_parquet(tmp_dir / "out" / "per_row.parquet")
        }
        remote_sub = {k: remote_by_key[k] for k in local_scored if k in remote_by_key}
        res = compare_spot_check(
            task=_as_spot_task(task), local_rows=local_scored, remote_rows=remote_sub
        )
        if not res.passed:
            raise Refused(
                "spot_check_mismatch",
                f"Local spot-check disagreed with remote outputs: {res.detail}",
                "Verify the remote bundle used the exact model weights & dataset, then re-run.",
            )
        return res.to_dict()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _register_trained_v2(
    run: StageRun,
    row: RemoteRun,
    files: dict[str, Path],
    result: ResultFileV2,
    *,
    is_adapter: bool,
    smoke_status: str,
    smoke_detail: str,
    model_meta: dict[str, Any],
) -> str:
    """Register a remotely trained format-2 model or adapter version in ``model_versions``."""
    ctx = run.ctx
    assert row.dataset_version_id is not None
    clean_cfg = {k: v for k, v in row.config.items() if not k.startswith("_")}
    with Session(run.engine) as session, session.begin():
        version = data_registry.get_version(session, row.dataset_version_id)
        dataset = session.get(Dataset, version.dataset_id)
        assert dataset is not None
        if row.family == "builder":
            model_spec = dict(
                clean_cfg.get("model") or model_meta.get("model_spec") or {"name": "mlp"}
            )
            lineage_name = f"Remote builder ({model_spec.get('name', 'graph')})"
            task = str(model_meta.get("task") or "classification")
        else:
            model_spec = {
                "name": "adapter",
                "family": row.family,
                "base": row.base_model,
            }
            lineage_name = f"Remote {row.family} · {row.base_model.split('@', 1)[0]}"
            task = str(
                model_meta.get("task") or ("loss" if row.family == "qlora" else "classification")
            )

        lineage = store.ensure_lineage(
            session,
            model_spec=model_spec,
            dataset_id=dataset.id,
            dataset_slug=dataset.slug,
            input_shape=list(model_meta.get("input_shape") or []),
            classes=list(model_meta.get("classes") or []),
            parameters=int(model_meta.get("parameters") or 0),
            task=task,
            name=lineage_name,
        )
        parent_id = row.model_version_id
        if parent_id is None and is_adapter:
            base_v = store.base_of(session, lineage.id)
            if base_v is None:
                base_v = store.add_base(
                    session,
                    lineage=lineage,
                    version_id=store.new_version_id(),
                    job_id=ctx.job_id,
                    dataset_version_id=row.dataset_version_id,
                    config={"base": row.base_model},
                    config_hash=row.base_model,
                    weights_bytes=0,
                    note=f"Remote base reference {row.base_model}",
                )
            parent_id = base_v.id

        version_id = store.new_version_id()
        target = run.data_dir / store.version_folder(lineage.id, version_id)
        partial = target.with_name(target.name + ".part")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        for name, src_p in files.items():
            if name in (
                "model.safetensors",
                "adapter_model.safetensors",
                "adapter_config.json",
                "model.json",
            ):
                shutil.copyfile(src_p, partial / name)
        (partial / "run.json").write_text(
            json.dumps(
                {
                    "version_id": version_id,
                    "remote_run_id": row.id,
                    "family": row.family,
                    "base_model": row.base_model,
                    "config": clean_cfg,
                    "smoke_status": smoke_status,
                    "smoke_detail": smoke_detail,
                    "remote": result.model_dump(mode="json"),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(partial, target)
        weights_bytes = sum(p.stat().st_size for p in target.iterdir() if p.is_file())
        metrics: dict[str, Any] = {
            "remote_val_loss": result.val_loss,
            "base_val_loss": result.base_val_loss,
            "steps": result.steps,
            "gpu": result.gpu,
            "precision": result.precision,
            "remote_seconds": result.seconds,
            "smoke_status": smoke_status,
        }
        if smoke_status == "skipped":
            metrics["smoke_skipped"] = smoke_detail
        made = store.record_run(
            session,
            lineage_id=lineage.id,
            job_id=ctx.job_id,
            state="trained",
            parent_version_id=parent_id,
            dataset_version_id=row.dataset_version_id,
            config=clean_cfg,
            config_hash=config_hash(clean_cfg),
            history=list(result.history or []),
            metrics=metrics,
            version_id=version_id,
            weights_bytes=weights_bytes,
            trained_at=utc_now(),
            adapter_of=row.base_model if is_adapter else None,
        )
        made.remote_run_id = row.id
        live = session.get(RemoteRun, row.id)
        assert live is not None
        live.state = "imported"
        live.version_id = version_id
        live.imported_at = utc_now()
        live.refusal = None
        live.import_job_id = ctx.job_id
    return version_id


def _register_eval_v2(
    run: StageRun,
    row: RemoteRun,
    result: ResultFileV2,
    *,
    task: str,
    recomputed: dict[str, Any],
    spot_check: dict[str, Any],
) -> int:
    """Persist an ``eval_reports`` row marked ``computed_remotely: true`` (EVAL-1.6)."""
    assert row.dataset_version_id is not None
    report_payload: dict[str, Any] = {
        "kind": "adapter_eval",
        "family": row.family,
        "task": task,
        "metrics": dict(recomputed),
        "rows_scored": int(recomputed.get("n", 0)),
        "better": recomputed.get("better"),
        "same": recomputed.get("same"),
        "worse": recomputed.get("worse"),
        "provenance": {
            "computed_remotely": True,
            "recomputed_locally": True,
            "remote_run_id": row.id,
            "target_profile": row.target_profile,
            "gpu": result.gpu,
            "precision": result.precision,
            "seconds": result.seconds,
            "versions": result.versions,
            "spot_check": spot_check,
        },
    }
    with Session(run.engine) as session, session.begin():
        er = EvalReport(
            version_id=row.dataset_version_id,
            kind="adapter_eval",
            report=report_payload,
            job_id=run.ctx.job_id,
            model_version_id=row.model_version_id,
        )
        session.add(er)
        session.flush()
        eval_report_id = int(er.id)
        live = session.get(RemoteRun, row.id)
        assert live is not None
        live.state = "imported"
        live.eval_report_id = eval_report_id
        live.imported_at = utc_now()
        live.refusal = None
        live.import_job_id = run.ctx.job_id
    return eval_report_id


def _register_infer_v2(
    run: StageRun,
    row: RemoteRun,
    files: dict[str, Path],
    result: ResultFileV2,
    *,
    local_rows: list[dict[str, Any]],
    remote_rows: list[dict[str, Any]],
    source_meta: dict[str, str],
    source_dtype: str,
    spot_check: dict[str, Any],
) -> str:
    """Commit remote batch predictions as a new immutable ``DatasetVersion`` (RUN-1.15)."""
    assert row.dataset_version_id is not None
    blobs = BlobStore(run.data_dir)
    remote_by_key = {str(r["row_key"]): r for r in remote_rows}

    # Ingest any generated output files (e.g. image_lora batch images) into BlobStore.
    stored_outputs: dict[str, str] = {}
    new_blob_bytes = 0
    for norm, path in files.items():
        if norm.startswith("outputs/"):
            stored = blobs.put_file(path)
            stored_outputs[norm] = stored.sha256
            if stored.created:
                new_blob_bytes += stored.size_bytes

    def _merged_rows() -> Iterator[dict[str, Any]]:
        for src in local_rows:
            rk = str(src["row_key"])
            pred = remote_by_key.get(rk, {})
            out = dict(src)
            # Attach prediction payload into standard manifest columns without dropping rows.
            if pred.get("prediction") is not None:
                out["label"] = str(pred["prediction"])
            if pred.get("generated_text") is not None:
                out["caption"] = str(pred["generated_text"])
            if pred.get("output_file") and str(pred["output_file"]) in stored_outputs:
                out["sha256"] = stored_outputs[str(pred["output_file"])]
            if pred.get("probabilities") is not None or pred.get("confidence") is not None:
                existing_rec: dict[str, Any] = {}
                if isinstance(out.get("record"), str) and out["record"]:
                    try:
                        parsed = json.loads(out["record"])
                        if isinstance(parsed, dict):
                            existing_rec = parsed
                    except ValueError:
                        pass
                existing_rec["_remote_prediction"] = {
                    k: v
                    for k, v in pred.items()
                    if k in ("prediction", "confidence", "probabilities", "generated_text", "loss")
                    and v is not None
                }
                out["record"] = json.dumps(existing_rec, ensure_ascii=False)
            yield out

    infer_cfg = {
        "remote_run_id": row.id,
        "model_version_id": row.model_version_id,
        "family": row.family,
        "gpu": result.gpu,
        "precision": result.precision,
        "spot_check": spot_check,
    }
    passthrough_meta = {
        k: v
        for k, v in source_meta.items()
        if k.startswith("stratal.") and k not in ("stratal.stage", "stratal.parent_version_id")
    }
    passthrough_meta["stratal.remote_run_id"] = row.id
    if row.model_version_id:
        passthrough_meta["stratal.model_version_id"] = row.model_version_id

    record = commit_version(
        data_dir=run.data_dir,
        stage="remote_infer",
        parent_version_id=row.dataset_version_id,
        rows=_merged_rows(),
        config=infer_cfg,
        derive=derive_version_identity,
        sink=run.ctx,
        metadata=passthrough_meta,
    )
    import dataclasses

    with Session(run.engine) as session, session.begin():
        parent_ver = data_registry.get_version(session, row.dataset_version_id)
        dataset = session.get(Dataset, parent_ver.dataset_id)
        assert dataset is not None
        final_record = dataclasses.replace(record, dtype=source_dtype or parent_ver.dtype)
        data_registry.register_version(
            session,
            dataset=dataset,
            record=final_record,
            new_blob_bytes=new_blob_bytes,
            created_by_job_id=run.ctx.job_id,
        )
        live = session.get(RemoteRun, row.id)
        assert live is not None
        live.state = "imported"
        live.output_dataset_version_id = record.version_id
        live.imported_at = utc_now()
        live.refusal = None
        live.import_job_id = run.ctx.job_id
    return record.version_id


def run_remote_import(run: StageRun) -> StageResult:
    """Execute the ``remote_import`` stage for format-2 ``train``, ``eval``, or ``infer``."""
    from stratal.runtime.stages import StageResult

    cfg = ImportStageConfig.model_validate(run.config)
    ctx = run.ctx
    if cfg.source == "drop_folder":
        ctx.emit(
            stage=STAGE, substage="pickup", message=f"Picked up from drop folder: {cfg.dropped}"
        )
    elif cfg.source == "remote_folder":
        ctx.emit(
            stage=STAGE,
            substage="pickup",
            message=f"Reading in-place remote folder: {cfg.upload}",
        )

    with Session(run.engine) as session:
        row = session.get(RemoteRun, cfg.remote_run_id)
        if row is None:
            raise BundleInvalid("unknown_bundle", f"No remote run {cfg.remote_run_id!r}.")
        session.expunge(row)

    if row.dataset_version_id is None:
        raise BundleInvalid(
            "unknown_bundle",
            f"{row.id}'s source dataset version was deleted, so its result cannot be checked.",
            "Export a new bundle from a dataset version that exists.",
        )

    model_meta = dict(row.config.get("_model_meta") or {})
    adapter_meta = row.config.get("_adapter")
    is_adapter = row.family != "builder" or bool(row.config.get("lora"))
    expected = ExpectedV2(
        bundle_id=row.id,
        kind=row.kind,
        family=row.family,
        already_imported=row.state == "imported",
        is_adapter=is_adapter,
        base_model=row.base_model,
        rank=int(adapter_meta["rank"])
        if isinstance(adapter_meta, dict) and "rank" in adapter_meta
        else None,
        alpha=int(adapter_meta["alpha"])
        if isinstance(adapter_meta, dict) and "alpha" in adapter_meta
        else None,
        target_modules=tuple(adapter_meta.get("target_modules") or ())
        if isinstance(adapter_meta, dict)
        else (),
        task=str(model_meta.get("task")) if model_meta.get("task") else None,
        classes=tuple(str(c) for c in (model_meta.get("classes") or ())),
    )

    upload_file: Path | None = None
    work_dir: Path | None = None
    report = _Reporter(run).report
    current = CHECKS[0]
    try:
        # Step 1 & Step 2: unsafe_zip/unsafe_folder + unexpected_file
        report(current, "checking", "")
        if cfg.source == "remote_folder":
            remote_root = get_settings().remote_dir
            _, folder_files = checks_v2.check_folder_safe(remote_root, cfg.upload)
            report(current, "passed", f"{len(folder_files)} files in remote folder")
            current = "unexpected_file"
            mapped = checks_v2.check_files_v2(
                list(folder_files.keys()), kind=row.kind, is_adapter=is_adapter
            )
            files: dict[str, Path] = {norm: folder_files[raw] for norm, raw in mapped.items()}
            report(current, "passed", ", ".join(sorted(files)))
        else:
            upload_file = run.data_dir / cfg.upload
            max_bytes = (
                get_settings().bundle_upload_max_mb * 2**20 if cfg.source == "upload" else None
            )
            infos = checks_v2.check_zip_v2(upload_file, kind=row.kind, max_total_bytes=max_bytes)
            report(current, "passed", f"{len(infos)} entries")
            current = "unexpected_file"
            mapped = checks_v2.check_files_v2(
                [i.filename for i in infos], kind=row.kind, is_adapter=is_adapter
            )
            work_dir = upload_file.with_name(f".{upload_file.stem}.d")
            shutil.rmtree(work_dir, ignore_errors=True)
            files = checks_v2.extract_zip_v2(
                upload_file, infos, mapped, work_dir, max_total_bytes=max_bytes
            )
            report(current, "passed", ", ".join(sorted(files)))

        # Step 3: not_safetensors (safetensors for train; Parquet for eval/infer)
        current = "not_safetensors"
        tensors: dict[str, Any] = {}
        weights_file: Path | None = None
        if row.kind == "train":
            weights_file = (
                files["adapter_model.safetensors"] if is_adapter else files["model.safetensors"]
            )
            tensors = checks_v2.read_weights_v2(weights_file)
            report(current, "passed", f"{len(tensors)} safetensors tensors")
        else:
            n_rows, cols = checks_v2.check_parquet_v2(files["per_row.parquet"])
            report(current, "passed", f"per_row.parquet ({n_rows:,} rows, {len(cols)} cols)")

        # Step 4: unknown_bundle
        current = "unknown_bundle"
        result = checks_v2.check_result_v2(files["result.json"], expected)
        report(current, "passed", row.id)

        # Step 5: config_mismatch
        current = "config_mismatch"
        adapter_cfg = checks_v2.check_config_v2(result, files.get("adapter_config.json"), expected)
        report(current, "passed", f"{row.kind}/{row.family}")

        base_dir = _local_base_dir(run.data_dir, row.base_model)

        if row.kind == "train":
            # Step 6: shape_mismatch (0-VRAM meta-device check)
            current = "shape_mismatch"
            exp_shapes = checks_v2.expected_shapes_meta_v2(
                family=row.family,
                is_adapter=is_adapter,
                config={k: v for k, v in row.config.items() if not k.startswith("_")},
                model_meta=model_meta,
                adapter_cfg=adapter_cfg,
                base_dir=base_dir,
            )
            checks_v2.check_shapes_v2(
                tensors, exp_shapes, is_adapter=is_adapter, rank=expected.rank
            )
            report(current, "passed", f"{len(tensors)} tensors verified at 0-VRAM meta")

            # Step 7: bad_values
            current = "bad_values"
            dtypes = checks_v2.check_values_v2(tensors)
            report(current, "passed", f"{', '.join(dtypes)}, all finite")

            # Step 8: smoke_failed
            current = "smoke_failed"
            assert weights_file is not None
            smoke_status, smoke_detail = _run_local_smoke_train(
                family=row.family,
                is_adapter=is_adapter,
                config={k: v for k, v in row.config.items() if not k.startswith("_")},
                model_meta=model_meta,
                adapter_cfg=adapter_cfg,
                weights_file=weights_file,
                base_dir=base_dir,
            )
            report(current, "passed", f"{smoke_status}: {smoke_detail}")

            version_id = _register_trained_v2(
                run,
                row,
                files,
                result,
                is_adapter=is_adapter,
                smoke_status=smoke_status,
                smoke_detail=smoke_detail,
                model_meta=model_meta,
            )
            metrics: dict[str, MetricValue] = {
                "remote_run_id": row.id,
                "kind": "train",
                "model_version_id": version_id,
                "gpu": result.gpu,
                "smoke_status": smoke_status,
            }
            ctx.emit(
                stage=STAGE,
                substage="finish",
                message=f"Registered {version_id} trained remotely on {result.gpu} ({row.id})",
                metrics=metrics,
            )
            return StageResult(metrics=metrics)

        # ---- eval / infer paths (Steps 6, 7, 8) ----
        local_rows, source_meta, source_dtype = _local_split_rows(
            run, row.dataset_version_id, eval_only=(row.kind == "eval")
        )
        remote_rows = _read_per_row_parquet(files["per_row.parquet"])

        # Step 6: row_key coverage check (100% match with local split)
        current = "shape_mismatch"
        expected_keys = [str(r["row_key"]) for r in local_rows]
        remote_keys = [str(r["row_key"]) for r in remote_rows]
        cov_ok, cov_detail = verify_row_key_coverage(expected_keys, remote_keys)
        if not cov_ok:
            raise Refused(
                "shape_mismatch",
                f"per_row.parquet row_key coverage mismatch: {cov_detail}",
                "Re-run the remote bundle on the exact split version exported.",
            )
        report(current, "passed", f"{len(remote_rows):,} row_keys match 100%")

        # Step 7: finite values check
        current = "bad_values"
        import math

        for r in remote_rows:
            for num_col in ("confidence", "loss", "base_loss"):
                val = r.get(num_col)
                if val is not None and (
                    not isinstance(val, (int, float)) or not math.isfinite(float(val))
                ):
                    raise Refused(
                        "bad_values",
                        f"Row {r.get('row_key')} has non-finite {num_col}={val!r}.",
                        "Re-run remote evaluation/inference.",
                    )
        report(current, "passed", "all per-row values finite")

        # Step 8: seeded local spot-check (where model fits)
        current = "smoke_failed"
        task = str(result.task or model_meta.get("task") or "classification")
        spot_check = _run_local_spot_check(
            run,
            row=row,
            task=task,
            local_rows=local_rows,
            remote_rows=remote_rows,
            model_meta=model_meta,
            base_dir=base_dir,
        )
        report(current, "passed", f"spot-check {spot_check.get('status')}")

        if row.kind == "eval":
            recomputed = recompute_metrics_from_rows(
                task=_as_spot_task(task),
                rows=remote_rows,
                classes=list(model_meta.get("classes") or []),
            )
            eval_report_id = _register_eval_v2(
                run, row, result, task=task, recomputed=recomputed, spot_check=spot_check
            )
            metrics_eval: dict[str, MetricValue] = {
                "remote_run_id": row.id,
                "kind": "eval",
                "eval_report_id": eval_report_id,
                "rows_scored": len(remote_rows),
                "gpu": result.gpu,
                "spot_check_status": str(spot_check.get("status", "")),
            }
            ctx.emit(
                stage=STAGE,
                substage="finish",
                message=(
                    f"Saved remote eval report #{eval_report_id} "
                    f"({len(remote_rows):,} rows on {result.gpu})"
                ),
                metrics=metrics_eval,
            )
            return StageResult(metrics=metrics_eval)

        # kind == "infer"
        out_ver_id = _register_infer_v2(
            run,
            row,
            files,
            result,
            local_rows=local_rows,
            remote_rows=remote_rows,
            source_meta=source_meta,
            source_dtype=source_dtype,
            spot_check=spot_check,
        )
        metrics_infer: dict[str, MetricValue] = {
            "remote_run_id": row.id,
            "kind": "infer",
            "output_dataset_version_id": out_ver_id,
            "rows_scored": len(remote_rows),
            "gpu": result.gpu,
            "spot_check_status": str(spot_check.get("status", "")),
        }
        ctx.emit(
            stage=STAGE,
            substage="finish",
            message=(
                f"Committed remote_infer version {out_ver_id} "
                f"({len(remote_rows):,} rows on {result.gpu})"
            ),
            metrics=metrics_infer,
        )
        return StageResult(metrics=metrics_infer)

    except Refused as refused:
        report(current, "failed", refused.detail)
        with Session(run.engine) as session, session.begin():
            live = session.get(RemoteRun, row.id)
            if live is not None:
                live.refusal = {
                    "reason": refused.reason,
                    "detail": refused.detail,
                    "suggested_action": refused.action,
                    "source": cfg.source,
                    "dropped": cfg.dropped,
                }
                if live.state != "imported":
                    live.state = "refused"
                live.import_job_id = ctx.job_id
        raise BundleInvalid(refused.reason, refused.detail, refused.action) from refused
    finally:
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)
        if upload_file is not None:
            upload_file.unlink(missing_ok=True)
