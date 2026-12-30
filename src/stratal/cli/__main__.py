"""Stratal command line.

  python -m stratal.cli ingest --dataset NAME --source /path [--min-size 256] [--label-from folder]
  python -m stratal.cli versions --dataset NAME
  python -m stratal.cli lineage VERSION_ID
  python -m stratal.cli models list
  python -m stratal.cli models pull NAME... | --all

Results are printed as JSON on standard output. Log lines go to standard error.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from stratal.core.errors import StratalError, ValidationFailed
from stratal.core.logging import configure_logging
from stratal.core.settings import get_settings
from stratal.data import registry
from stratal.data.ingest import IngestConfig, run_ingest
from stratal.data.versioning import derive_version_identity
from stratal.db.engine import get_engine
from stratal.db.models import DatasetVersion
from stratal.mon.backfill import backfill_job
from stratal.mon.sink import LogSink
from stratal.pretrained import catalog
from stratal.pretrained.pull import pull


def _version_json(version: DatasetVersion) -> dict[str, Any]:
    return {
        "version_id": version.version_id,
        "stage": version.stage,
        "parent_version_id": version.parent_version_id,
        "row_count": version.row_count,
        "counts": version.counts,
        "config": version.config,
        "manifest_path": version.manifest_path,
        "manifest_bytes": version.manifest_bytes,
        "new_blob_bytes": version.new_blob_bytes,
        "created_at": version.created_at.isoformat(),
    }


def _ingest(args: argparse.Namespace) -> dict[str, Any]:
    settings = get_settings()
    result = run_ingest(
        source=Path(args.source),
        data_dir=settings.data_dir,
        config=IngestConfig(min_size=args.min_size, label_from=args.label_from),
        derive=derive_version_identity,
        sink=LogSink(),
    )
    with Session(get_engine()) as session, session.begin():
        dataset = registry.ensure_dataset(
            session, slug=args.dataset, modality="image", source_uri=str(args.source)
        )
        version, created = registry.register_version(
            session, dataset=dataset, record=result.record, new_blob_bytes=result.new_blob_bytes
        )
        return {**_version_json(version), "created": created, "seconds": result.seconds}


def _versions(args: argparse.Namespace) -> list[dict[str, Any]]:
    with Session(get_engine()) as session:
        return [_version_json(v) for v in registry.list_versions(session, args.dataset)]


def _lineage(args: argparse.Namespace) -> list[dict[str, Any]]:
    with Session(get_engine()) as session:
        return [_version_json(v) for v in registry.lineage(session, args.version_id)]


def _events_backfill(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Store spooled events PostgreSQL is missing (ADR-0005, MON-1.4)."""
    data_dir = get_settings().data_dir
    if args.all:
        jobs_dir = data_dir / "jobs"
        job_ids = (
            sorted(p.name for p in jobs_dir.iterdir() if p.is_dir()) if jobs_dir.is_dir() else []
        )
    elif args.job:
        job_ids = list(args.job)
    else:
        raise ValidationFailed("Name a job with --job, or pass --all.")
    results: list[dict[str, Any]] = []
    for job_id in job_ids:
        with Session(get_engine()) as session, session.begin():
            done = backfill_job(session, data_dir, job_id)
        results.append(
            {
                "job_id": job_id,
                "read": done.read,
                "inserted": done.inserted,
                "skipped": done.skipped,
            }
        )
    return results


def _models_list(_args: argparse.Namespace) -> list[dict[str, Any]]:
    models_dir = get_settings().data_dir / "models"
    rows: list[dict[str, Any]] = []
    for model in catalog.all_models(models_dir).values():
        try:
            folder: str | None = str(catalog.local_path(models_dir, model.name))
        except StratalError:
            folder = None
        rows.append(
            {
                "name": model.name,
                "repo_id": model.repo_id,
                "revision": model.revision,
                "role": model.role,
                "source_kind": model.source_kind,
                "licence": model.licence,
                "size_mb": round(model.total_bytes / 1e6),
                "pulled": folder,
            }
        )
    return rows


def _models_propose(args: argparse.Namespace) -> dict[str, Any]:
    from stratal.pretrained.propose import propose_hf_model, register_external_model

    proposal = propose_hf_model(args.repo, revision=args.revision, role=args.role, name=args.name)
    registered = False
    if args.approve:
        with Session(get_engine()) as session, session.begin():
            register_external_model(session, get_settings().data_dir, proposal)
        registered = True
    return {**proposal.view(), "registered": registered}


def _models_import_local(args: argparse.Namespace) -> dict[str, Any]:
    from stratal.pretrained.local_import import import_local_folder, scan_local_folder

    target = Path(args.path).resolve()
    root = target.parent
    rel = target.name
    if not args.approve:
        return scan_local_folder(
            root, rel, name=args.name, role=args.role, licence=args.licence
        ).view()
    with Session(get_engine()) as session, session.begin():
        model, proposal = import_local_folder(
            session,
            get_settings().data_dir,
            root,
            rel,
            name=args.name,
            role=args.role,
            licence=args.licence,
        )
    return {**proposal.view(), "registered": True, "imported_name": model.name}


def _registry_backfill(args: argparse.Namespace) -> list[dict[str, Any]]:
    try:
        from stratal.train.backfill import backfill
    except ImportError as exc:
        raise StratalError(
            f"The registry backfill needs PyTorch, which this image lacks ({exc}).",
            suggested_action="docker compose run --rm worker-cpu python -m stratal.cli "
            "registry backfill",
        ) from None
    return backfill(get_engine(), get_settings().data_dir, dry_run=args.dry_run)


def _models_pull(args: argparse.Namespace) -> list[dict[str, Any]]:
    models_dir = get_settings().data_dir / "models"
    available = catalog.all_models(models_dir)
    names: list[str] = list(available) if args.all else list(args.names)
    if not names:
        raise ValidationFailed("Name at least one model, or pass --all.")
    models = [
        catalog.get_model(name, models_dir=models_dir) for name in names
    ]  # refuse before downloading anything
    results: list[dict[str, Any]] = []
    for model in models:
        result = pull(model, models_dir, progress=lambda message: print(message, file=sys.stderr))
        results.append(
            {
                "name": result.name,
                "folder": str(result.folder),
                "files_downloaded": result.files_downloaded,
                "files_present": result.files_present,
                "downloaded_mb": round(result.downloaded_bytes / 1e6),
            }
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stratal")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="ingest a folder as a raw dataset version")
    ingest.add_argument("--dataset", required=True)
    ingest.add_argument("--source", required=True)
    ingest.add_argument("--min-size", type=int, default=IngestConfig().min_size)
    ingest.add_argument(
        "--label-from",
        choices=["folder"],
        default=None,
        help="take each image's class label from its first folder (DATA-5.2)",
    )
    ingest.set_defaults(run=_ingest)

    versions = commands.add_parser("versions", help="list a dataset's versions, newest first")
    versions.add_argument("--dataset", required=True)
    versions.set_defaults(run=_versions)

    lineage = commands.add_parser("lineage", help="show a version's ancestry back to raw")
    lineage.add_argument("version_id")
    lineage.set_defaults(run=_lineage)

    events = commands.add_parser("events", help="job events (MON-1.4)")
    event_commands = events.add_subparsers(dest="events_command", required=True)
    backfilling = event_commands.add_parser(
        "backfill", help="store spooled events the database is missing"
    )
    backfilling.add_argument("--job", action="append", help="a job ID; repeat for several")
    backfilling.add_argument("--all", action="store_true", help="every job with a folder")
    backfilling.set_defaults(run=_events_backfill)

    models = commands.add_parser("models", help="the pretrained-model allow-list (NFR-8)")
    model_commands = models.add_subparsers(dest="models_command", required=True)
    listing = model_commands.add_parser("list", help="allowed models and whether each is pulled")
    listing.set_defaults(run=_models_list)
    pulling = model_commands.add_parser("pull", help="download and verify allowed models")
    pulling.add_argument("names", nargs="*")
    pulling.add_argument("--all", action="store_true")
    pulling.set_defaults(run=_models_pull)
    proposing = model_commands.add_parser(
        "propose", help="inspect a Hugging Face repo's metadata only and build a candidate entry"
    )
    proposing.add_argument(
        "repo", help="Hugging Face repo_id, e.g. distilbert/distilbert-base-uncased"
    )
    proposing.add_argument("--revision", default=None)
    proposing.add_argument("--role", default=None)
    proposing.add_argument("--name", default=None)
    proposing.add_argument("--approve", action="store_true")
    proposing.set_defaults(run=_models_propose)
    importing = model_commands.add_parser(
        "import-local", help="scan or import a local PC model folder (safetensors or GGUF)"
    )
    importing.add_argument("path", help="local folder or GGUF file path")
    importing.add_argument("--name", default=None)
    importing.add_argument("--role", default=None)
    importing.add_argument("--licence", default=None)
    importing.add_argument("--approve", action="store_true")
    importing.set_defaults(run=_models_import_local)

    registry_cmd = commands.add_parser("registry", help="the model registry (ADR-0015)")
    registry_commands = registry_cmd.add_subparsers(dest="registry_command", required=True)
    registry_backfill = registry_commands.add_parser(
        "backfill",
        help="register training runs finished before the registry (needs PyTorch: run it "
        "in worker-cpu or worker-gpu)",
    )
    registry_backfill.add_argument("--dry-run", action="store_true")
    registry_backfill.set_defaults(run=_registry_backfill)

    args = parser.parse_args(argv)
    configure_logging(get_settings().log_level, sys.stderr)
    try:
        output: Any = args.run(args)
    except StratalError as exc:
        problem = {"code": exc.code, "detail": exc.detail, "suggested_action": exc.suggested_action}
        print(json.dumps({"error": problem}, indent=2))
        return 1
    except NotImplementedError as exc:
        print(json.dumps({"error": {"code": "not_implemented", "detail": str(exc)}}, indent=2))
        return 2
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
