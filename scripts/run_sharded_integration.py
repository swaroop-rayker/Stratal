"""Run database-backed integration tests in parallel isolated shards.

Each shard ``k`` gets its own PostgreSQL database (``stratal_test_<k>``), its
own Redis database (``15 - k``) and its own temporary ``STRATAL_DATA_DIR`` via
``tests/integration/conftest.py`` (``STRATAL_TEST_SHARD=<k>``). Shard databases
are created and migrated serially up front so Alembic never races across
workers.

Supports two execution modes:
- **In-container sharding** (default, used for ``integration`` and
  ``integration (ml)``): pre-migrates ``stratal_test_0..workers-1`` and spawns
  ``workers`` parallel pytest processes inside the current container.
- **Container-level torch slicing** (``--torch-slice gpu|cpu``): auto-classifies
  ``torch``-marked integration files into CUDA-using files (run exclusively in
  one container on the GPU) and CPU-only files (split across separate
  ``worker-gpu`` containers with ``CUDA_VISIBLE_DEVICES=""`` so each container
  keeps its own 2,400 MiB memory limit and never contends on VRAM).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from stratal.core.settings import get_settings
from stratal.db.engine import get_engine

# Files matching this regex touch real CUDA or pulled pretrained checkpoints
# under /data/models and must run exclusively on the single GPU container.
_GPU_TEST_PATTERN = re.compile(
    r'torch\.cuda|device["\']?\s*[:=]\s*["\']gpu|tiny_sd|sd-1\.5|qlora|nllb|opus-mt|/data/models'
)


def _normalize_exit_code(code: int) -> int:
    """Convert negative signal exit codes (e.g. -9 SIGKILL) to positive POSIX codes."""
    return 128 + abs(code) if code < 0 else code


def _is_gpu_test_file(path: Path) -> bool:
    return bool(_GPU_TEST_PATTERN.search(path.read_text(encoding="utf-8", errors="ignore")))


def _collect_by_file(tests_dir: Path, config_path: Path, marker: str) -> dict[Path, int]:
    """Collect matching test counts per file via ``pytest --collect-only``."""
    env = dict(os.environ)
    env["STRATAL_TEST_SHARD"] = "0"
    env["STRATAL_TEST_PREMIGRATED"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "--collect-only",
        "-q",
        "-c",
        str(config_path),
        "-m",
        marker,
        str(tests_dir),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(_normalize_exit_code(proc.returncode))

    counts: Counter[Path] = Counter()
    cwd = Path.cwd().resolve()
    tests_resolved = tests_dir.resolve()
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if "::" not in line:
            continue
        rel_str = line.split("::", 1)[0]
        candidate = (cwd / rel_str).resolve()
        if not candidate.is_file():
            candidate = (tests_resolved / Path(rel_str).name).resolve()
        if candidate.is_file():
            counts[candidate] += 1
    return dict(counts)


def _premigrate(num_shards: int, alembic_ini: Path) -> None:
    """Create and migrate ``stratal_test_0..num_shards-1`` serially."""
    get_settings.cache_clear()
    base_url = make_url(get_settings().database_url)
    admin = create_engine(base_url, isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            for idx in range(num_shards):
                db_name = f"stratal_test_{idx}"
                exists = conn.execute(
                    text("SELECT 1 FROM pg_database WHERE datname = :name"),
                    {"name": db_name},
                ).first()
                if exists is None:
                    conn.execute(text(f"CREATE DATABASE {db_name}"))
    finally:
        admin.dispose()

    prev_db_url = os.environ.get("STRATAL_DATABASE_URL")
    try:
        for idx in range(num_shards):
            db_name = f"stratal_test_{idx}"
            os.environ["STRATAL_DATABASE_URL"] = base_url.set(database=db_name).render_as_string(
                hide_password=False
            )
            get_settings.cache_clear()
            get_engine.cache_clear()
            command.upgrade(Config(str(alembic_ini)), "head")
            get_engine().dispose()
            get_engine.cache_clear()
    finally:
        if prev_db_url is None:
            os.environ.pop("STRATAL_DATABASE_URL", None)
        else:
            os.environ["STRATAL_DATABASE_URL"] = prev_db_url
        get_settings.cache_clear()
        get_engine.cache_clear()


def _balance_shards(file_counts: dict[Path, int], workers: int) -> list[list[Path]]:
    """Assign files to ``workers`` shards using greedy LPT by test count & size."""
    ordered = sorted(
        file_counts.items(),
        key=lambda item: (item[1], item[0].stat().st_size, item[0].name),
        reverse=True,
    )
    n = max(1, min(workers, len(ordered)))
    shards: list[list[Path]] = [[] for _ in range(n)]
    loads = [0] * n
    for path, count in ordered:
        lightest = min(range(n), key=lambda i: (loads[i], len(shards[i])))
        shards[lightest].append(path)
        loads[lightest] += max(1, count)
    return [sorted(shard) for shard in shards if shard]


def _summary_line(log_text: str) -> str:
    for line in reversed(log_text.splitlines()):
        stripped = line.strip()
        if stripped and ("passed" in stripped or "failed" in stripped or "error" in stripped):
            return stripped
    return "(no summary line)"


def _run_parallel_shards(shards: list[list[Path]], config_path: Path, marker: str) -> int:
    """Spawn all shards concurrently and print each shard's summary as it ends."""
    procs: list[tuple[int, subprocess.Popen[str], Path, float]] = []
    with tempfile.TemporaryDirectory(prefix="stratal-shards-") as log_dir:
        for idx, files in enumerate(shards):
            env = dict(os.environ)
            env["STRATAL_TEST_SHARD"] = str(idx)
            env["STRATAL_TEST_PREMIGRATED"] = "1"
            log_path = Path(log_dir) / f"shard-{idx}.log"
            log_file = log_path.open("w", encoding="utf-8")
            cmd = [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-c",
                str(config_path),
                "-m",
                marker,
                *[str(f) for f in files],
            ]
            proc = subprocess.Popen(
                cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT, text=True
            )
            log_file.close()
            procs.append((idx, proc, log_path, time.monotonic()))

        pending = list(procs)
        rc = 0
        failed_logs: list[tuple[int, str]] = []
        while pending:
            still_running: list[tuple[int, subprocess.Popen[str], Path, float]] = []
            for idx, proc, log_path, started in pending:
                raw_code = proc.poll()
                if raw_code is None:
                    still_running.append((idx, proc, log_path, started))
                    continue
                code = _normalize_exit_code(raw_code)
                elapsed = time.monotonic() - started
                text_out = log_path.read_text(encoding="utf-8", errors="replace")
                summary = _summary_line(text_out)
                status = "OK" if code == 0 else f"FAILED (exit {raw_code})"
                print(
                    f"[shard {idx}] {status} in {elapsed:.1f}s — {summary}",
                    flush=True,
                )
                if code != 0:
                    rc = max(rc, code)
                    failed_logs.append((idx, text_out))
            pending = still_running
            if pending:
                time.sleep(0.5)

        for idx, text_out in failed_logs:
            print(f"\n===== shard {idx} output =====", flush=True)
            sys.stdout.write(text_out)
            if not text_out.endswith("\n"):
                print("", flush=True)
        return rc


def _run_torch_slice(
    *,
    tests_dir: Path,
    config_path: Path,
    marker: str,
    torch_slice: str,
    slice_index: int,
    slice_total: int,
    shard_id: int,
) -> int:
    """Run one container-level slice (``gpu`` or ``cpu`` shard) of torch integration."""
    t0 = time.monotonic()
    file_counts = _collect_by_file(tests_dir, config_path, marker)
    if not file_counts:
        print(f"No tests collected for marker {marker!r} in {tests_dir}", file=sys.stderr)
        return 5

    if torch_slice == "gpu":
        selected = {p: c for p, c in file_counts.items() if _is_gpu_test_file(p)}
    else:
        selected = {p: c for p, c in file_counts.items() if not _is_gpu_test_file(p)}

    if not selected:
        print(f"No files matched torch slice {torch_slice!r}.", flush=True)
        return 0

    if slice_total > 1:
        buckets = _balance_shards(selected, slice_total)
        files = buckets[slice_index] if slice_index < len(buckets) else []
    else:
        files = sorted(selected)

    if not files:
        print(
            f"Slice {torch_slice} {slice_index + 1}/{slice_total} has 0 files; skipping.",
            flush=True,
        )
        return 0

    test_total = sum(selected[p] for p in files)
    print(
        f"[torch {torch_slice} slice {slice_index + 1}/{slice_total}, shard {shard_id}] "
        f"Running {test_total} tests across {len(files)} files...",
        flush=True,
    )
    env = dict(os.environ)
    env["STRATAL_TEST_SHARD"] = str(shard_id)
    env["STRATAL_TEST_PREMIGRATED"] = "1"
    if torch_slice == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-c",
        str(config_path),
        "-m",
        marker,
        *[str(f) for f in files],
    ]
    res = subprocess.run(cmd, env=env, check=False)
    code = _normalize_exit_code(res.returncode)
    print(
        f"[torch {torch_slice} slice {slice_index + 1}/{slice_total}, shard {shard_id}] "
        f"finished with exit {code} in {time.monotonic() - t0:.1f}s.",
        flush=True,
    )
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests-dir", default="tests/integration")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--env-workers", default="")
    parser.add_argument("--marker", default="integration and not benchmark")
    parser.add_argument("--config", default="pyproject.toml")
    parser.add_argument("--alembic-ini", default="alembic.ini")
    parser.add_argument("--serial", default="")
    parser.add_argument("--premigrate-only", type=int, default=0)
    parser.add_argument("--torch-slice", choices=("", "gpu", "cpu"), default="")
    parser.add_argument("--slice-index", type=int, default=0)
    parser.add_argument("--slice-total", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    args = parser.parse_args()

    alembic_ini = Path(args.alembic_ini)
    if args.premigrate_only > 0:
        _premigrate(args.premigrate_only, alembic_ini)
        print(f"Pre-migrated {args.premigrate_only} shard DB(s).", flush=True)
        return 0

    tests_dir = Path(args.tests_dir)
    config_path = Path(args.config)
    if args.torch_slice:
        return _run_torch_slice(
            tests_dir=tests_dir,
            config_path=config_path,
            marker=args.marker,
            torch_slice=args.torch_slice,
            slice_index=args.slice_index,
            slice_total=args.slice_total,
            shard_id=args.shard_id,
        )

    workers = args.workers
    if args.env_workers and os.environ.get(args.env_workers):
        workers = int(os.environ[args.env_workers])
    if not (1 <= workers <= 8):
        print(f"workers must be 1..8, got {workers}", file=sys.stderr)
        return 2

    serial_names = {s.strip() for s in args.serial.split(",") if s.strip()}

    t0 = time.monotonic()
    file_counts = _collect_by_file(tests_dir, config_path, args.marker)
    if not file_counts:
        print(f"No tests collected for marker {args.marker!r} in {tests_dir}", file=sys.stderr)
        return 5

    serial_files = sorted(p for p in file_counts if p.name in serial_names)
    parallel_counts = {p: c for p, c in file_counts.items() if p.name not in serial_names}
    shards = _balance_shards(parallel_counts, workers) if parallel_counts else []

    num_dbs = max(len(shards), 1)
    print(
        f"Collected {sum(file_counts.values())} tests across {len(file_counts)} files "
        f"({len(shards)} parallel shards, {len(serial_files)} serial files). "
        f"Pre-migrating {num_dbs} shard DB(s)...",
        flush=True,
    )
    _premigrate(num_dbs, alembic_ini)

    if shards:
        rc = _run_parallel_shards(shards, config_path, args.marker)
        if rc != 0:
            return rc

    if serial_files:
        print(
            f"Running {len(serial_files)} serial file(s): "
            f"{', '.join(p.name for p in serial_files)}",
            flush=True,
        )
        env = dict(os.environ)
        env["STRATAL_TEST_SHARD"] = "0"
        env["STRATAL_TEST_PREMIGRATED"] = "1"
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-c",
            str(config_path),
            "-m",
            args.marker,
            *[str(f) for f in serial_files],
        ]
        res = subprocess.run(cmd, env=env, check=False)
        code = _normalize_exit_code(res.returncode)
        if code != 0:
            return code

    print(f"Sharded integration finished in {time.monotonic() - t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
