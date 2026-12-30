"""Run non-DB unit/meta tests in parallel shards on container-local disk.

Used by ``scripts/check.ps1`` to split ``tests/unit`` + ``tests/meta`` (or any
list of test files/directories) across parallel pytest processes so CPU-bound
pure tests finish in seconds instead of running serially.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _expand_targets(targets: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in targets:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(p.rglob("test_*.py")))
        elif p.is_file():
            files.append(p)
    return sorted(dict.fromkeys(files))


def _balance(files: list[Path], workers: int) -> list[list[Path]]:
    ordered = sorted(files, key=lambda p: (p.stat().st_size, p.name), reverse=True)
    n = max(1, min(workers, len(ordered)))
    shards: list[list[Path]] = [[] for _ in range(n)]
    loads = [0] * n
    for path in ordered:
        lightest = min(range(n), key=lambda i: (loads[i], len(shards[i])))
        shards[lightest].append(path)
        loads[lightest] += max(1, path.stat().st_size)
    return [sorted(s) for s in shards if s]


def _summary_line(log_text: str) -> str:
    for line in reversed(log_text.splitlines()):
        stripped = line.strip()
        if stripped and (
            "passed" in stripped
            or "failed" in stripped
            or "error" in stripped
            or "no tests" in stripped
        ):
            return stripped
    return "(no summary line)"


def _normalize_exit_code(code: int) -> int:
    """Convert negative signal exit codes (e.g. -9 SIGKILL) to positive POSIX codes."""
    return 128 + abs(code) if code < 0 else code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--env-workers", default="")
    parser.add_argument("--marker", default="")
    parser.add_argument("--config", default="pyproject.toml")
    parser.add_argument("targets", nargs="+")
    args = parser.parse_args()

    workers = args.workers
    if args.env_workers and os.environ.get(args.env_workers):
        workers = int(os.environ[args.env_workers])

    files = _expand_targets(args.targets)
    if not files:
        print(f"No test files found in {args.targets}", file=sys.stderr)
        return 1

    shards = _balance(files, workers)
    t0 = time.monotonic()
    print(f"Running {len(files)} test files across {len(shards)} shards...", flush=True)

    with tempfile.TemporaryDirectory(prefix="stratal-unit-shards-") as log_dir:
        procs: list[tuple[int, subprocess.Popen[str], Path, float]] = []
        for idx, shard in enumerate(shards):
            log_path = Path(log_dir) / f"shard-{idx}.log"
            log_file = log_path.open("w", encoding="utf-8")
            cmd = [sys.executable, "-m", "pytest", "-q", "-c", args.config]
            if args.marker:
                cmd.extend(["-m", args.marker])
            cmd.extend(str(p) for p in shard)
            proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True)
            log_file.close()
            procs.append((idx, proc, log_path, time.monotonic()))

        rc = 0
        failed_logs: list[tuple[int, str]] = []
        pending = list(procs)
        while pending:
            still: list[tuple[int, subprocess.Popen[str], Path, float]] = []
            for idx, proc, log_path, started in pending:
                raw_code = proc.poll()
                if raw_code is None:
                    still.append((idx, proc, log_path, started))
                    continue
                code = _normalize_exit_code(raw_code)
                elapsed = time.monotonic() - started
                text_out = log_path.read_text(encoding="utf-8", errors="replace")
                # Exit code 5 (no tests collected) is harmless when a shard only
                # holds files skipped by a marker filter.
                if code == 5 and args.marker:
                    print(f"[unit shard {idx}] 0 matched in {elapsed:.1f}s", flush=True)
                    continue
                status = "OK" if code == 0 else f"FAILED (exit {raw_code})"
                print(
                    f"[unit shard {idx}] {status} in {elapsed:.1f}s — {_summary_line(text_out)}",
                    flush=True,
                )
                if code != 0:
                    rc = max(rc, code)
                    failed_logs.append((idx, text_out))
            pending = still
            if pending:
                time.sleep(0.25)

        for idx, text_out in failed_logs:
            print(f"\n===== unit shard {idx} output =====", flush=True)
            sys.stdout.write(text_out)
            if not text_out.endswith("\n"):
                print("", flush=True)

    print(f"Sharded unit run finished in {time.monotonic() - t0:.1f}s.", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
