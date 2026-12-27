"""Run torch-marked unit tests in parallel shards inside worker-gpu.

Used by scripts/check.ps1 so pure unit tests (no Postgres or Redis) run across
multiple processes on container-local disk instead of serially over a Windows
bind-mount.
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys


def main() -> int:
    tests_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/tests/unit"
    workers = int(os.environ.get("STRATAL_TORCH_UNIT_WORKERS", "4"))
    files = sorted(glob.glob(os.path.join(tests_dir, "test_*.py")))
    if not files:
        print(f"No unit test files found under {tests_dir}", file=sys.stderr)
        return 1

    shards = [files[i::workers] for i in range(workers)]
    procs = [
        subprocess.Popen(
            ["pytest", "-q", "-c", "/app/pyproject.toml", "-m", "torch", *shard],
        )
        for shard in shards
        if shard
    ]
    return max((p.wait() for p in procs), default=0)


if __name__ == "__main__":
    raise SystemExit(main())
