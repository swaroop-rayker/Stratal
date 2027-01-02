# Run every local quality gate inside the containers: format check, lint, strict
# type check, unit + meta tests, the frontend's checks, then integration tests
# against the real postgres and redis. Stops at the first failure.
#
#   .\scripts\check.ps1          # everything
#   .\scripts\check.ps1 -Fast    # skip integration tests
#   .\scripts\check.ps1 -Gpu     # also run the GPU-marked tests in the worker-gpu image
#   .\scripts\check.ps1 -Bench   # also run the timing benchmarks (NFR-11); needs a quiet machine
#
# Performance (docs/DECISIONS.md):
# - Independent --no-deps suites (dev format/lint/pyright/unit+meta, ml unit, frontend)
#   run concurrently in Phase 1; integration (ml) and torch (unit) run concurrently in Phase 2.
# - Python source and tests are copied onto container-local Linux disk (/tmp/work) before
#   running pytest so child processes avoid Windows->WSL2 bind-mount import overhead.
# - Database-backed integration suites run in parallel shards (STRATAL_TEST_SHARD=0..k-1)
#   with isolated Postgres databases (stratal_test_<k>), Redis DBs (15 - k) and temp data
#   folders; card-wide VRAM / GPU-lease files run serially at the end of torch (integration).

param([switch]$Fast, [switch]$Gpu, [switch]$Bench)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path $PSScriptRoot -Parent
Set-Location $RepoRoot
$GateStart = Get-Date

function Step($name, [scriptblock]$command) {
    $t0 = Get-Date
    Write-Host "== $name" -ForegroundColor Cyan
    & $command
    $secs = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $name (${secs}s)" -ForegroundColor Red
        exit 1
    }
    Write-Host "PASSED: $name (${secs}s)" -ForegroundColor Green
}

function Run-Parallel($steps) {
    $jobs = @()
    foreach ($s in $steps) {
        Write-Host "== [parallel] $($s.Name)" -ForegroundColor Cyan
        $job = Start-Job -ScriptBlock {
            param($root, $dockerArgs)
            Set-Location $root
            $out = & docker @dockerArgs 2>&1 | Out-String
            [pscustomobject]@{ ExitCode = $LASTEXITCODE; Output = $out }
        } -ArgumentList @($RepoRoot, $s.DockerArgs)
        $jobs += [pscustomobject]@{ Name = $s.Name; Job = $job; Started = (Get-Date) }
    }

    $failed = $false
    $remaining = [System.Collections.ArrayList]@($jobs)
    while ($remaining.Count -gt 0) {
        $done = Wait-Job -Job ($remaining | ForEach-Object { $_.Job }) -Any
        $entry = $remaining | Where-Object { $_.Job.Id -eq $done.Id } | Select-Object -First 1
        [void]$remaining.Remove($entry)
        $res = Receive-Job -Job $done
        Remove-Job -Job $done -Force
        $secs = [math]::Round(((Get-Date) - $entry.Started).TotalSeconds, 1)
        $code = if ($null -ne $res -and $null -ne $res.ExitCode) { [int]$res.ExitCode } else { 1 }
        if ($code -ne 0) {
            Write-Host "FAILED: $($entry.Name) (${secs}s)" -ForegroundColor Red
            if ($res.Output) { Write-Host $res.Output }
            $failed = $true
        } else {
            Write-Host "PASSED: $($entry.Name) (${secs}s)" -ForegroundColor Green
            if ($res.Output) { Write-Host $res.Output }
        }
    }
    if ($failed) { exit 1 }
}

# Phase 1 (--no-deps): format + lint + pyright + sharded unit/meta, ml unit, and frontend
# run concurrently; none of them touches Postgres, Redis or the GPU.
$devFastCmd = @(
    "ruff format --check . && ruff check . && NODE_OPTIONS=--max-old-space-size=1800 pyright",
    "mkdir -p /tmp/work/docs /tmp/work/frontend",
    "cp -r /app/src /app/tests /app/scripts /tmp/work/",
    "cp /app/compose.yaml /app/pyproject.toml /app/alembic.ini /tmp/work/",
    "cp /app/docs/SPEC.md /app/docs/MILESTONES.md /tmp/work/docs/",
    "cp -r /app/frontend/src /tmp/work/frontend/src",
    "cd /tmp/work && PYTHONPATH=/tmp/work/src python /tmp/work/scripts/run_sharded_unit.py --workers 4 --env-workers STRATAL_UNIT_WORKERS --config /tmp/work/pyproject.toml /tmp/work/tests/unit /tmp/work/tests/meta"
) -join " && "

# Tests that need scikit-learn, skops, Optuna or sacreBLEU (M10, marker ml) run in the CPU
# worker's image, copied onto Linux disk; files are named because worker-cpu has no httpx2.
$mlUnitCmd = @(
    "mkdir -p /tmp/work",
    "cp -r /mnt/src /tmp/work/src && cp -r /mnt/tests /tmp/work/tests && cp -r /mnt/scripts /tmp/work/scripts && cp /mnt/pyproject.toml /tmp/work/",
    "cd /tmp/work && PYTHONPATH=/tmp/work/src python /tmp/work/scripts/run_sharded_unit.py --workers 2 --marker 'ml and not integration' --config /tmp/work/pyproject.toml /tmp/work/tests/unit/test_ML_*.py /tmp/work/tests/unit/test_EVAL_1_2_*.py /tmp/work/tests/unit/test_DATA_7_3_*.py /tmp/work/tests/unit/test_LLM_3_1_test_set.py /tmp/work/tests/unit/test_TRANS_1_2_compare_translations.py"
) -join " && "

Run-Parallel @(
    @{
        Name = "format + lint + type check + unit + meta"
        DockerArgs = @("compose", "run", "--rm", "--no-deps", "dev", "sh", "-c", $devFastCmd)
    },
    @{
        Name = "ml (unit)"
        DockerArgs = @(
            "compose", "run", "--rm", "--no-deps",
            "-v", "./src:/mnt/src:ro",
            "-v", "./tests:/mnt/tests:ro",
            "-v", "./scripts:/mnt/scripts:ro",
            "-v", "./pyproject.toml:/mnt/pyproject.toml:ro",
            "worker-cpu", "sh", "-c", $mlUnitCmd
        )
    },
    @{
        Name = "frontend"
        DockerArgs = @(
            "compose", "run", "--rm", "--no-deps", "frontend-tools",
            "sh", "-c", "npm run typecheck && npm run lint && npm test && npm run build"
        )
    }
)

if (-not $Fast) {
    # Phase 2a: non-ML integration tests sharded across 4 isolated DB/Redis shards on Linux disk.
    $devIntCmd = @(
        "mkdir -p /tmp/work",
        "cp -r /app/src /app/tests /app/migrations /app/scripts /tmp/work/",
        "cp /app/pyproject.toml /app/alembic.ini /tmp/work/",
        "cd /tmp/work && PYTHONPATH=/tmp/work/src python /tmp/work/scripts/run_sharded_integration.py --workers 4 --env-workers STRATAL_INTEGRATION_WORKERS --marker 'integration and not benchmark' --tests-dir /tmp/work/tests/integration --config /tmp/work/pyproject.toml --alembic-ini /tmp/work/alembic.ini"
    ) -join " && "
    Step "integration (4 shards)" {
        docker compose run --rm dev sh -c $devIntCmd
    }

    # Phase 2b: integration (ml) uses Postgres/Redis on CPU; torch (unit) uses --no-deps with
    # no DB/Redis/GPU. Running them together hides torch (unit) behind integration (ml).
    $mlIntCmd = @(
        "mkdir -p /tmp/work",
        "cp -r /mnt/src /tmp/work/src && cp -r /mnt/tests /tmp/work/tests && cp -r /mnt/migrations /tmp/work/migrations && cp -r /mnt/scripts /tmp/work/scripts && cp /mnt/pyproject.toml /mnt/alembic.ini /tmp/work/",
        "cd /tmp/work && PYTHONPATH=/tmp/work/src python /tmp/work/scripts/run_sharded_integration.py --workers 2 --env-workers STRATAL_ML_INTEGRATION_WORKERS --marker 'ml and integration' --tests-dir /tmp/work/tests/integration --config /tmp/work/pyproject.toml --alembic-ini /tmp/work/alembic.ini"
    ) -join " && "
    $torchUnitCmd = "cp -r /mnt/src/. /app/src/ && cp -r /app/tests /tmp/tests && python /app/scripts/run_torch_unit.py /tmp/tests/unit"

    Run-Parallel @(
        @{
            Name = "integration (ml, 2 shards)"
            DockerArgs = @(
                "compose", "run", "--rm",
                "-v", "./src:/mnt/src:ro",
                "-v", "./tests:/mnt/tests:ro",
                "-v", "./migrations:/mnt/migrations:ro",
                "-v", "./scripts:/mnt/scripts:ro",
                "-v", "./pyproject.toml:/mnt/pyproject.toml:ro",
                "-v", "./alembic.ini:/mnt/alembic.ini:ro",
                "worker-cpu", "sh", "-c", $mlIntCmd
            )
        },
        @{
            Name = "torch (unit, 4 shards)"
            DockerArgs = @(
                "compose", "run", "--rm", "--no-deps",
                "-v", "./src:/mnt/src:ro",
                "worker-gpu", "sh", "-c", $torchUnitCmd
            )
        }
    )

    # Phase 2c: PyTorch integration tests split across 3 separate worker-gpu containers so
    # each container keeps its full 2,400 MiB memory limit (no in-container OOM):
    # - Shard 0 runs CUDA-touching files serially with exclusive access to the RTX 4050.
    # - Shards 1 and 2 run CPU-only torch files with CUDA_VISIBLE_DEVICES="" (0 VRAM).
    # Phase 2a already migrated stratal_test_0..3; run --premigrate-only 3 if needed.
    $torchPrep = "cp -r /mnt/src/. /app/src/ && cp -r /mnt/migrations/. /app/migrations/ && cp -r /app/tests /tmp/tests"
    $torchGpuCmd = "$torchPrep && python /app/scripts/run_sharded_integration.py --torch-slice gpu --shard-id 0 --marker torch --tests-dir /tmp/tests/integration --config /app/pyproject.toml"
    $torchCpu0Cmd = "$torchPrep && python /app/scripts/run_sharded_integration.py --torch-slice cpu --slice-index 0 --slice-total 2 --shard-id 1 --marker torch --tests-dir /tmp/tests/integration --config /app/pyproject.toml"
    $torchCpu1Cmd = "$torchPrep && python /app/scripts/run_sharded_integration.py --torch-slice cpu --slice-index 1 --slice-total 2 --shard-id 2 --marker torch --tests-dir /tmp/tests/integration --config /app/pyproject.toml"

    Run-Parallel @(
        @{
            Name = "torch (integration: GPU, shard 0)"
            DockerArgs = @(
                "compose", "run", "--rm",
                "-v", "./src:/mnt/src:ro",
                "-v", "./migrations:/mnt/migrations:ro",
                "worker-gpu", "sh", "-c", $torchGpuCmd
            )
        },
        @{
            Name = "torch (integration: CPU 1/2, shard 1)"
            DockerArgs = @(
                "compose", "run", "--rm",
                "-v", "./src:/mnt/src:ro",
                "-v", "./migrations:/mnt/migrations:ro",
                "worker-gpu", "sh", "-c", $torchCpu0Cmd
            )
        },
        @{
            Name = "torch (integration: CPU 2/2, shard 2)"
            DockerArgs = @(
                "compose", "run", "--rm",
                "-v", "./src:/mnt/src:ro",
                "-v", "./migrations:/mnt/migrations:ro",
                "worker-gpu", "sh", "-c", $torchCpu1Cmd
            )
        }
    )
}

if ($Gpu) {
    Step "gpu" { docker compose run --rm --no-deps worker-gpu pytest -q -m gpu tests/gpu }
}
if ($Bench) {
    Step "benchmark" { docker compose run --rm dev pytest -q -s -m benchmark }
}

$total = [math]::Round(((Get-Date) - $GateStart).TotalSeconds, 1)
Write-Host "All checks passed in ${total}s." -ForegroundColor Green
