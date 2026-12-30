# Stratal: instructions for coding agents

Stratal is a local, end-to-end ML lifecycle platform for one laptop. It turns raw data into versioned datasets, trains and fine-tunes models, evaluates them, and serves them through a chat UI and an engineer dashboard. One developer (the "owner") builds it to learn, on a free-tier budget.

**When sources disagree:** `docs/SPEC.md` wins on requirements, then the ADRs, then this file. If code and docs disagree, stop and ask. While `CLAUDE.md` still exists, change shared rules in both files together. Keep this file under 24,000 bytes: Antigravity truncates longer rule files.

## 1. Project Overview & Architecture

**Status (2026-12-30):** phases 1 to 9 + M19b (milestones M0 to M19b) are merged and tagged (`phase-9b`). Next proposed milestones are M20 (adapters for every pretrained model type and external models) and M21 (remote compute), both needing owner kickoff approval before any code.

### Read first

| File | Use it for |
|---|---|
| `docs/MILESTONES.md` | Where the project is; the current milestone's checklist |
| `docs/SPEC.md` | Requirements and their IDs: the source of truth |
| `docs/ARCHITECTURE.md`, `docs/DATA_MODEL.md`, `docs/API.md` | How it is built; invariants INV-01 to INV-16 are in DATA_MODEL §8 |
| `docs/decisions/` (ADR-0001 to ADR-0033) | Why. ADR addenda and "As built" sections matter as much as the body |
| `docs/ERRORS.md` | Every bug found (`E-nnn`): cause, fix, guard test. Search it before debugging |
| `docs/DESIGN-SYSTEM.md`, `docs/SCREENS.md`, `docs/design/APPROVALS.md` | UI tokens, screen inventory, approval log |

### Stack

- **Backend:** Python 3.12, FastAPI, SQLAlchemy 2 with Alembic, PostgreSQL 17, Redis 8, Celery, Pydantic v2, structlog, PyArrow. Locked with `uv`.
- **ML:** PyTorch, transformers, diffusers, PEFT, bitsandbytes, scikit-learn with skops, Optuna, FAISS, LangGraph, Ollama.
- **Frontend:** React 19, TypeScript, Vite, Tailwind 4, Radix, TanStack Query, React Flow, ECharts, Vitest.

### Services (`compose.yaml`)

| Service | Role | Memory limit |
|---|---|---|
| `postgres`, `redis` | System of record; broker, event stream, flags | 512, 156 MiB |
| `api` | HTTP and SSE on `127.0.0.1:8000`. Never imports PyTorch or loads a model | 400 MiB |
| `worker-cpu` | CPU stages, classical ML, CPU training (2 at a time) | 1,900 MiB |
| `worker-gpu` (profile `gpu`) | GPU stages, one at a time | 2,400 MiB |
| `inference` (profile `gpu`) | Long-lived; holds at most one model; router, RAG, image search, *Fast* translation | 1,800 MiB |
| `ollama` (profile `gpu`) | The LLM, on an internal network with no gateway | 1,000 MiB |
| `monitor` | Event collector, resource sampler, watchdog | 256 MiB |
| `beat` | Scheduled maintenance; `.\imports` pickup | 200 MiB |
| `frontend` | Vite dev server on `127.0.0.1:5173`, proxies `/api` | 400 MiB |
| `dev`, `frontend-tools` (profile `dev`) | On-demand checks and tests | 2,500, 1,536 MiB |

The long-running services' limits sum to 9,024 MiB and are a requirement (NFR-2, ADR-0007). To give one more, take it from another, with the owner's OK.

### Directories and entry points

| Path | Contents |
|---|---|
| `src/stratal/api/` | FastAPI app (`python -m stratal.api`), one router module per area |
| `src/stratal/runtime/` | Celery app, supervisor, child process, state machine, GPU lease. `stages.py` registers every stage with its queue, config and runner |
| `src/stratal/core/`, `db/`, `storage/` | Settings, typed errors, logging; models; blob store, manifests, derivation cache |
| `src/stratal/data/`, `label/`, `eval/` | Ingest to split; captioning and CLIP; reports and metrics |
| `src/stratal/train/`, `build/`, `ml/`, `hpo/`, `image/`, `translate/`, `bundles/` | Networks and QLoRA; model builder; classical ML; studies; SD 1.5; translation; Colab bundles |
| `src/stratal/inference/`, `registry/`, `pretrained/`, `purge/`, `mon/` | Serving (`python -m stratal.inference`); model registry; model allow-list (`catalog.py`); deletion; monitoring (`python -m stratal.mon`) |
| `src/stratal/testing/` | Fakes, harness and test hooks, shipped so tests run in every image |
| `src/stratal/cli/` | `python -m stratal.cli` |
| `migrations/versions/` | Alembic migrations |
| `frontend/src/` | `router.tsx`, `screens/`, `components/`, `shell/`, `api/` (`schema.d.ts` is generated), `styles/tokens.css` |
| `tests/` | `unit`, `integration`, `gpu`, `acceptance`, `meta` |
| `scripts/`, `host/`, `docker/` | Checks, dataset builders, spikes; Windows keep-awake script; Dockerfiles |

### Data flow

1. `POST /api/v1/jobs` writes a job and its stages to Postgres and queues the first stage in Redis.
2. A Celery task acts as **supervisor** only. It claims the stage and spawns a **child process** that does the work. Process exit is what frees VRAM and RAM.
3. Each stage reads one dataset version and commits a new one: an immutable Parquet manifest plus content-addressed blobs. The version ID comes from content and config. Image pipeline: `ingest → clean → preprocess → label → filter → (refine) → split → evaluate`; other dataset types have their own order (ARCHITECTURE §3).
4. Stages are memoized by (stage, parent version, config hash). Expensive per-item results are cached in `derivations`.
5. Stage code emits events through its job context: local file, then Redis stream, then `monitor` writes Postgres, then SSE to the browser. Emitting never blocks or fails a job.
6. Trained weights go to the registry as safetensors. Adapters store only their own weights and name their base.
7. Chat goes `api → inference → model or Ollama`. NLLB translation and image generation are short GPU jobs.

Domain code in `data/`, `label/` and `eval/` must not import Celery, Redis or FastAPI.

## 2. Commands & Environment

### Environment facts

- Windows 11, PowerShell, repository at `D:\Stratal`. Docker Desktop on WSL2.
- RTX 4050 with 6 GB, about 15 GB RAM. WSL is capped at 10 GB, containers together under 9 GB, any job under 5.5 GB VRAM.
- **Python and Node run only in containers.** The host's Python is not the project's.
- Live data is in Docker volumes (`stratal_stratal-data` is the real data volume), never in the repository.
- Source folders go in `.\sources` and appear as `/sources/<name>`. Remote LoRA results go in `.\imports`.

### Run

| Purpose | Command |
|---|---|
| First build | `docker build --target base -t stratal-base -f docker/Dockerfile .`, then `docker compose --profile dev --profile gpu build` |
| Start (CPU services) | `docker compose up -d` |
| Start everything | `docker compose --profile gpu up -d` |
| Stop | `docker compose down` (never add `-v`: it deletes the data volumes) |
| Health, UI | `http://127.0.0.1:8000/api/v1/health`, `http://127.0.0.1:5173` |
| Logs | `docker compose logs -f api` |
| Keep Windows awake during jobs or tests | `.\host\stratal-host.ps1` |
| Pull allowed pretrained models (ask first) | `docker compose run --rm dev python -m stratal.cli models pull --all` |
| CLI | `docker compose run --rm dev python -m stratal.cli ingest --dataset NAME --source PATH` (also `versions`, `lineage`, `events backfill`, `models list`) |

### Check and test

| Purpose | Command |
|---|---|
| All gates | `.\scripts\check.ps1` |
| Without integration tests | `.\scripts\check.ps1 -Fast` |
| With GPU tests (the milestone gate; took 59 min on 2026-12-30 after sharding, down from 2 h 39 min) | `.\scripts\check.ps1 -Gpu` |
| With timing benchmarks (quiet machine) | `.\scripts\check.ps1 -Bench` |
| Format, lint, types | `docker compose run --rm --no-deps dev ruff format .`, `… dev ruff check .`, `… dev pyright` |
| Unit and meta tests | `docker compose run --rm --no-deps dev pytest -q` |
| One test file | `docker compose run --rm --no-deps dev pytest -q tests/unit/test_NAME.py` |
| Integration | `docker compose run --rm dev pytest -q -m "integration and not benchmark"` |
| Integration, scikit-learn | `docker compose run --rm -v ./src:/app/src:ro -v ./tests:/app/tests:ro -v ./migrations:/app/migrations:ro worker-cpu pytest -q -m "ml and integration" tests/integration` |
| PyTorch | `docker compose run --rm -v ./src:/app/src:ro -v ./migrations:/app/migrations:ro worker-gpu pytest -q -m torch tests/integration tests/unit` |
| GPU | `docker compose run --rm --no-deps worker-gpu pytest -q -m gpu tests/gpu` |
| Frontend | `docker compose run --rm --no-deps frontend-tools sh -c "npm run typecheck && npm run lint && npm test && npm run build"` |
| Acceptance (live stack, quiet machine, ask first) | `docker compose run --rm dev pytest -q -s -m acceptance tests/acceptance/FILE.py` |

The `ml` unit-test command names its files one by one: copy it from `scripts/check.ps1`. Tests whose library is missing from an image are skipped there and run in the image that has it, so a green `dev` run alone does not cover PyTorch or scikit-learn code.

### Change things

| Purpose | Command |
|---|---|
| Migration after editing `src/stratal/db/models.py` | `docker compose run --rm dev alembic revision --autogenerate -m "what changed"`, read the file, then `docker compose run --rm dev alembic upgrade head` |
| Re-lock after editing `pyproject.toml` | `docker run --rm -v "D:\Stratal:/app" -w /app stratal-base uv lock`, then rebuild the images |
| Deploy backend changes to the running stack | `docker compose --profile gpu build api worker-cpu worker-gpu`, then `docker compose --profile gpu up -d` |
| API types after an endpoint change | `docker compose build api; docker compose up -d api; docker compose run --rm frontend-tools npm run api:types` |
| Add an npm package (ask first) | `docker compose run --rm frontend-tools npm install --save-exact NAME` |

### Environment variables (names only)

- **Core:** `STRATAL_DATABASE_URL`, `STRATAL_REDIS_URL`, `STRATAL_DATA_DIR`. `compose.yaml` sets them; local development needs no secrets.
- **Optional host paths:** `STRATAL_SOURCES_DIR`, `STRATAL_IMPORTS_DIR`.
- **Tuning:** any field of `src/stratal/core/settings.py`, prefixed `STRATAL_`.
- **Frontend:** `STRATAL_API_URL`.
- **Offline guards, never relax:** `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `LANGSMITH_TRACING`, `LANGCHAIN_TRACING_V2`, `OLLAMA_NO_CLOUD`.
- **Tests only:** `STRATAL_ACCEPTANCE_*`, `STRATAL_TEST_*`, `STRATAL_EXTRA_STAGES`, `STRATAL_UNIT_WORKERS`, `STRATAL_INTEGRATION_WORKERS`, `STRATAL_ML_INTEGRATION_WORKERS`, `STRATAL_TORCH_UNIT_WORKERS`, `STRATAL_TORCH_INTEGRATION_WORKERS`.

## 3. Codebase Quirks & Gotchas

### Stale code in containers

- Only `dev` bind-mounts the whole repository. `api`, `monitor`, `beat`, `worker-cpu`, `worker-gpu` and `inference` run the source **baked into their images**. Editing `src/` changes nothing there until you rebuild and `up -d`.
- The GPU test step also uses the baked source. Rebuild `worker-gpu` before trusting `-Gpu` results.
- Rebuilding `worker-gpu` may download about 3 GB again if the build cache is gone. Ask first.
- From Git Bash, `-v ./src:/app/src` is silently rewritten, so tests run old code and folders such as `src;D` appear in the repo root. Use PowerShell, or set `MSYS_NO_PATHCONV=1`.
- `frontend` hot-reloads the working tree. A branch switch or merge can leave open tabs blank: tell the owner to reload.

### Tests

- **Never run two unsharded database-backed suites at once.** By default they share `stratal_test` and Redis DB 15. `scripts/check.ps1` runs integration suites in parallel shards via `scripts/run_sharded_integration.py` (`STRATAL_TEST_SHARD=0..7` → `stratal_test_<k>`, Redis `15 - k`, separate temp `STRATAL_DATA_DIR`, pre-migrated serially) and copies Python code/tests to Linux `/tmp/work` inside containers to avoid Windows bind-mount import overhead. Steps run with `--no-deps` may run side by side (`check.ps1` runs `dev`, `ml (unit)`, and `frontend` concurrently in Phase 1, and `integration (ml)` alongside `torch (unit)` in Phase 2). `torch (integration)` splits across 3 separate `worker-gpu` containers (shard 0 runs all CUDA/pretrained files serially with exclusive GPU access; shards 1–2 run CPU-only files with `CUDA_VISIBLE_DEVICES=""` so each container keeps its 2,400 MiB memory limit and never contends on VRAM).
- `bus` in `tests/integration/conftest.py` clears per-test data subdirectories (`manifests/`, `blobs/`, `jobs/`, `registry/`, etc.) between tests while keeping `models/` (E-045).
- Do not edit `src/` while a suite that mounts it is running.
- `pytest` deselects `integration`, `gpu` and `acceptance` by default; pass `-m` to select them.
- `tests/meta/test_NFR_9_traceability.py` parses SPEC and MILESTONES. Keep their line formats, and update its requirement count when the owner approves new requirements.
- Production images differ from `dev`: a package present only through a test tool once broke the real worker (E-006). Check on the running stack too.

### GPU and memory

- **Exceeding VRAM does not fail under WSL2.** It spills into system memory, 30 to 100 times slower, and NVML does not show it. Every GPU process must set the 0.85 per-process memory cap so PyTorch raises a real out-of-memory error (E-005).
- One GPU job at a time, through the GPU lease. Do not load a model outside it.
- After a long Modern Standby, WSL can lose the GPU ("no adapters were found", E-012). The fix is stopping the containers, `wsl --shutdown`, and starting Docker Desktop again. Ask the owner first.
- `inference` keeps up to 350 MiB in swap after its first Florence-2 caption. This is known and accepted.
- `worker-gpu`'s cgroup memory figure includes page cache; judge it by anonymous memory (`peak_anon_mb`).
- Validation batches can need more memory than training: NLLB's vocabulary of 256,000 tokens caused an out-of-memory error (E-040).
- The heat guard pauses GPU jobs above a configurable temperature (`thermal_pause_c`, default 83 °C). Long GPU stages must handle a **pause** differently from a **cancel** (`raise_if_cancelled()`), and must keep finished work so they do not reheat at the same point forever (E-039).

### Large tables

- Never load a whole manifest or table in memory. 2-million-row tables have killed `api` several times (E-024 to E-028). Stream in batches.
- Open streamed Parquet with `pre_buffer=False`; PyArrow's default holds most of the file in memory.
- After fixing one large-table path, search for the same pattern everywhere.

### Concurrency and data

- Lock the `jobs` row before `job_stages`, or the collector and supervisor deadlock (E-009).
- Never take one database connection per lock in a loop; the pool holds 15 (E-030).
- Identical work gives identical version IDs, so registering a version must tolerate a concurrent insert (E-011).
- Nothing machine-specific, such as absolute paths, may enter a manifest: it changes the version ID (E-010).
- `clip_score` derivations are keyed by image–caption pair, not file hash. The purge sweep must not treat them as orphans (E-029).
- Bump a unit's `ALGORITHM_VERSION` when its results change, or old versions and cached results are reused.
- A new pretrained-model role must be added to the `USES`, `STOPS` and `ROLE_STAGES` tables as well as the allow-list (E-034).
- Streaming answers must close their generator when the client disconnects, or the LLM slot stays taken (E-019).
- Retention is set to keep 0 intermediate versions, so a new run in a lineage can delete an earlier adapter unless it is pinned.

### Machine and dependencies

- Norton Antivirus inspects HTTPS. Containers trust its root through `docker/certs/` (git-ignored). **Never disable certificate verification.**
- Windows folders are about 75 times slower than Docker volumes from Linux.
- The `gpu` and `ml-cpu` extras conflict (CUDA and CPU PyTorch) and cannot be installed together.
- Dependencies are held to releases at least two weeks old, with reasons in `pyproject.toml`. Do not lift a pin casually.
- ECharts is excluded from Vite's pre-bundling because it does not fit in 400 MiB. Charts load lazily through `ChartSlot.tsx`.
- Scripts run with the host's Python write CRLF by default. The repository is LF only.
- If port 8000 is taken, another of the owner's projects may be using it. Ask before stopping it.

### Known open issues (mention, do not fix unasked)

- The split stage nearly fills `worker-cpu` on a 2-million-row table (E-027, the owner's unit; a strict expected failure guards it).
- A CUDA call hung after an NVIDIA driver error; the cause is unknown (E-036).
- A classical run that runs out of memory gets advice meant for networks, and has no memory check before it starts.
- A cancelled QLoRA run keeps about 1.3 GB until its process exits.
- The RAG abstention threshold is not set; it is the owner's to choose.

## 4. Coding Conventions & Preferences

### Who writes what

- By default the owner writes the core logic, marked 👤 in SPEC and MILESTONES: dedupe, versioning, splits, batching and VRAM handling, scoring, evaluation statistics, from-scratch layers.
- For each such unit, first deliver a typed stub that raises `NotImplementedError` with its contract in the docstring, strict expected-failure tests named by requirement ID, and a fake where other code needs one. Then ask who writes it.
- The owner has often handed units over. Each handover covers only that unit and is recorded in ADR-0012. Do not assume the next one.
- When reviewing the owner's code, point out and explain problems; do not rewrite it.
- Explain the reasoning in plain language. The owner is learning.

### Requirements, tests and docs

- Every change names a requirement ID. Commits: `feat(DATA-2.2): pHash near-dup removal`. Tests: `test_DATA_2_2_near_duplicates`; bugs: `test_E040_*`, `test_BUG4_*`. Vitest names follow the same pattern. Acceptance criteria are `<ID>.AC<n>`.
- A requirement is done only with a passing `test_<ID>_*` test.
- A schema, interface or architecture change updates its doc in the same change. An architectural change needs an accepted ADR or addendum **first**.
- Record each non-trivial decision in `docs/DECISIONS.md` (What / How / Why) and each bug in `docs/ERRORS.md`.
- After a milestone, tick MILESTONES and update the affected docs and the owner's local notes in `docs/learning/` (`Decisions.md`, `sys-design.md`).

### Code style

- Python: Pyright strict, Ruff, 100 columns, typed everywhere. Comments give the reason and the requirement or ADR.
- Raise a `StratalError` subclass with a stable `code`. Clients get RFC 9457 problem details. Add codes; never rename one. WARN and ERROR events need a `reason` and a `suggested_action`.
- Configuration is Pydantic models with validated ranges; they also generate the UI's forms.
- Keep domain logic in small, pure functions, with I/O around them.
- Integration tests use the real Postgres and Redis.
- Frontend: strict type-checked ESLint; colours, spacing and type only from the design tokens.

### UI work: design before code

No screen or component is built until its design is approved. Full rules: SPEC §9.2 to §9.6.

1. **G0** design system, **G1** screen inventory and flows (`docs/SCREENS.md`), **G2** mockup per screen, **G3** built screen compared with the mockup.
2. After each artifact, stop and ask: "Screen <ID> ready for review: <path>. Approve, or list changes?"
3. Only an explicit "approved" passes. Silence or partial feedback does not.
4. Mockups are versioned in `docs/design/screens/<ID>_vN.html`; approvals are logged in `docs/design/APPROVALS.md`.
5. Every screen has empty, loading, error and populated states, in dark and light themes, meets WCAG 2.1 AA and works by keyboard. Status is never shown by colour alone.
6. In a G3 report, list every difference and state only what you actually checked, viewing screens at full size.

### Git

- `main` holds finished milestones only. Work on a milestone branch, such as `m15-translation-chat`, with conventional commits.
- Merge into `main` (with `--no-ff`) only after the full gate passes and the owner explicitly says so. Then push only `main` and milestone tags. Other branches stay local.
- Stage files **by name** after checking `git status`. Several agent sessions may share this checkout, so leave files you did not create alone.

### Ask the owner first

- Any download (say what, from where, how large), or anything needing an account, email, key or licence.
- Any requirement change or departure from an approved design.
- Deleting data that is not a temporary file from the current task. Dataset and model deletion in Stratal is permanent.
- System settings. `.wslconfig` and Docker Desktop's settings are delegated: say what will change and back up the file first. For Windows power, NVIDIA, antivirus, firewall and security settings, give the steps and let the owner do them.
- `wsl --shutdown`, restarting Docker Desktop, and anything timed that needs a quiet machine.

### Strictly banned

- Silently changing a requirement, or marking one done without its test.
- Adding a dependency without naming the requirement that needs it.
- `pickle`, `joblib`, `torch.load` or any other unpickling, and `trust_remote_code`. Weights are safetensors; scikit-learn models use skops. A test scans for this.
- Fetching models at run time. Models come only from the allow-list, through `models pull`.
- Importing PyTorch or other ML libraries in `api`, `monitor` or `beat`.
- Modifying a committed manifest or version, or dropping manifest rows. Mark rows with a status and reason instead.
- Mocking the database in integration tests.
- Raw hex colours outside `frontend/src/styles/tokens.css`, or one-off spacing.
- Running Prettier on the frontend: it is not the project's formatter and rewrites whole files.
- `git add -A`, `git add .`, `git commit -a`, and force-push.
- Committing `docs/learning/`, `.env` files, certificates, datasets or model weights.
- Disabling TLS verification or the offline guards.
