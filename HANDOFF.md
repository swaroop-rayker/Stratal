# Handoff: Stratal, 2026-12-24

A snapshot for the next coding agent. Lasting rules, commands and traps are in [AGENTS.md](AGENTS.md); read that first. Delete or replace this file once M16 is under way.

## 1. Current goal

**No feature is in progress.** M15 (phase 5: translation and the full chat) is finished, merged and tagged. The next piece of work is **M16**: the free-form model builder, architecture templates and the model inspector (BUILD-2.1 to 2.10, REG-1.9, REG-1.10).

M16's requirements, scope and mockups are approved. Its **kickoff plan is not written**, and no M16 code exists. The owner must approve the plan before any code.

## 2. Current state

### Git

| Item | State |
|---|---|
| Branch | `main`, the only branch pushed. Milestone and `fix-*` branches exist locally only |
| Latest work | `1a5cca6` merges M15 (tag `phase-5`); `1d44c9b` adds the full `AGENTS.md`; this file's commit follows |
| Uncommitted changes to tracked files | None |
| Stashes, extra worktrees | None |
| Untracked, left so on purpose | `.claude/`; in `docs/drafts/`: `M15-finetuning-proposal-v1.md`, `M15-gate-2026-12-23/`, `M15-kickoff-plan-v1.md`, `M15-more-languages-proposal-v1.md`, `M15-part4-handoff.md`, `M16-scratch-transformers-proposal-v1.md` |

M16's approved proposal is tracked: `docs/drafts/architecture-templates-and-inspector-proposal-v1.md`. The untracked drafts exist only on this laptop, not in a clone.

### Completed and verified

- **Full local gate** on `cc1cbc1` (2026-12-24, 2 h 39 min): unit 977, ml 97, frontend 339, integration 352, integration (ml) 15, PyTorch 201, GPU 29, all passed. Since then only docs, the CI workflow and the test helper `src/stratal/testing/harness.py` (E-042) have changed; the PyTorch suite has not been run with that change.
- **Phase-5 acceptance** (2026-12-23): numbers in `README.md`, *Phase-5 acceptance*.
- **Running stack:** all ten services were up on 2026-12-24, on images built from the current source.

### Half-finished

Nothing in code.

## 3. Active decisions and trade-offs

### Decided for M16

Approved 2026-12-23 as T-A to T-I; see `docs/SCREENS.md` v12 and `docs/design/APPROVALS.md`.

- **Templates are built on the free-form builder,** not as a separate engine. A template opens as an ordinary graph.
- **One function per template gives both the diagram and the parameter count,** so they cannot disagree.
- **M16 trains only what Stratal already has an objective for:** classification, regression, ViT and encoder-only classification, and the encoder–decoder (EVAL-1.4's loop). Language models are M17, generative M18, detection and multimodal M19.
- **Over 100 M trainable parameters, or too big for the card:** can be built, saved and inspected, but not trained (BUILD-2.4).
- **The inspector reads headers and metadata only,** never weights, pickle or repository code (NFR-8).

### Ruled out: do not retry

| Idea | Why not |
|---|---|
| User-written Python layers in the builder | Code execution in the worker; needs its own security decision |
| Pre-bundling ECharts in Vite | Killed for memory in `frontend`'s 400 MiB; charts load lazily through `ChartSlot.tsx` |
| Loading NLLB in `inference` | Needs about 1.9 GB of host memory; it runs as a `translate` GPU job |
| Lowering `inference`'s memory with allocator or CUDA settings | Measured in spike S-17c: none helped; some swap is accepted |
| NLLB LoRA at batch 8 | Out of memory; the limit is 4 |

## 4. Known issues and blockers

**Blocker for M16:** the owner's approval of a kickoff plan, including who writes the owner units.

### GitHub CI was red on `main`

- Every CI run on `main` from M7 (2026-11-17) to 2026-12-24 failed. The last two logs (M14b, M15) were read, and each has one failing test: `tests/integration/test_M7_monitoring_overhead.py::test_NFR_11_monitoring_costs_under_2_percent_cpu_and_1_percent_runtime` (3.14 % CPU against a limit of 2 %). The M15 run passed the other 352.
- **Cause:** it is a timing benchmark for a quiet machine. `scripts/check.ps1` leaves it out with `-m "integration and not benchmark"`, but `.github/workflows/ci.yml` ran `-m integration`.
- **Status:** fixed on 2026-12-24 (E-041 in `docs/ERRORS.md`), and that run passed. The next one failed on two intermittent watchdog tests, a fault in the test harness's `Runner.collect`, fixed on 2026-12-25 (E-042). Check that the latest run passed.

### Failing or fragile

- **Expected failure:** `test_NFR_2_the_pipeline_keeps_headroom_on_a_2m_row_table` in `tests/acceptance/test_NFR_2_scale.py` (E-027). The split stage nearly fills `worker-cpu` on 2 million rows. It is the owner's unit.
- **E-012, open:** WSL can lose the GPU after a long standby. Ask before `wsl --shutdown`.
- **E-036, open:** a CUDA call hung after an NVIDIA driver error; cause unknown.
- A cancelled QLoRA run keeps about 1.3 GB until its process exits.
- A classical run that runs out of memory gets advice meant for networks, and has no memory check before it starts.

### Not verified

- NLLB LoRA's BLEU on IITB (its run, `job_0336`, was cancelled after the memory measurement).
- Colour contrast on the bundle job screens, M12c's toasts and error banners.

### Waiting on the owner

- The RAG abstention threshold, and the "dogs at night" image-search verdict (M12).
- Removing about 20 empty `*.tmp.py;D` folders, and `src;D`, `tests;D`, `migrations;D`, from the repo root.
- Retiring `CLAUDE.md`. Its long scale-test, COCO and acceptance commands should move to `README.md` first.
- Two outdated lines in `docs/ARCHITECTURE.md`: the header says "Built through M2", and §11 lists a `configs/` folder that does not exist.

## 5. Ordered next steps

### Before M16

- [ ] **Confirm CI is green** after the E-041 and E-042 fixes.
      *Verify:* `gh run list --workflow ci --limit 1` shows success.

### M16 kickoff (no code)

- [ ] **Read:** SPEC BUILD-2.1 to 2.10 and REG-1.9, 1.10; the proposal above; `docs/SCREENS.md` v12; ADR-0017; and the two mockups `docs/design/screens/SCR-08freeform_v1.html` and `SCR-08templates_v1.html`.
- [ ] **Write `docs/drafts/M16-kickoff-plan-v1.md`:** parts, numbered decisions with a recommendation each, owner units, spikes, risks, downloads. Suggested order: graph engine, layer library, blocks and losses, templates, inspector.
      Ask who writes the proposed owner units: RoPE, grouped-query attention, RMSNorm, SwiGLU, adaLN-Zero, the MoE router.
      *Verify:* the owner explicitly approves it.
- [ ] **Create the milestone branch** from `main` (for example `m16-model-builder`) and write the approved plan into `docs/MILESTONES.md`, with a checklist naming `test_<ID>_*` tests.
      *Verify:* `docker compose run --rm --no-deps dev pytest -q tests/meta`.
- [ ] **Propose ADR-0029** (template engine and graph spec) **and ADR-0030** (inspector) in `docs/decisions/`.
      *Verify:* the owner accepts both before any code that depends on them.
- [ ] **Run spike S-19:** VRAM, step time and host memory per template family. Report in `docs/spikes/`. It needs a quiet machine.

### M16 build, first part: the graph engine

What today's code assumes, and M16 must change:

| File | Today |
|---|---|
| `src/stratal/build/spec.py` | `GraphSpec.spec_version` is `Literal[1]`; one `input`, one `output`; edges are plain pairs with no ports; at most 200 nodes and 400 edges |
| `src/stratal/build/spec.py`, `input_order()` | Sorts a merge's inputs by node ID, so it cannot tell `q` from `kv` |
| `src/stratal/build/compile.py`, `GraphModule` | One input tensor, one linear head, one output |
| `src/stratal/build/layers.py`, `LAYER_TYPES` | 23 layer types |
| `src/stratal/build/templates.py`, `BUILTINS` | Six templates: three for images (MLP, small CNN, residual CNN), two for text (LSTM, Transformer), one tabular MLP |
| `src/stratal/api/builder.py` | `POST /model-specs/validate` takes the one-input form |
| `frontend/src/screens/build/` | `BuilderScreen.tsx`, `GraphCanvas.tsx`, `layers.ts` |

- [ ] **Write failing tests first:** `tests/unit/test_BUILD_2_5_*.py` for two inputs with two losses, named ports, and a refused cycle that names its edge.
- [ ] **Extend the spec and compiler.** Version 1 specs must keep their `structure_hash()`, or existing lineages and re-trains break.
      *Verify:* the new tests pass, and so do the existing `tests/unit/test_BUILD_1_spec.py`, `test_BUILD_1_parity.py` and `test_BUILD_1_8_scratch.py`. Those that need PyTorch run in `worker-gpu`.
- [ ] **Port the parameter formulas** from the script inside `SCR-08templates_v1.html` (from line 1376: `attnP`, `mlpP`, `decoderBuild`, `vitTower`, `resnetP` and others). That script matched twelve known models; the expected counts are below.
      *Verify:* `test_BUILD_2_1_*` compares each with `sum(p.numel())` of the compiled model.
- [ ] **Later parts** follow the approved plan. Each built screen needs its own G3 approval.

Expected parameter counts, from published figures or file headers:

| Model | Count | Model | Count |
|---|---:|---|---:|
| GPT-2 small | 124,439,808 | DCGAN (G + D) | 3,576,704 + 2,765,568 |
| Qwen3-1.7B | 1,720,574,976 | DiT-XL/2 (with fixed positions) | 675,129,632 |
| BERT-base | 109,482,240 | SD 1.5 UNet | 859,520,964 |
| EVAL-1.4's encoder–decoder | 23,364,096 | ResNet-18 | 11,689,512 |
| ViT-B/16 | 86,567,656 | ResNet-34 | 21,797,672 |
| Mixtral 8×7B | 46,702,792,704 | CLIP ViT-B/32 | 151,277,313 |

### To close M16

- [ ] Rebuild the images (ask first: `worker-gpu` may download about 3 GB), then run `.\scripts\check.ps1 -Gpu` in one go.
- [ ] Update the docs and the owner's notes in `docs/learning/`, then ask for the OK to merge. Never merge or push without it.
