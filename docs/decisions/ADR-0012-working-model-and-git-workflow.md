# ADR-0012 — Working model and git workflow

**Status:** Accepted, 2026-11-13 (kickoff decisions 1 and 3).

## Context

- §9.1 of the spec: the human owns core logic (dedupe, versioning, batching/VRAM handling, scoring, evaluation, from-scratch layers). The agent may write plumbing and must explain any code it writes on request.
- The owner is building this to learn as well as to ship.
- The engineering standards ask for conventional commits and one PR per milestone. There is no GitHub remote yet, and creating one needs an account, which the owner asked to be consulted about.

## Decision

### Who writes what

| The owner implements | The agent implements |
|---|---|
| Duplicate detection and grouping (DATA-2) | Ingestion I/O, blob store, manifest reading and writing |
| Version-ID derivation (DATA-3.2) | Database models and migrations |
| Splits (DATA-4), including writing the requirement | Job runtime: supervisor, child, state machine |
| Caption batching and VRAM handling (LABEL-1.1/1.2, RUN-1.4/1.5) | Events, collector, sampler, watchdog |
| CLIP scoring and the filter rule (LABEL-1.3/1.4) | API, configuration, Docker, CI |
| Evaluation statistics (EVAL-1.1, EVAL-1.2) | Review storage and endpoints, report assembly, plots |
| From-scratch layers (BUILD-1.8) | UI wiring, after the design gates |

For each owner-implemented unit the agent provides, ahead of time:

- a typed stub that raises `NotImplementedError`, with a docstring stating the contract;
- failing tests named with the requirement ID, marked as strict expected-failures so the suite stays green and the outstanding work stays visible. When the owner's implementation passes, the marker is removed and the requirement can be ticked;
- a simple fake where other plumbing needs something to call (for example a fake captioner), so work is never blocked on the owner.

The agent reviews what the owner writes and does not rewrite it without being asked.

### Git

- The remote is `origin`, https://github.com/swaroop-rayker/Stratal.git, set up by the owner on 2026-11-15. Only `main` and the milestone tags are pushed, after the owner's OK to merge. Milestone branches stay local unless the owner asks. Never force-push.
- `main` holds reviewed milestones only.
- Each milestone has one branch, e.g. `m0-environment`, `m1-ingest-versioning`.
- The agent commits its own work on the milestone branch, using conventional commits with requirement IDs.
- A milestone branch is merged into `main` only with the owner's OK, after its done-checklist passes. This is the local stand-in for "one PR per milestone".
- `docs/learning/` is ignored by git and never committed.
- The CI workflow (`.github/workflows/ci.yml`) runs on every push to `main` and on pull requests.

## Exceptions made by the owner

The split above is the default. The owner can hand any unit to the agent, and each time that happens it is recorded here.

| Date | Unit | What happened |
|---|---|---|
| 2026-11-14 | Version-ID derivation (DATA-3.2) | After the stub and tests were delivered, the owner asked the agent to implement it. The agent did, and explained the algorithm in `docs/learning/`. |
| 2026-11-15 | Exact and near duplicate detection (DATA-2.1, DATA-2.2) | After the stubs, strict expected-failure tests and fakes were delivered, the owner asked the agent to write them ("you write it"). The agent did, made the open design choices itself and recorded them in DECISIONS.md, and explained the algorithms in `docs/learning/`. The near-duplicate threshold stays the owner's (OC-5). |
| 2026-11-15 | Caption batching loop (LABEL-1.1, LABEL-1.2), VRAM manager v1 (RUN-1.4, RUN-1.5), CLIP similarity (LABEL-1.3), filter rule (LABEL-1.4) | After the stubs, strict expected-failure tests and fakes were delivered, the owner asked the agent to write all four ("you write the 4 units"). The agent did, recorded the open design choices in DECISIONS.md, and explained them in `docs/learning/`. The CLIP threshold stays the owner's (OC-5). |
| 2026-11-19 | From-scratch attention, positional encoding and LSTM cell (BUILD-1.8) | At M9's kickoff the owner chose "You write them". The agent delivers the stubs, contracts and strict expected-failure tests first, as for any owner unit, then writes them and explains them in `docs/learning/`. |
| 2026-11-19 | VRAM manager v2 for training (RUN-1.4: `TrainingState.close`) and training out-of-memory handling (RUN-1.5: `suggest_batch_size`, `training_oom_error`) | After the stubs, contracts and strict expected-failure tests were delivered in M8, the owner asked the agent to write them ("write RUN-1.4 and RUN-1.5 yourself"). The agent wrote them to the contracts unchanged, added the missing GPU test for RUN-1.5.AC1, and explained them in `docs/learning/`. |
| 2026-11-19 | Task metrics by type (EVAL-1.2, `stratal.eval.task_metrics`), CIDEr-D included | At M10's kickoff, with the stubs and strict expected-failure tests in place since M8, the owner chose "You write em" for all of it, and chose libraries in production (sklearn.metrics, sacrebleu) over own code, with CIDEr-D in house (CL-13). The agent writes it and explains it in `docs/learning/`. |
| 2026-11-20 | Semantic duplicates (DATA-2.3) and one split group per semantic cluster (DATA-4.8, a rule of `group_for_split`) | Asked for when ADR-0013 was accepted (2026-11-17) and confirmed at M11's kickoff (K1, "Accept all twelve"). The agent delivers the stubs, contracts and strict expected-failure tests first, then writes them to ADR-0013 and explains them in `docs/learning/`. The similarity threshold stays the owner's (as OC-5), chosen from a measurement on coco10k. The other split units stay the owner's. |
| 2026-11-28 | Streaming training (NFR-2.AC2 to AC4, ADR-0023): `fit_streamed`, `encode_compact`, `encode_tokens_compact`, `CompactRows`, `expand_batch` | After the stubs, contracts and strict expected-failure tests were delivered (`fbdd076`), the owner chose "You write them". The agent wrote them to ADR-0023's contracts, with `TablePrep.encode` split into `compact` plus the expansion so both paths share one code, and explains them in `docs/learning/`. |
| 2026-12-03 | QLoRA (LLM-5.1, ADR-0014 Addendum B rule 15): `QloraState` open and close, `token_batches`, `qlora_oom_error`, `held_out_loss` | After the stubs, contracts and strict expected-failure tests were delivered (`95ff17a`), the owner chose "You write them". The agent writes them to the Addendum's contracts and explains them in `docs/learning/`. (M13's three units, `refine_items`, `routing_report` and `compare_captions`, were handed over the same way on 2026-12-02; recorded in ADR-0025.) |
| 2026-12-04 | Image generation and LoRA (IMG-1.1, IMG-1.2, IMG-1.3; M14): `generate_batches`, `train_lora_steps`, `LoraTrainingState` open and close, `compare_generations` | Asked again at M14's start; the owner chose "You write them". As for M13b: the stubs, contracts and strict expected-failure tests come first, then the agent writes the units to ADR-0026's contracts and explains them in `docs/learning/`. |
| 2026-12-11 | Translation and seq2seq (TRANS-1.1, TRANS-1.2, EVAL-1.4; M15): `translate_batches`, `step_pairs` and `train_seq2seq_lora_steps`, `CrossAttention` and `TinySeq2Seq.forward` (with a key-padding mask added to `MultiHeadSelfAttention`), `compare_translations` | Not answered at the kickoff; asked again after Gate 2, and the owner chose "You write them". The stubs and 18 strict expected-failure tests came first (`ace4c0d`), then the units to ADR-0028's contracts; explained in `docs/learning/`. |
| 2026-12-26 | From-scratch layers (BUILD-2.6; M16): `RMSNorm`, `RoPE`, `GroupedQueryAttention`, `SwiGLU`, `AdaLNZero`, `TopKRouter` + `MoEFFN` (with load-balancing loss), `WindowAttention`, `LinearAttention`, `ALiBi` | At M16's kickoff the owner approved K1–K10 and handed all nine units to the agent ("you write them fully"). Stubs, contracts and strict expected-failure tests come first, then the agent implements them to ADR-0029's contracts and explains them in `docs/learning/`. |
| 2026-12-26 | Language modeling from scratch (DATA-4.9, RUN-1.16, RUN-1.21, LLM-6.1, EVAL-1.7; M17): `tokenizer_diagnostics`, `lm_metrics_and_router_health`, `sample_next_token` & `generate_tokens` | At M17's kickoff the owner approved K1–K10 and handed all three units to the agent ("Approved , as for owner units you write it fully"). Stubs, contracts and strict expected-failure tests come first, then the agent implements them to ADR-0031's contracts and explains them in `docs/learning/`. |
| 2026-12-27 | Generative models from scratch (RUN-1.17, RUN-1.18, IMG-1.5, EVAL-1.8; M18): `gan_losses`, `diffusion_schedule_and_samplers`, `frechet_distance_and_gen_metrics` | At M18's kickoff the owner approved K1–K10 and handed all three units to the agent ("Approved, you write the owner units fully"). Stubs, contracts and strict expected-failure tests come first, then the agent implements them to ADR-0032's contracts and explains them in `docs/learning/`. |
| 2026-12-28 | Dense prediction & multimodal (RUN-1.19, RUN-1.20, EVAL-1.9; M19): `dense_losses_and_decode`, `dense_metrics`, `multimodal_losses_and_metrics` | At M19's ADR/G1/G2 gate the owner approved ADR-0033, G1/G2 and handed all three units to the agent ("Approved, as for owner units you write em fully"). Stubs, contracts and strict expected-failure tests come first, then the agent implements them to ADR-0033's contracts and explains them in `docs/learning/`. |
| 2026-12-29 | Hybrid text/knowledge + image–caption VLM (RUN-1.22, EVAL-1.10; M19b): `hybrid_vlm_core`, `hybrid_eval_metrics` | At M19b's kickoff the owner approved the plan (`H1`–`H5`, S-23) and handed both units to the agent ("Approved, you write owner units"). Stubs, contracts and strict expected-failure tests come first, then the agent implements them to ADR-0033 Addendum A's contracts and explains them in `docs/learning/`. |
| 2026-12-30 | Adapters across pretrained families, builder LoRA, and base-vs-adapter evaluation (RUN-1.12, RUN-1.13, EVAL-1.5; M20): `adapter_memory_estimate`, `adapter_train_and_head`, `adapter_compare_metrics` | At M20's kickoff the owner approved the plan (`K1`–`K10`, S-24, `distilbert-base-uncased` + `vit-base-patch16-224` downloads) and handed all three units to the agent ("Approved, you write owner units"). Stubs, contracts and strict expected-failure tests come first, then the agent implements them to ADR-0034's contracts and explains them in `docs/learning/`. |
| 2026-12-31 | Remote compute packs, GPU profiles, and spot-check verification (DATA-1.6, RUN-1.14, EVAL-1.6, RUN-1.15; M21): `pack_manifest_and_verify`, `remote_vram_profiles`, `remote_spot_check` | At M21's kickoff the owner approved the plan (`K1`–`K10`, S-25) and handed all three units to the agent ("Approved,you write owner units"). Stubs, contracts and strict expected-failure tests come first, then the agent implements them to ADR-0035's contracts and explains them in `docs/learning/`. |
| 2026-11-15 | The DATA-4 requirements section (train/val/test splits) | The owner asked the agent to draft it ("You draft it"). The draft is a proposal in `docs/drafts/`; the owner approved v1 the same day and it moved into SPEC.md. Its split-assignment and leakage-grouping units stay the owner's unless the owner says otherwise. |

The remaining owner units are unchanged unless the owner says otherwise.

## Alternatives

| Option | Why not |
|---|---|
| The agent writes everything; the owner reviews | Faster, but contradicts §9.1 and the owner's learning goal. The owner chose otherwise |
| The owner writes everything | Slow, and plumbing is not where the learning is |
| Commit straight to `main` | Leaves no review point per milestone |

## Consequences

- The schedule depends on the owner's implementation pace. Stubs, tests and fakes are prepared early so the agent always has plumbing to do.
- Each milestone in [MILESTONES.md](../MILESTONES.md) lists its owner-implemented units up front.
- If the owner later prefers to approve each commit, or to move to GitHub pull requests, this ADR is superseded by a new one.
