# ADR-0027 — Remote offload bundles for LoRA training

**Status:** Accepted by the owner on 2026-12-04, as proposed, with OC-20 ("Approve as proposed"). It applies the M14 kickoff decisions K8, K9 and K16 (approved 2026-12-02). Builds on [ADR-0026](ADR-0026-image-generation-and-lora.md) (the LoRA training it ships) and [ADR-0015](ADR-0015-model-registry-and-retention.md) Addendum B (adapters on a pulled base); keeps NFR-7 and NFR-8 as ARCHITECTURE.md §9 states them.

## Context

- **What is required:** IMG-1.4 (P1): export a job and dataset bundle for Kaggle or Colab, and import the resulting LoRA back; AC1: the round trip works end to end. IMG-1.2.AC1 accepts training "locally or on a remote GPU".
- **What S-15 changed:** LoRA trains locally at 512 px in 2.1 GB and 0.3 s a step, so the bundle is not needed to meet IMG-1.2. It stays IMG-1.4's optional offload: for longer runs, larger ranks or a laptop that is busy.
- **What is fixed:**
  - Stratal never logs in anywhere. The Kaggle or Colab account is the owner's (free tier), and the owner moves the files (K9).
  - Nothing that comes back may be unpickled or executed (NFR-8). The upload is untrusted data.
  - Nothing private leaves the laptop beyond what the run needs: no database, no keys, no `.env`, no Norton certificate, no absolute paths, no other datasets' rows.
- **What the remote side has:** a CUDA GPU (Kaggle T4 or P100, Colab T4, 15–16 GB), its own PyTorch, Python 3.10–3.12, internet to install packages and fetch SD 1.5 from the hub. Not measured yet: that is spike S-16, the owner's run.

## Decision

### The bundle (K8)

1. **Export is a job**, kind `export`, one stage `bundle`, on the CPU queue (`worker-cpu`). `POST /bundles` takes a split version and a `LoraConfig` (ADR-0026 rule 12), validated as `POST /jobs` validates a LoRA run (same rules, same `loc`s), and returns `202` with the job.
2. **It is one zip**, `bundles/<remote_run_id>.zip` on the data volume, downloaded through `GET /bundles/{id}/download` (streamed). It holds exactly these paths, and a test checks the list against this allow-list:

   | Path | What |
   |---|---|
   | `manifest.json` | the bundle's identity and everything below, with each file's SHA-256 and size |
   | `images/<n>.jpg` | the training images: each accepted train row's centre square at 512 px, JPEG quality 92, numbered 1…N (no row keys or source paths) |
   | `validation/<n>.jpg` | the 64 test rows ADR-0026 rule 11 encodes, the same way |
   | `captions.jsonl` | `{"file": "images/17.jpg", "caption": "…"}` per image, train and validation |
   | `ATTRIBUTION.txt` | the dataset's source and licence as recorded at ingest, Florence-2's licence for the captions, and SD 1.5's CreativeML OpenRAIL-M notice and use restrictions |
   | `requirements.txt` | diffusers, peft, bitsandbytes, accelerate, transformers, safetensors and huggingface-hub pinned to Stratal's lock (0.43.0, 0.21.3, 0.50.2, 1.16.0, 5.23.0, 0.8.0, 2.4.0); PyTorch not pinned (rule 6) |
   | `run.py` | the entry point (rule 5) |
   | `stratal_lora/*.py` | the training module (rule 4) |
   | `README.md` | how to run it on Kaggle and on Colab, in plain steps, and what to upload back |

3. **`manifest.json`** holds:
   - `bundle_id` (the remote run's ID, `rr_` + 12 hex) and `format` 1;
   - the split version's ID and the dataset's slug (names only), the row count, `upscaled` count;
   - the full `LoraConfig` and its seed;
   - the base: `stable-diffusion-v1-5/stable-diffusion-v1-5`, the pinned revision, and the catalog's list of the 14 files with sizes and hashes;
   - the expected adapter: rank, alpha, target modules, and the number of tensors and their names' pattern;
   - Stratal's commit, and the time it was made.

   It holds no host path, user name, database URL, or setting.
4. **The training code is the same code** that trains locally: `stratal.image.lora_state`, `stratal.image.lora_train` and the encode functions of `stratal.image.encode` are written to import nothing from Stratal outside themselves (only PyTorch, diffusers, PEFT, bitsandbytes, safetensors), and the export copies those files into `stratal_lora/` unchanged. A test imports them from a folder with no `stratal` package. So a bundle cannot drift from local training (NFR-4).
5. **`run.py`**:
   1. checks the bundle's files against `manifest.json`'s hashes;
   2. downloads SD 1.5's 14 files at the pinned revision with `huggingface_hub`, and checks each hash against the manifest (the same check `models pull` makes);
   3. encodes the images and captions (ADR-0026 rule 11);
   4. trains with the bundle's config and seed (ADR-0026 rules 12 to 15): the same loop, checkpoints in `work/` so a Colab disconnect can resume with `python run.py --resume`, the validation loss before, during and after;
   5. writes `output/`: `adapter_model.safetensors`, `adapter_config.json`, and `result.json` (the bundle ID, steps, the validation history, `base_val_loss`, the GPU's name, library versions, seconds);
   6. prints what to upload: `output/` zipped as `output.zip`.

   It refuses to start if bitsandbytes' 8-bit AdamW cannot run on the GPU (IMG-1.2's "8-bit Adam"), and says to pick a T4.
6. **PyTorch is the platform's own.** Kaggle and Colab ship a CUDA build; pinning Stratal's (`2.15.0+cu132`, about 2.5 GB) would download it again and may not match their driver. `run.py` requires PyTorch ≥ 2.5 and records the version it ran with. The other libraries are pinned, so the training code behaves the same.
7. **What is never in a bundle**, tested by scanning every file of a built bundle: weights of any kind; `.env` or any setting; `docker/certs`; any database content beyond the manifest; rows of other versions or the rejected rows of this one; original images; host paths (`/data`, `/sources`, `D:\`, `C:\`, a user name). The scan fails the export job, not just a test.
8. **Size:** an estimate of about 60 KB per image at 512 px (not measured), so about 50 MB for coco1k and 480 MB for coco10k. Kaggle datasets and Google Drive take both.

### The round trip's record

9. **A `remote_runs` table**, one row per bundle: `id` (`rr_` + 12 hex), `export_job_id`, `dataset_version_id`, `config` (jsonb), `seed`, `base_model`, `bundle_path`, `bundle_bytes`, `bundle_sha256`, `state` (`exported`, `imported`, `refused`), `import_job_id`, `version_id` (the imported adapter, FK, set null on delete), `refusal` (jsonb: the last refusal's code and reason), `created_at`, `imported_at`. No new job state: the export job completes; the remote run waits as a row (K8). SCR-09 lists the open ones as "exported, waiting for its result".
10. **Bundles are deleted** by the purge (all, or those already imported) and when their split version's data is purged. The row stays, as REG-2.7 keeps metadata.

### Import (K8)

11. **Upload:** `POST /bundles/{id}/import`, the zip itself as the request body (`application/zip`; amended from multipart, see *As built*), at most 200 MB. `api` streams it to `bundles/<id>-import.zip` and never holds it in memory (its limit is 400 MiB). Then it queues an `import` job, one stage `lora_import`, on the GPU queue (the smoke test needs the card), and returns `202`.
12. **The checks, in this order; the first failure refuses the import** with `bundle_invalid` (422 in the job's error and on the row), a `reason` and a suggested action:

    | `reason` | Refused when |
    |---|---|
    | `unsafe_zip` | an entry's path is absolute, contains `..`, is a link or a device; more than 16 entries; any entry over 150 MB uncompressed, or all over 200 MB; a compression ratio over 100 |
    | `unexpected_file` | anything but `adapter_model.safetensors`, `adapter_config.json`, `result.json` (any folder prefix is ignored) |
    | `not_safetensors` | the weights file is not a valid safetensors header and body (read by `train.weights.read_tensors`, which refuses everything else) |
    | `unknown_bundle` | `result.json`'s bundle ID is not this remote run, or the run is already imported |
    | `config_mismatch` | `adapter_config.json`'s rank, alpha, target modules or base do not match the bundle's |
    | `shape_mismatch` | the tensors' names or shapes are not exactly those a LoRA of this rank on SD 1.5's UNet has (computed from the base's UNet config, not trusted from the upload) |
    | `bad_values` | any tensor holds NaN or Inf, or is not fp32 or fp16 |
    | `smoke_failed` | rule 13's image fails |

    `result.json` and `adapter_config.json` are parsed as JSON by Pydantic models with size limits (64 KB) and unknown keys refused; nothing in them is executed or used as a path.
13. **The smoke test:** SD 1.5 with the adapter generates one image (a fixed prompt from the bundle's validation captions, seed 0, 25 steps). It must finish, and its pixels must not be all one value. Then the local validation loss is computed on the same 64 validation rows (ADR-0026 rule 15) with the adapter, and stored beside the remote one; they are not required to match (different GPU and PyTorch).
14. **Registration:** an `adapter` version in the same lineage a local run would use ("SD 1.5 · LoRA · coco10k", ADR-0015 Addendum B rule 2), with `remote_run_id` set (a new nullable column on `model_versions`). Its metrics: the remote `val_loss` history as reported (marked "reported by the remote run"), the local `val_loss` from rule 13, `adapter_bytes`, the GPU's name. `job_id` is the import job. An `img_compare` report follows, as after a local run (ADR-0026 rule 22). SCR-11 shows it as "trained remotely".

### Testing IMG-1.4.AC1 (K9)

15. **The automated round trip** (`test_IMG_1_4_*`):
    - export a bundle from coco1k-sized test data;
    - unzip it to a temporary folder and run `python run.py --tiny` there in a separate process, in a container with no network (`--network none`) and no database, with only that folder mounted;
    - `--tiny` builds a 2-block UNet, VAE and text encoder from small configs with random weights instead of downloading SD 1.5, so the test needs no hub and little time; everything else in `run.py` runs as it does remotely;
    - zip `output/`, import it into a test base made the same tiny way, and check the version, the remote run's row and the smoke image.

    Plus one test per refusal in rule 12, and the allow-list and scan tests of rules 2 and 7.
16. **One real run by the owner (spike S-16):** a coco1k bundle on Kaggle or Colab, imported back. **Stop rule** (as planned): if it does not work there in an afternoon, the bundle is fixed; nothing local changes. Its result is recorded in `docs/spikes/S-16-remote.md`.

### Who writes what (ADR-0012)

17. No new owner units: the training code inside the bundle is ADR-0026's units, copied. Everything in this ADR is the agent's plumbing.

## As built (in progress)

- **Export** (rules 1–10), 2026-12-05: `POST /bundles`, `GET /remote-runs`, `GET /remote-runs/{id}`, `GET /bundles/{id}/download` (`stratal.api.bundles`); `create_export_job` (`stratal.runtime.jobs`); the `bundle` stage (`stratal.bundles.export_stage`); the allow-list and scan (`stratal.bundles.allow`); `run.py` (`stratal/bundles/files/run.py`); the `remote_runs` table and `model_versions.remote_run_id` (migration `46ab381ace98`, a backup taken before it). Measured: coco1k's bundle (788 + 64 images) is **72.6 MB, about 85 KB an image**, not rule 8's estimated 60 KB, so coco10k's would be about 680 MB.
- **What differs from the rules, for the owner:**
  - Rule 1: the export checks the split, as a LoRA run does, but **not that SD 1.5 is pulled here**: the remote side downloads it, and the manifest's file list comes from the catalog.
  - Rule 2: `ATTRIBUTION.txt` cannot give "the dataset's source and licence as recorded at ingest": Stratal does not record a dataset's licence. It says so, names the captioner's licence (Florence-2, MIT) and summarises SD 1.5's licence restrictions with its link.
  - Rule 3: `stratal_commit` is the image's `GIT_COMMIT` when set, else "unknown" (the images carry no `.git`).
  - Rule 9: the row is written when the zip is ready, not when the export is requested (`exported` is its first state); until then the ID is in the job's stage config.
  - Rule 15: the automated test runs `run.py` as a separate process with Python's isolated mode, no Stratal environment, the hub offline and every outbound connection sent to a closed port, inside the GPU test container (a test cannot start containers). The stricter form was checked by hand once: the real coco1k bundle's `run.py --tiny` in `docker run --network none` with only the unzipped folder mounted, 788 steps, then `--resume` from step 500 giving the same validation losses.
- **Import** (rules 11–14), 2026-12-05: `POST /bundles/{id}/import` (`stratal.api.bundles`), `create_import_job`, the `lora_import` stage (`stratal.bundles.import_stage`), the checks (`stratal.bundles.checks`), `bundle_invalid` (`stratal.core.errors.BundleInvalid`); `report_after_lora` also queues the report after an import.
  - **Rule 11 amended, the owner's choice** (relayed by a side chat on 2026-12-05 as "raw zip body"; confirmed by the owner on 2026-12-09: "yes, the zip file itself as the request body"): the upload is the request body itself, `application/zip`, streamed to disk with the 200 MB cap; not multipart, which would have needed a new dependency (python-multipart). The browser sends the chosen file as the body.
  - Rule 12: `unexpected_file` also refuses a missing or repeated file (exactly the three files, once each). `shape_mismatch` builds the base's UNet from its config on PyTorch's meta device, adds a LoRA of the bundle's rank and compares names and shapes: nothing of the upload decides what is expected.
  - Rule 13: the smoke image is kept as `jobs/<job>/samples/smoke/0.png` for SCR-04. The local validation loss uses the split's encode cache when it exists, else encodes the 64 rows then.
  - A refusal sets the remote run `refused` with its `refusal`; a later upload can still import it. The upload is deleted after the job either way.
- Tested by `test_IMG_1_4_allow_list.py` (3), `test_IMG_1_4_import_checks.py` (4: each zip and JSON refusal), `test_IMG_1_4_export.py` (3, the real database: the export, its refusals, the upload) and `test_IMG_1_4_round_trip.py` (2, the card: `run.py` alone and resumed; a `shape_mismatch` refused, then the result imported with all eight checks passed, registered and its report queued). Still to do: S-16.
- **The purge** (rule 10), 2026-12-05: `bundles: "all" | "imported"` in the purge request, and a purged split's bundles go with it; the zip (and any waiting upload) is deleted, the row stays with `bundle_path` null. A bundle whose import is running is kept. Building it found that `remote_runs.dataset_version_id` had no rule on delete, so purging a split with a bundle would have failed: it is now nullable and set null (migration `9c1d2e4f6a7b`, a backup taken first). An import whose split is gone is refused (`409` at upload, `unknown_bundle` in the job). Tested in `test_M12c_purge.py` (`test_IMG_1_4_*`).
- **The screens** (mockups `SCR-04finetune_v1` frames E–G and `M14-sheets_v1` frames C and E, G2 2026-12-04), 2026-12-05: SCR-09's *Kaggle/Colab bundle* mode (`LoraRun.tsx`), SCR-04's export and import views (`BundleView.tsx`), SCR-11's *Import LoRA…* (`ImportDialog.tsx`, the upload by `XMLHttpRequest` for its progress) and the *remote* tag. `GET /jobs/{id}/smoke.png` and `remote_run_id` on versions were added for them.
- **A real result, checked locally (2026-12-05):** the coco1k bundle `rr_e8173bfc2db4` ran its own `run.py` and `stratal_lora` on this laptop's GPU with `--network none`, its download step pointed at the pulled SD 1.5 (which has every file but the model card the catalog lists); 788 steps, validation loss 0.1454 against the base's 0.1455, the same as the local run `job_0235`. Its `output.zip` (6.0 MB) imported through `POST /bundles/{id}/import` with all eight checks passed (`job_0240`, `mv_ebf1136ebd50`), after the tiny model's result was refused as `shape_mismatch` (`job_0239`). This stands in for nothing of S-16: a Kaggle or Colab run is still the owner's.

## SPEC change (entered 2026-12-04)

| ID | Changes | Proposed |
|---|---|---|
| OC-20 | IMG-1.4.AC1's "round trip works end to end" | Met by (a) the automated round trip of rule 15: export, `run.py` in an isolated process with no network and a tiny random model, import and registration; and (b) one real round trip on Kaggle or Colab by the owner, recorded as S-16. Two runs on different GPUs are not expected to give the same weights; NFR-4 (OC-22) applies within one machine |

## New dependency

None. The remote side installs its pinned packages itself; Stratal's images gain nothing.

## Alternatives

- **Stratal drives Kaggle's API itself** (push a notebook, poll, fetch the result): no manual steps, but it needs the owner's API token on the laptop and an outbound connection Stratal otherwise never makes. K9 kept the account and the clicks with the owner.
- **A notebook (`.ipynb`) instead of `run.py`:** familiar on Colab, but a notebook is JSON with code cells that are hard to review and diff, and Kaggle runs scripts as well. `README.md` shows the two cells that call `run.py`.
- **Ship the encoded latents instead of images:** no encoding remotely, but not smaller (coco1k's cache is 145 MB against about 50 MB of JPEGs), tied to this VAE's exact numbers, and nothing the owner can look at. Images are what the dataset is.
- **Accept a full checkpoint back (optimizer, scaler) to resume locally:** more to validate, and nothing needs it; the adapter is the result.
- **Pin PyTorch too:** exact versions everywhere, but a 2.5 GB download on every remote session and a driver mismatch risk. The other pins keep the training code's behaviour.

## Consequences

- One job kind for export (`export`), one for import (`import`), one table (`remote_runs`), one column (`model_versions.remote_run_id`), one error code (`bundle_invalid`), two endpoints plus a list (`GET /remote-runs`).
- The training modules must stay importable without Stratal: a test enforces it, and it keeps them small and pure.
- The owner does S-16 once on their own account; Stratal never sees a credential.
- K16: if S-16 cannot be scheduled, bundles can split off as M14b without holding M14's local parts; `phase-4` is tagged after both.
