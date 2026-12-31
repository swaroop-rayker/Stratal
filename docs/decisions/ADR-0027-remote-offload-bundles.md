# ADR-0027 — Remote offload bundles for LoRA training

**Status:** Accepted by the owner on 2026-12-04, as proposed, with OC-20 ("Approve as proposed"). Addendum A (a Colab notebook and a drop folder) accepted on 2026-12-09. Addendum B (the one adapter a bundle may carry) accepted on 2026-12-23. It applies the M14 kickoff decisions K8, K9 and K16 (approved 2026-12-02). Builds on [ADR-0026](ADR-0026-image-generation-and-lora.md) (the LoRA training it ships) and [ADR-0015](ADR-0015-model-registry-and-retention.md) Addendum B (adapters on a pulled base); keeps NFR-7 and NFR-8 as ARCHITECTURE.md §9 states them.

## Context

- **What is required:** IMG-1.4 (P1): export a job and dataset bundle for Kaggle or Colab, and import the resulting LoRA back; AC1: the round trip works end to end. IMG-1.2.AC1 accepts training "locally or on a remote GPU".
- **What S-15 changed:** LoRA trains locally at 512 px in 2.1 GB and 0.3 s a step, so the bundle is not needed to meet IMG-1.2. It stays IMG-1.4's optional offload: for longer runs, larger ranks or a laptop that is busy.
- **What is fixed:**
  - Stratal never logs in anywhere. The Kaggle or Colab account is the owner's (free tier), and the owner moves the files (K9).
  - Nothing that comes back may be unpickled or executed (NFR-8). The upload is untrusted data.
  - Nothing private leaves the laptop beyond what the run needs: no database, no keys, no `.env`, no Norton certificate, no absolute paths, no other datasets' rows.
- **What the remote side has:** a CUDA GPU (Kaggle T4 or P100, Colab T4, 15–16 GB), its own PyTorch, Python 3.10–3.13 (Colab ran 3.13 in S-16), internet to install packages and fetch SD 1.5 from the hub. Measured on Colab by S-16 ([report](../spikes/S-16-remote.md)).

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

- **S-16, the owner's Colab run (2026-12-09,** [report](../spikes/S-16-remote.md)**):** bundle `rr_f6a2f96a0761` trained on a Tesla T4 under Python 3.13 and imported with all eight checks passed (`job_0281`, `mv_f2cb44e0d9f2`; validation loss 0.1457 reported, 0.1455 here). The first attempt stopped in PEFT on Colab's preinstalled torchao 0.10.0 (E-038); `run.py` now checks for it before anything is downloaded and names the fix (`pip uninstall -y torchao`), and README says so. Rule 2's allow-list and the bundle's format are unchanged.

## Addendum A — A Colab notebook per bundle, and a drop folder for results (proposed)

**Status:** Accepted by the owner on 2026-12-09 ("Approved"), as v2: proposed after the owner chose option B ("yes go with option B") and revised the same day with what S-16 taught (the zip found anywhere in Drive, Colab's old torchao handled in a visible cell, Python 3.13). It adds `IMG-1.4.AC2` (SPEC CL-21, OC-23) and is built in M14b; its screen changes need design gates G2 and G3 first.

### Context

- The manual round trip is about fifteen steps across Stratal, Colab and the file system (README.md's Colab section; the walkthrough of 2026-12-09). The owner asked for it to be automated for Colab.
- What cannot be automated within this ADR's rules: free Colab has no official way to start a GPU session or run a notebook without a person, and driving Google Drive or Colab from Stratal would need the owner's Google credentials on the laptop, which rule "Stratal never logs in anywhere" forbids (and the *Alternatives* below already rejected for Kaggle's API).
- So the aim is the fewest clicks with no credential: a notebook that does every step after *Run all*, and a folder on the laptop that imports what lands in it.

### Decision

A1. **A notebook per bundle**, made on request and not stored: `GET /bundles/{id}/colab.ipynb` returns a small notebook (nbformat 4 written as plain JSON; no new dependency) for that remote run. Its metadata asks Colab for a GPU and a T4 (`"accelerator": "GPU"`, `"colab": {"gpuType": "T4"}`), so the runtime is not chosen by hand. Its cells, in order:
   1. a text cell: what it does, the bundle ID, and SD 1.5's licence note from `ATTRIBUTION.txt`;
   2. the GPU check: prints `nvidia-smi`'s name and stops with "Runtime → Change runtime type → T4 GPU" when there is no GPU;
   3. the bundle: if Drive is mounted (the owner allows it once in Colab's own prompt), the first `<id>.zip` anywhere under *My Drive* (S-16's owner kept it in a folder, `collab`); otherwise a file picker (`google.colab.files.upload`) for the zip. Its SHA-256 must equal the bundle's (`remote_runs.bundle_sha256`, written into the cell), else it stops with "This is not bundle `<id>`";
   4. unzip to `/content/bundle`; then, visibly in its own cell, `pip uninstall -y torchao` when an installed torchao is older than 0.16 (Colab ships 0.10.0, which PEFT refuses, E-038; the owner sees and runs the cell, so nothing is removed behind their back); then `pip install -q -r requirements.txt`;
   5. `python run.py`, or `python run.py --resume` when `work/checkpoints` already holds a checkpoint (a re-run after a disconnect continues by itself);
   6. the result: `output.zip` renamed `<id>-output.zip` and handed to the browser (`files.download`).

   The cells call `run.py` and nothing else trains: the training code stays the bundle's (rule 4). The notebook holds the bundle's ID and hash only: no host path, setting, token or URL of this laptop; rule 7's scan runs on it before it is served.

A2. **The bundle is not changed:** its allow-list (rule 2), `run.py` and `README.md` stay as they are, so a bundle made before this addendum still works with a notebook made after it. README gains one line naming the notebook.

A3. **A drop folder for results:** `${STRATAL_IMPORTS_DIR:-./imports}` on Windows (ignored by git), mounted as `/imports` into `beat` only, read-write. `/sources` stays read-only everywhere.
   1. Every 30 s, `beat` lists `/imports/*.zip`. A file is taken when its name starts with an exported or refused remote run's ID (`rr_` + 12 hex, as A1's download is named) and its size has not changed between two looks (a browser still writing it is left alone). Any other file is left where it is.
   2. Taking it is exactly rule 11's upload: copied to `bundles/<id>-import.zip` with the 200 MB cap, then the same `import` job, the same eight checks (rule 12), the same registration (rule 14). Nothing in the file is read before the job's checks.
   3. Afterwards the dropped file is moved, not deleted: to `/imports/done/` when the job imports it, to `/imports/refused/` with a `<name>.txt` holding the refusal's reason and suggested action when it is refused. An unknown or already imported ID is moved to `refused/` too, with the reason.
   4. Each pickup is an event on the import job ("picked up from the drop folder: `<name>`") and the job records `source: "drop_folder"`.

A4. **The screens** (G2, then G3, before they are built): SCR-04's export view gains *Colab notebook* beside *Download bundle*, and its Colab steps shrink to four (open the notebook in Colab, *Run all*, choose the zip, save `<id>-output.zip` into the drop folder); SCR-11's *Import LoRA…* names the drop folder as the other way in; SCR-09's "exported, waiting for its result" list shows a pickup in progress.

A5. **Tests:** the notebook (valid nbformat 4, the GPU metadata, the ID and hash in its cells, rule 7's scan clean, its cells call `run.py`); the watcher (a file still growing is left alone, an unknown name is ignored, a known one is imported and moved to `done/`, a refusal moved to `refused/` with its reason, a second copy of an imported run refused); the round trip of rule 15 again through the drop folder. The notebook itself can only run on Colab: S-16b, one run by the owner, like S-16.

A6. **Order:** S-16 first, by hand: done 2026-12-09 ([report](../spikes/S-16-remote.md)); its one bundle problem (E-038) is fixed in `run.py`, and A1's cells 3 and 4 take in the rest. If approved: OC-23 entered in SPEC, G2 mockups for A4's three changes, then the build as a small milestone (M14b) on its own branch, with S-16b to close it.

A7. **What S-16 measured that this relies on:** Colab's free T4 runs 8-bit AdamW; Python 3.13 works; SD 1.5's download and hash check work from Colab; `run.py` took 531 s for 788 steps on the T4 (after the download). So the notebook's run is about 10–15 minutes from *Run all*, mostly unattended.

### As built (M14b, 2026-12-09)

- **A1, A2:** `stratal.bundles.notebook` (`make_notebook`, `render`, `notebook_problems`) and `GET /bundles/{id}/colab.ipynb`; seven code cells and one text cell, as frame D of the approved sheet. README's Colab section gains the notebook. Tested by `test_IMG_1_4_notebook.py` (5: nbformat, T4, the ID and hash, rule 7's scan, every code cell valid Python) and `test_IMG_1_4_the_notebook_endpoint_serves_this_bundles_notebook`.
- **A3:** `stratal.bundles.drop_folder.DropFolder`, called by `beat`'s `stratal.pickup_imports` every `imports_every_s` (30 s). `ImportStageConfig` gains `source` and `dropped`; the job's spec records both; the stage logs "Picked up from the drop folder: …"; a refusal records them too. A file being imported waits for the job; a second file for the same run waits until the first is done (then it is refused when the run is already imported). Tested by `test_IMG_1_4_drop_folder.py` (3, the real database) and `test_IMG_1_4_AC2_the_round_trip_through_the_drop_folder` (the card).
- **What differs from the addendum and the sheet, for the owner:**
  - `beat` also mounts the data volume (it had none): copying a result into `bundles/` needs it.
  - The drop folder's path for the screens comes with `GET /remote-runs` (`drop_folder`), not from `GET /settings` as the sheet's region notes said: the settings endpoint holds editable sections, and this is a fixed fact of the deployment (`STRATAL_IMPORTS_DIR_SHOWN`).
  - `GET /remote-runs` gains `importing` for any running import, so the dialog shows an upload's import too ("Importing the upload · check n of 8"), not only a pickup.
  - The Colab card's time is the export view's estimate plus 2 to 7 minutes (the install and SD 1.5's download): coco1k reads "about 10–15 min", as drawn.

### Alternatives

- **Google Drive API from Stratal** (upload the bundle, collect `output.zip`): saves two file moves but needs the owner's Google token on the laptop and outbound calls Stratal never makes; Colab still needs a click. Rejected for the same reason as Kaggle's API.
- **Watch the Downloads folder** instead of a drop folder: one move fewer, but it mounts a folder full of unrelated personal files into a container. A dedicated folder exposes nothing else.
- **Put the notebook inside the bundle:** one file fewer to download, but it changes the allow-list and every existing bundle, and Colab opens a notebook from the laptop or Drive, not from inside a zip.
- **"Open in Colab" links** (from a GitHub gist): one click to open, but it publishes the notebook and needs a GitHub account; the notebook is small enough to upload.

### Consequences

- One endpoint (`GET /bundles/{id}/colab.ipynb`), one mount (`/imports` on `beat`), one setting (`STRATAL_IMPORTS_DIR`), one field on import jobs (`source`). No new table, job kind, error code or dependency.
- `beat` gains a second small duty beside its schedules; if it is down, nothing is picked up and *Import LoRA…* still works.
- The owner's steps for Colab become: download the notebook, open it in Colab, *Run all*, choose the zip, save the result into the drop folder.

## Addendum B — the adapter a bundle continues (accepted 2026-12-23)

**Status:** Accepted by the owner on 2026-12-23 ("Yes, allow that file"). It amends rule 7 for [ADR-0026 Addendum A4](ADR-0026-image-generation-and-lora.md): continuing an image adapter in a bundle.

**Context.** Rule 7 keeps weights of any kind out of a bundle. A4 has a bundle continue an adapter trained here, so the bundle must carry that adapter. The agent missed the conflict when drafting A4; the export scan caught it.

**Decision.**

B1. **One weights file is allowed:** `parent/adapter_model.safetensors`. Every other weights file stays refused, as before.

B2. **The scan accepts it only when all of these hold:**
   - the manifest's `parent.file` names it;
   - it is at most 256 MB (a rank-64 LoRA on every target group of SD 1.5's UNet is about 220 MB in fp32);
   - its safetensors header parses;
   - every tensor's name contains `lora_` and its type is F32, F16 or BF16.

   Only the header is read.

B3. **It is hash-checked like every bundle file** (the manifest's `files`), by `run.py` before it trains (rule 5.2).

B4. **What it exposes:** an adapter of a few MB to a few hundred MB, which the owner's remote account then holds. It is the owner's own model, made from data that bundle already carries. A pickle or a base model's weights cannot pass B2.

**Consequences.** The allow-list (`bundles/allow.py`) has one more pattern and its own checks, tested by `test_IMG_1_4_B_*`. The A4 round trip test is no longer an expected failure.

## Addendum C — Connecting `image_lora` (`format: 1`) into generalized remote compute (RUN-1.14, REG-1.8; M21), accepted 2026-12-31

**Status:** Accepted by the owner on 2026-12-31 ("Approved") alongside [ADR-0035](ADR-0035-remote-compute.md).

**Context.** M21 generalizes remote compute across six model families and three bundle kinds (`train`, `eval`, `infer`), adding reusable Data/Weights Packs (`DATA-1.6`) and unlimited folder import under `.\remote\<id>\` (`REG-1.8`). Existing M14/M14b `image_lora` bundles and notebooks must remain 100% backward compatible.

**Decision.**

C1. **Format versioning.** M14's SD 1.5 LoRA bundle stays `format: 1` (`kind = "train"`, `family = "image_lora"`). Existing `format: 1` bundles, `stratal_lora/`, `allow.py` rules, and `IMG-1.4` tests continue working unchanged; new families and `eval`/`infer` bundles use `format: 2` (ADR-0035 §1).

C2. **Drop-folder size cap lifted (`.\imports\`).** `DropFolder` (`src/stratal/bundles/drop_folder.py`) removes the 200 MB file-size limit when picking up `<rr_id>*.zip` locally from disk (streaming copy into staging or reading in place), while HTTP browser upload `POST /bundles/{id}/import` keeps its configurable 200 MB default cap (`STRATAL_BUNDLE_UPLOAD_MAX_MB`) so `api` stays within `400 MiB` RAM (`NFR-2`).

C3. **Shared rule-7 leak scan.** `bundles/allow.py` exports reusable leak-scanning helpers (`scan_zip`, `scan_pack_zip`, `scan_text`) enforced across `format: 1` bundles, `format: 2` bundles, Data/Weights Packs, and Colab notebooks before any file is offered for download.

**Consequences.** Zero breaking changes to M14/M14b endpoints, bundles, or tests; `IMG-1.4` is cleanly unified as the first family under `RUN-1.14` and `REG-1.8`.

## SPEC change (entered 2026-12-04)

| ID | Changes | Proposed |
|---|---|---|
| OC-20 | IMG-1.4.AC1's "round trip works end to end" | Met by (a) the automated round trip of rule 15: export, `run.py` in an isolated process with no network and a tiny random model, import and registration; and (b) one real round trip on Kaggle or Colab by the owner, recorded as S-16. Two runs on different GPUs are not expected to give the same weights; NFR-4 (OC-22) applies within one machine |
| OC-23 (accepted 2026-12-09, Addendum A; entered in SPEC as CL-21) | IMG-1.4 gains AC2 | "For Colab, a bundle comes with a notebook that runs every step after *Run all*, and a result saved into the drop folder is imported without the upload dialog; Stratal holds no credential." P2. Met by A5's tests and one owner run (S-16b) |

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
