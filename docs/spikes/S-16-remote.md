# S-16 — Does a bundle train on a free cloud GPU and come back?

| | |
|---|---|
| For | M14; IMG-1.4 (AC1, OC-20 part b); K9; [ADR-0027](../decisions/ADR-0027-remote-offload-bundles.md) rule 16; the stop rule in [MILESTONES.md](../MILESTONES.md#spikes) |
| Run | 2026-12-09, by the owner on their own Google account: Colab, free tier, **Tesla T4**, **Python 3.13** |
| Bundle | `rr_f6a2f96a0761` (export `job_0280`): coco1k's split `ds_5eb29915668d`, 788 train and 64 validation images, rank 8, 1 epoch, the bundle's pinned diffusers 0.43.0, peft 0.21.3, bitsandbytes 0.50.2, accelerate 1.16.0, transformers 5.23.0, safetensors 0.8.0, huggingface-hub 2.4.0; Colab's own PyTorch |
| Import | `job_0281`, adapter `mv_f2cb44e0d9f2` ("trained remotely"); its report `job_0282` |
| Status | **Reported 2026-12-09. The round trip works; the stop rule is not triggered. One bundle fix found (a preinstalled `torchao` too old for PEFT), worked around by hand in the run and fixed in `run.py` after it** |

## How it was run

The README's Colab steps, by the owner, with the agent in the chat:

1. The bundle downloaded from SCR-04 (*Download bundle*) and put in a folder `collab` in Google Drive (the README assumes the top of *My Drive*; the path in the unzip line was changed to match).
2. A new notebook, T4 runtime; Drive mounted; the zip unpacked to `/content/bundle`.
3. `pip install -q -r requirements.txt && python run.py`.
4. `output.zip` downloaded to the laptop and imported on SCR-11 (*Import LoRA…*).

## Results

### What failed first: `torchao`

The first `run.py` got through the file checks, the GPU check, SD 1.5's download (14 files, every hash checked) and the encoding of all 852 images, then stopped when the LoRA was added to the UNet:

```
File ".../peft/import_utils.py", line 162, in is_torchao_available
ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported
```

- **Cause:** Colab ships `torchao` 0.10.0. When PEFT 0.21.3 makes a LoRA layer it asks whether torchao is available; with torchao installed but older than 0.16 it raises instead of answering "no". The LoRA does not use torchao at all.
- **Worked around:** `pip uninstall -y torchao`, then `python run.py` again (SD 1.5 was already in `work/`, so only its hashes were checked again). The run then completed.
- **Fixed in the bundle afterwards:** see *What changed*.

### The run

| | |
|---|---|
| GPU | Tesla T4 (`run.py`'s check: 8-bit AdamW runs) |
| Steps | 788 (1 epoch, batch 1), checkpoint at step 500 |
| Validation loss | 0.1457 for the base, 0.1457 at steps 250, 500 and 750, 0.1457 after 788 |
| `run.py`'s time | 531 s for the second attempt (SD 1.5 already downloaded): hash checks, encoding, training and validation |

The loss did not move at the fourth decimal, as on this laptop: one epoch of coco1k at 1e-4 barely moves SD 1.5 (the phase-4 acceptance and the M14 demo found the same).

### The import

All eight checks of ADR-0027 rule 12 passed, `job_0281`, 82 s:

| Check | |
|---|---|
| `unsafe_zip` | 3 entries |
| `unexpected_file` | `adapter_config.json`, `adapter_model.safetensors`, `result.json` |
| `not_safetensors` | 256 tensors |
| `unknown_bundle` | `rr_f6a2f96a0761` |
| `config_mismatch` | rank 8, alpha 8 |
| `shape_mismatch` | 256 tensors fit SD 1.5's UNet at rank 8 |
| `bad_values` | float32, no NaN or Inf |
| `smoke_failed` | one image in 41.2 s (a cold load of SD 1.5), not blank |

- Validation loss **0.1457 reported by the T4, 0.1455 measured here** on this laptop's encoding of the same 64 rows; the base's 0.1457. They are not required to match (rule 13: another GPU, another PyTorch).
- The upload was 6.0 MB; the adapter 6.4 MB on disk, registered as `mv_f2cb44e0d9f2` in "Stable Diffusion 1.5 · LoRA · coco1k", tagged *remote* with "Tesla T4"; its before/after report was queued (`job_0282`).

## What this settles

- **IMG-1.4.AC1, part (b) of OC-20:** one real round trip on Colab, imported back. With part (a), the automated round trip in `test_IMG_1_4_round_trip.py`, IMG-1.4 is met.
- **ADR-0027's assumptions:** the T4 runs 8-bit AdamW; Colab's own PyTorch works with the pinned libraries; SD 1.5 downloads and checks at the pinned revision; Colab's **Python 3.13** works, although the ADR expected 3.10–3.12.
- **The stop rule** ("not working there in an afternoon → the bundle is fixed; nothing local changes") was not triggered: the one failure was a bundle problem, fixed in the bundle.

## What changed

- `run.py` checks for `torchao` before training. If one older than 0.16 is installed, it says so in one line and stops with the command to run (`pip uninstall -y torchao`), instead of a traceback from inside PEFT. It does not uninstall anything itself: the runtime is the owner's. README's Colab and Kaggle steps gain the same line. Tested in `test_IMG_1_4_*`.
- ADR-0027's context now says Python 3.10–3.13.

## Not measured

- Kaggle: the same bundle was not run there. Kaggle's images ship their own packages, so a similar clash is possible; `run.py`'s check covers torchao, not anything else.
- The first SD 1.5 download's time on Colab (the owner did not time it).
- A Colab disconnect and `--resume` on Colab (`--resume` is tested locally, ADR-0027 *As built*).
- Colab's PyTorch version: `result.json` records it, and the upload is deleted after the import; the import does not keep the versions.

## S-16b — the notebook and the drop folder (2026-12-11)

ADR-0027 Addendum A's real run (IMG-1.4.AC2): the same kind of bundle, this time through the generated notebook and the drop folder, with no upload through the UI.

- **Bundle** `rr_ac4812cb8c21` (export `job_0283`; coco1k, SD 1.5, rank 8, alpha 8, 1 epoch, seed 943975684; 72.6 MB). The owner downloaded it with its notebook `rr_ac4812cb8c21-colab.ipynb` from SCR-04 at 12:38, ran the notebook on Colab with *Run all*, and the notebook's last cell downloaded `rr_ac4812cb8c21-output.zip` (6.0 MB) at 12:56.
- **On Colab:** a Tesla T4; the notebook's own torchao cell removed Colab's old torchao, so E-038 did not come back; `run.py` took 586.5 s for 788 steps; validation loss 0.146054 at the base, 0.145989 at the end (history 0.146004, 0.145990, 0.145976 at steps 250, 500, 750).
- **The drop:** the zip was copied unchanged into `.\imports` at 13:04:52. `beat` picked it up at 13:05:58 (its first scan after the file was stable), moved it to `processing\`, and started import `job_0295` with `source: "drop_folder"`; its activity log says "Picked up from the drop folder: rr_ac4812cb8c21-output.zip".
- **The import:** all eight checks passed; at 13:06:47 the run was `imported` as `mv_3fef6e76d53e` in "Stable Diffusion 1.5 · LoRA · coco1k" (parent `mv_8978bead84d2`), tagged *remote* with "Tesla T4"; validation loss measured here **0.145681** against the T4's 0.145989 (rule 13: not required to match). At 13:07:34 the file was in `done\`.
- The run had been `refused` before (my test drop on 2026-12-09 with an extra `notes.txt`); a refused run takes a new drop, as Addendum A intends.

**What this settles:** IMG-1.4.AC2's owner run, and with it M14b's S-16b. From the export screen to a registered version, the owner's steps were: download two files, put the zip in Drive, *Run all* on Colab, and put the result in `.\imports`.

**Not measured:** a Colab disconnect and the notebook's `RESUME` cell; Kaggle (no notebook there, by Addendum A).
