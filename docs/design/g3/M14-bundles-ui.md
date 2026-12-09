# The bundle screens (SCR-04 export and import, SCR-09 bundle mode, SCR-11 Import LoRA…) — Gate 3 comparison

| | |
|---|---|
| Mockups | [`screens/SCR-04finetune_v1.html`](../screens/SCR-04finetune_v1.html) frames E, F and G; [`screens/M14-sheets_v1.html`](../screens/M14-sheets_v1.html) frames C and E (the dialog); both G2 approved 2026-12-04 |
| Built | `frontend/src/screens/job/BundleView.tsx`, `JobScreen.tsx`; `frontend/src/screens/build/LoraRun.tsx`; `frontend/src/screens/models/ImportDialog.tsx`, `ModelsScreen.tsx`, `LineageScreen.tsx`, `VersionDrawer.tsx`; `frontend/src/api/bundles.ts`; three icons in `frontend/index.html` (package, upload, dashed circle); styles in `scr04.css`, `scr09.css`, `scr11models.css`. Backend for them: `GET /jobs/{id}/smoke.png`, `remote_run_id` on versions, the import job's dataset name |
| Checked | 2026-12-05, live at 1280 × 900, dark, on the real coco1k bundle `rr_e8173bfc2db4`: its export `job_0238`, a refused upload `job_0239` (the tiny model's result: `shape_mismatch`) and a real result imported `job_0240` (`mv_ebf1136ebd50`; trained by the bundle's own `run.py` on this laptop, offline) |
| Status | **Approved by the owner, 2026-12-05**, with the six listed differences and the *Not seen live* list |

## Seen live

| What | Dark | Light |
|---|---|---|
| SCR-04, the export done (frame E): the bundle card (69.2 MB, 788 + 64 images, SHA-256 and remote run with copy buttons, *Download bundle*), the next step linking to *Import LoRA…*, the Kaggle and Colab steps, what it holds, the scan | yes | no |
| SCR-11 `/models`: *Import LoRA…* with its waiting count; the dialog (frame E) with the waiting bundle and *Upload output.zip* | yes | no |
| SCR-09 *Kaggle/Colab bundle* (frame C): the where card, the *Bundle* card (about 70.3 MB, about 12 s, about 7 min 53 s on a T4), *Export bundle* | yes | no |
| SCR-04, an import refused (frame G): the refusal naming `shape_mismatch` with *Upload another output.zip*, five checks passed, the failed one with its reason, two not reached | yes | no |
| SCR-04, an import done (frame F): all eight checks passed with what each found, the smoke image, the registered adapter "trained remotely" with both validation losses and the GPU, the before/after report building | yes | no |
| SCR-11: the version's *remote* tag; the drawer's "remotely on a … · rr_…", "0.1454 reported · 0.1452 here · base 0.1455", the report building | yes | no |

## Not seen live (covered by Vitest only)

- The export job while running (the generic progress line, as approved) and the import job while checking (a spinner on the current check).
- An upload's progress bar and a refusal the upload itself reveals (an oversized or empty body), in the dialog; the dialog with nothing waiting.
- Light theme and 1024 px for these views: their styles use the same tokens and the light-theme mixes of SCR-04's other panels.

## Differences from the mockups, for sign-off

1. **SCR-04's export card** shows the image counts and the total size; "What it holds" lists the groups without per-group bytes (the job records only the total).
2. **The refusal** in frame G replaces the generic failure panel for an import, and the header has no *Retry* on a refused import: its upload is deleted, so *Upload another output.zip* is the way on.
3. **The remote tag** on the lineage page reads *remote* (the GPU's name is in the version drawer), not *remote T4*: the versions list does not carry metrics.
4. **SCR-09's bundle sizes** are estimates from the real coco1k bundle (85 KB and 14 ms an image) and the T4 time from 0.6 s a step; without SD 1.5 on this laptop the estimate (and so the sizes) cannot be made and shows "—".
5. **The dialog's upload** opens the browser's file picker from *Upload output.zip*; the import job's page opens once the upload is queued.
6. **The import's header** now names the dataset (the job records it from this change on; `job_0239` and `job_0240` predate it and show "–").

## Accessibility

- The checks are an ordered list, each with an icon and its state in words; the list is `aria-live="polite"` while checking; a refusal is `role="alert"`.
- *Download bundle* names its size; the copy buttons say what they copy and announce "Copied".
- The upload's progress is a `progressbar` with its value; a refused upload is `role="alert"` on its row.
