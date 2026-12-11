# M14b — the Colab notebook and the drop folder (SCR-04 export, SCR-11 *Import LoRA…*, SCR-09 bundle mode) — Gate 3 comparison

| | |
|---|---|
| Mockup | [`screens/M14b-sheet_v1.html`](../screens/M14b-sheet_v1.html) frames A–D, G2 approved 2026-12-09 |
| Built | `frontend/src/screens/job/BundleView.tsx` (export view), `frontend/src/screens/models/ImportDialog.tsx`, `frontend/src/screens/build/LoraRun.tsx`, `frontend/src/api/bundles.ts`, `frontend/src/styles/scr11models.css` (three rules on tokens). Backend: `GET /bundles/{id}/colab.ipynb`, `GET /remote-runs`' `importing` and `drop_folder`, `beat`'s pickup (ADR-0027 Addendum A, as built) |
| Checked | 2026-12-09, live at 1440 × 900, dark, on the real stack rebuilt from `m14b-colab-notebook`: a fresh coco1k bundle `rr_ac4812cb8c21` (export `job_0283`); a deliberately wrong result (a zip holding `notes.txt`) saved twice into `.\imports` and picked up by `beat` (`job_0284`, `job_0285`, both refused as `unexpected_file`; the files then deleted) |
| Status | **Approved by the owner, 2026-12-09**, with the four listed differences and the *Not seen live* list |

## Seen live

| What | Dark | Light |
|---|---|---|
| SCR-04, the export done (frame A): *Colab notebook* beside the primary *Download bundle*; the next step naming `rr_ac4812cb8c21-output.zip`, `.\imports` with its copy button, then *Models → Import LoRA…*; *On Colab, with the notebook* first ("T4 · about 10–15 min", the four steps), *On Kaggle* second ("about 8 min"); the scan note naming the notebook | yes | no |
| The notebook itself, fetched by the button's link: `200`, `application/x-ipynb+json`, named `rr_ac4812cb8c21-colab.ipynb`, `gpuType` T4, one text cell and the seven code cells of frame D in order | yes | — |
| The drop folder with the real `beat`: the file seen, taken on the next scan (within a minute), the import job queued with `source: drop_folder`, the file in `processing\`, then in `refused\` with `<name>.txt` ("Refused: unexpected_file …", "What to do: …") once the job ended | yes | — |
| SCR-11 *Import LoRA…* (frame B): the intro with the drop folder and its copy button; a pickup in progress, "Importing from the drop folder: rr_ac4812cb8c21-output.zip · check 1 of 8", the job's link and no upload button; then the refused dropped file, "The dropped file was refused: unexpected_file. … It is in .\imports\refused\ with the reason beside it.", with *Upload again* | yes | no |
| SCR-09 *Kaggle/Colab bundle* (frame C): "…with a Colab notebook that runs every step"; "Bring the result back through .\imports or Import LoRA…"; the waiting link | yes | no |

## Not seen live (covered by Vitest and integration tests only)

- SCR-09's line while a pickup runs ("one is being imported from the drop folder (rr_…, job_…)"): the pickup ran while the dialog was open, not SCR-09.
- A real result picked up and imported (`done\`): `test_IMG_1_4_AC2_the_round_trip_through_the_drop_folder` on the card, and S-16b with the owner's Colab run.
- The notebook running on Colab: S-16b.
- Light theme: the changes are text and one button in existing components, on the same tokens.

## Found while checking, fixed

- **The dialog did not see a pickup that started after it opened:** it refreshed only while an import was running, so a dialog opened before the pickup stayed on its first answer. It now looks again every 5 s while open (and every 2 s while an import runs). Seen live after the fix: the second pickup appeared within seconds.

## Differences from the mockup, for sign-off

1. **SCR-09's *Bundle* card** keeps its built estimate, "Training on a T4 · about 7 min 53 s" (training only, from the step count), where frame C drew "about 10–15 min". The export view's Colab card shows "about 10–15 min" (with the install and SD 1.5's download), as drawn.
2. **The drop folder's path** comes with `GET /remote-runs` (`drop_folder`), not `GET /settings` as the sheet's region notes said (ADR-0027 Addendum A, *As built*). Nothing on screen differs.
3. **An upload's import** also shows in the dialog while it runs ("Importing the upload · check n of 8", no upload button), not only a pickup: the same rule, so a second upload cannot start a second import.
4. **The job link** in a pickup row reads the job's ID, underlined, with "Open the import job …" as its accessible name.
