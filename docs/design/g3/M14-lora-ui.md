# The LoRA screens (SCR-04 fine-tuning, the drawer, SCR-09, SCR-11) — Gate 3 comparison

| | |
|---|---|
| Mockups | [`screens/SCR-04finetune_v1.html`](../screens/SCR-04finetune_v1.html) frames A–D and H; [`screens/M14-sheets_v1.html`](../screens/M14-sheets_v1.html) frames A–D and F; both G2 approved 2026-12-04 |
| Not built yet | The export and import jobs (SCR-04 frames E–G), SCR-09's *Kaggle/Colab bundle* mode (sheet C), *Import LoRA…* and its dialog (sheet E): they need IMG-1.4's backend (`POST /bundles`, `remote_runs`), which comes next |
| Built | `frontend/src/screens/build/LoraRun.tsx`, `TrainDrawer.tsx`, `RunScreen.tsx`; `frontend/src/screens/job/LoraView.tsx`, `JobScreen.tsx`, `jobs.ts`; `frontend/src/screens/models/ImgReport.tsx`, `LineageScreen.tsx`, `VersionDrawer.tsx`, `ModelsScreen.tsx`, `parts.tsx`; `ChatScreen.tsx` (`?lora=`); styles in `drawer.css`, `scr04.css`, `scr09.css`, `scr11.css`, `scr11models.css`. Backend: `stratal.image.lora_estimate`, `POST /jobs/validate` for `lora`, `GET /config/schemas/lora`, `GET /jobs/{id}/samples` and its PNGs, `main_metric_name`, `adapters` on `GET /pretrained-models`, `building` on a version's reports, the base's samples at step 0 |
| Checked | 2026-12-04, live at 1280 × 860–900 and 1024 × 860, dark and light, on the real coco1k LoRA run `job_0235`, its adapter `mv_0f9312383fca` and its report 28 |
| Status | **Approved by the owner, 2026-12-05**, with the eleven listed differences and the *Not seen live* list |

## Seen live

| What | Dark | Light |
|---|---|---|
| Drawer step 2 on coco1k's split: Network and Classical greyed with their reasons, *Image LoRA (SD 1.5)* chosen, *Set up the run* | yes | no |
| SCR-09 *New LoRA run*: Model facts (1.59 M trainable at rank 8), Data (788 train, 64 validation), the form, *Advanced* closed with its values, *Where to train*, the estimate (3.3 GB under the 5.1 GB cap, 788 steps, about 7 min 56 s, "cached already (149 MB, reused)"), *Start run* | yes | no |
| SCR-04 on `job_0235`: the result card (registered adapter, *Open on Models*, *Generate with this LoRA*), "Before/after report built", the `encode` and `lora` segments, six tiles, the validation loss with the base dashed, the noisy training loss, samples at step 788 with the slider | yes | yes |
| SCR-04 at 1024 px: tiles in two rows of three, samples under the charts | no | yes |
| `/models`: "val loss 0.1454" as the LoRA lineage's metric; SD 1.5's row "used by 1 adapter" (and Qwen3's bf16 base by its QLoRA) | yes | no |
| The LoRA lineage page: "LoRA rank 8 on sd-1.5@451f4fe", *Delta weights* with *here*, val loss, the base row "2.0 GB · shared", the *Generate* card | yes | no |
| The version drawer: trained here, the delta, validation loss against the base's, the before/after report (two tiles, the measure toggle, the interval, 119 / 22 / 55 of 196 pairs, both distributions, the grid), *Generate with this LoRA* | yes | no |

## Not seen live (covered by Vitest or the API tests only)

- A run in progress (frame A while training), the encode stage of a first run (frame B), paused, and out of memory (frame D): **the GPU is not visible to WSL right now** (`nvidia-container-cli: WSL environment detected but no adapters were found`), so nothing could run on the card. `deriveLora`, the progress line and the out-of-memory suggestion are covered by `LoraView.test.tsx`.
- The base's samples at step 0 (needs a new run): the slider's first stop on `job_0235` is its only sample step, 788.
- The drawer with SD 1.5 missing, a refused field on SCR-09, the out-of-memory restart's callout: `LoraRun.test.tsx`.
- The report's *not built*, *building* and error states.

## Differences from the mockups, for sign-off

1. **Trainable parameters are 1.59 M at rank 8, not 3.19 M.** The mockups' figure was a guess; 1,594,368 is what `job_0235` reported. The adapter (fp32) is 6.4 MB either way.
2. **Lineage names:** new LoRA lineages are named "SD 1.5 · LoRA · <dataset>" by the stage (as SCR-04's mockup wrote). The coco1k lineage keeps "Stable Diffusion 1.5 · LoRA · coco1k", the name it was created with. The sheet's decision 4 assumed the long name was the rule; it is not.
3. **The estimate's VRAM lines** are "SD 1.5 UNet, fp16", "LoRA and 8-bit AdamW", and "Activations, the sample step, CUDA context" (the rest of the measured 3,400 MiB estimate), where the mockup split activations and the context. Nothing measures them apart.
4. **The Data card** says "captions from the label stage" instead of naming the captioner, which the version does not record.
5. ***Kaggle/Colab bundle*** is shown but disabled, titled "Kaggle/Colab bundles arrive with IMG-1.4", until the bundle backend exists.
6. **SCR-04's validation-loss tile** shows the base's value without the difference (it did not fit at 1280 with the sidebar); the difference is in its tooltip and the chart.
7. **The samples' viewer** is a dialog with the image and its prompt, without *Download* (a sample is not a generation).
8. **The base row's val loss** on the lineage page is "—": the pulled base has no metrics of its own; each adapter's drawer shows the base's validation loss on its split.
9. **The version drawer** keeps its config block (as built) instead of the mockup's *Config* button.
10. **The before/after header** reads "98 test captions × 2 seeds" from the report (coco1k has 98 test rows), and the pairs count is 196.
11. **ADR-0026 rule 16 amended** to write the base's samples at step 0, which the approved slider needs (recorded in the ADR's *As built*).

## Accessibility

- The drawer's kind cards stay one radio group; the greyed LoRA card's reason and command are read with it; the copy button says what it copies.
- The sample slider is an `input type="range"` with `aria-valuetext` ("step 0, the base", "step 788"); each image's alternative text is its prompt and step.
- Charts have a table view (click or `Enter`); the base is named in the key and drawn dashed. The report's distributions are hatched and filled, with a hidden table of the bins.
- Light theme: the new text uses `text-primary` and `text-secondary` on surfaces and the existing tinted callouts, whose contrast was checked at earlier gates. Not measured again here.
