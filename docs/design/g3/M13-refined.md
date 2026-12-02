# M13: refined captions, the caption comparison, the refine switch, the assistant's look-ups — Gate 3

| | |
|---|---|
| Mockups | [`screens/M13-sheets_v1.html`](../screens/M13-sheets_v1.html) (SCR-03, SCR-06), G2 approved 2026-12-01; [`screens/SCR-12auto_v1.html`](../screens/SCR-12auto_v1.html) frame B (the assistant), G2 approved 2026-12-01; SCREENS.md v7 §3d (SCR-02's switch, no mockup of its own) |
| Built | `frontend/src/screens/version/Refined.tsx`, `report/CaptionReport.tsx`, `datasets/StartPipelineDrawer.tsx`, `chat/assistant.tsx`, `styles/refined.css`, `styles/scr12.css`; behind them `stratal.eval.caption_report` |
| Checked | 2026-12-01, live, in headless Edge at 1440 × 900 and 1024 × 768, every capture at full size |
| Status | **Approved by the owner, 2026-12-02** |

**What was real and what was not.** The images, the captions (Florence-2), the refined captions (Qwen3-1.7B), the CLIP scores, both means and the distributions are real: 120 images copied from coco1k into a check dataset, `m13-check`. `refine_items` and `compare_captions` are not written, so the workers ran for an hour with stand-ins: a loop without retries that also marked every 40th caption as failed, and a comparison whose **interval and higher/same/lower counts are placeholders**. The workers are back to normal: building a comparison now fails and names the missing unit.

## Seen live

| Screen | What | Dark | Light |
|---|---|---|---|
| SCR-03 | A refine version: tiles, lineage, both captions, "not refined" | yes | yes |
| SCR-03 | The row drawer with both captions and the fields | yes | yes |
| SCR-03 | The row drawer of a row that was not refined, with its reason | yes | yes |
| SCR-03 | 1024 px: nothing overflows | no | yes |
| SCR-06 | The comparison, upper half | yes | yes |
| SCR-06 | The largest changes, all twenty | yes | yes |
| SCR-06 | No comparison yet; *Build* pressed, the job followed, the report shown | yes (not pressed) | yes |
| SCR-06 | Building ("Stage caption_compare started") | yes | yes |
| SCR-06 | Failed, with the job's reason | yes | yes |
| SCR-06 | 1024 px: nothing overflows | no | yes |
| SCR-06 | A change opened with `Enter`: SCR-03 on that image | yes | – |
| SCR-02 | `refine` off | yes | yes |
| SCR-02 | `refine` on, its settings open | yes | yes |
| SCR-02 | The switch with `Space`, twice: the focus stays on it | yes | – |
| SCR-12 | Look-ups folded and opened, columns in order | yes | yes |
| SCR-12 | An unverified number (the LLM's own mistake, not staged) | yes | yes |
| SCR-12 | A dataset that is not clear: the question and its candidates | yes | yes |
| SCR-12 | "Looking it up…", the first look-up already under it | yes | no |
| SCR-12 | A fold opened with `Enter`; a model's link opened its version | yes | – |
| SCR-12 | 1024 px: nothing overflows | no | yes |

## Not seen live (covered by Vitest only)

- SCR-06: "Encoding captions 640 of 983" (the captions were encoded in 2 s or cached); `no_image_embeddings`; a report that cannot be read; opened on a version of another stage; an interval that contains 0; a positive difference.
- SCR-03: a split version after `refine`; the *More* menu's *Compare the captions* at 1024 px; a semantic cluster's drawer on a refine version.
- SCR-02: a whole folder-to-refine run started from the drawer (the runs were started through the API); a setting refused by the API.
- SCR-12: a look-up that failed; more than one look-up in an answer; studies' links; an unverified ID.
- A screen reader; `Tab` order through the new parts.

## Contrast (measured live, solid backgrounds)

Lowest 4.65:1: the error badge on SCR-06's failed state, dark (an existing component). Elsewhere: SCR-03 5.15 dark, 5.20 light; its drawer 5.15 and 5.63; SCR-06 5.63 and 5.20; SCR-02's drawer 5.15 and 4.84; SCR-12 5.63 and 5.20. The chart bars and the dashed lines were not measured.

## Found and fixed at this gate

1. **The columns of a stored look-up were in no order** (rows first, version fifth): JSONB keeps no key order. The columns are now sent as a list.
2. **An ID in the answer was drawn between backticks**, the model's code marks; and "Job_0179" at the start of a sentence was not a link.
3. **The building state's progress bar was a vertical line.**
4. **The bars of one bin were as far apart as two bins**, so which raw bar went with which refined one could not be read. The gap between bins is wider.
5. **"Images" and "Share" stood left of their numbers.**
6. **The row drawer gave the CLIP score twice.**
7. **The refine switch lost the keyboard focus** when pressed, since the row is drawn anew.
8. **An answer stored before fix 1 crashed the conversation**, having no list of columns.
9. Found while testing: the drawer described `refine` with `transform`'s words ("runs on the raw version once it exists") since the stage was registered.

## Differences from the mockups, for sign-off

**SCR-03.** (1) The existing columns stay, with *Refined caption* after *Caption*; the mockup's table, with a drawer open, shows three. (2) The status buttons and the row-key search stay as they are. (3) *Start a review* stays the primary button, and *Train a model…*, *Open job* and *Copy ID* stay, so the line under the title wraps. (4) The refine tiles take the place of the status tiles; the semantic-cluster tile is on the filter version. (5) *Speed* is before *Model*, which keeps the wide tile. It includes loading the LLM. (6) The drawer is the app's own, over the page, with its other fields below.

**SCR-06.** (7) The raw tile says "the captioner's captions" instead of naming Florence-2, which the report does not record. (8) The distribution shows the bins in use, 0.015 wide, not a fixed 0.18 to 0.42. (9) *Building* has no "about 14 s left"; it has a progress bar and the job's link. (10) The failed state is the job's failure, with *Retry* and the job's link.

**SCR-02.** (11) Off, the row has the switch where the others have *Stop after*; on, the switch is beside the name and the row works like the others.

**SCR-12.** (12) All look-ups start folded; the mockup has the first one open. (13) A table shows every column of the look-up, the dataset's too. (14) A dataset that is not clear reads "not looked up · 3 candidates". (15) The answer repeats the API's question word for word: "Which dataset? No dataset was named; with a v1 there are …".

## Seen about the models, not the screens

- **Refining lowered the CLIP score on these 116 images: 0.305 to 0.296 on average.** The refined captions repeat the subject as an attribute ("group of people, group of people"), lose nouns ("next to a black car" became "next to"), and still say "photo" where the caption does not.
- **The check does not see a wrong claim made of right parts.** Asked for m13-check's versions, the assistant called the oldest one "the latest"; the ID is in the look-up, so nothing was marked. The table beside it has the order.
- **"Which settings did job_0179 use?" was routed to RAG**, not to the assistant: for the router's tuning.

## Screenshots (in `M13-refined/`, 1440 × 900 unless the name says otherwise)

`03-dark`, `03-light`, `03d-dark`, `03d-light` (drawer), `03n-light` (not refined), `03-1024-light`, `06-dark`, `06-light`, `06b-dark` (largest changes), `06none-light`, `06build-dark`, `06build-light`, `06fail-dark`, `06-1024-light`, `02off-dark`, `02on-dark`, `02on-light`, `12look-dark`, `12a-light`, `12u-dark`, `12u-light`, `12b-dark`, `12b-light` (not clear), `12-1024-light`.
