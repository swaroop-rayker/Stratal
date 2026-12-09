# SCR-12 Generate and Auto's hand-off — Gate 3 comparison

| | |
|---|---|
| Mockup | [`screens/SCR-12generate_v1.html`](../screens/SCR-12generate_v1.html), G2 approved 2026-12-04 |
| Built | `frontend/src/screens/chat/generate.tsx`, `ChatScreen.tsx`, `auto.tsx`, `frontend/src/api/chat.ts`, `frontend/src/styles/scr12.css`, three icons in `frontend/index.html`; the backend of ADR-0026 rules 1–8 and 26–31 (`af73c71`, `7a782ee`) |
| Checked | 2026-12-04, live at 1280 × 900 and 1024 × 720, with the real SD 1.5 on the card (`job_0223`, `job_0224`) and the real router |
| Commit | `198fb9e` |
| Status | **Approved by the owner, 2026-12-04**, with the six listed differences and the *Not seen live* list |

## Seen live

| What | Dark | Light |
|---|---|---|
| Empty chat with the fifth line; five modes, *Search images* renamed | yes | no |
| *Generate* chosen: the 1–4 count, *Settings…*, "512 × 512", the placeholder | yes | yes |
| Loading SD 1.5, the empty frames, *Stop* | yes | no |
| Progress "2 images · step 25 of 25" with its bar | yes | no |
| Two finished images with seeds, *Download*, *Again*, *Use seed*; the footer | yes | yes |
| *Settings…* open: focus in the negative prompt, the LoRA list "None · no LoRA of SD 1.5 trained yet", *Reset*; `Esc` closes it | yes | yes (for contrast) |
| The viewer: full size, seed, *Download*, *Close*; `←` `→` between a request's images | yes | no |
| *Auto* → *Generate*: route line, loading, the image, *Answer with…*, the *Search instead* offer | no | yes |
| 1024 px: only the chosen mode labelled, the images' actions as icons, images at 256 px | no | yes |

## Not seen live (covered by Vitest only)

- *Again*, *Use seed* and *Search instead* pressed; *Generate instead* on a search answer.
- A stopped batch ("Stopped at step 11 of 25. No image was kept"); `gpu_busy` from another job; SD 1.5 not downloaded; a refused LoRA; out of memory. Their shapes are the approved refusal and note.
- The deletion dialog's "with 2 generated images (2.0 MB)".
- A LoRA in the list: none is trained yet (the LoRA backend comes next).
- A screen reader.

## Contrast (measured live)

Lowest 5.63:1 in both themes: the seed label, "512 × 512", the shortcut hint, and in light the popover's hints and fixed line. Everything else 7.77:1 or more. The viewer was not measured.

## Found and fixed at this gate

1. **The GPU banner named the person's own generation** ("The GPU is in use by job_0223 (generate)") while it ran. The job of the answer being made, and any `generate` job while one streams, no longer count. A test keeps it so.
2. **`←` `→` did nothing in the viewer:** focus is on *Close*, outside the element that listened. They now work wherever focus is in the viewer.
3. ***Download* was underlined** as a link; it now looks like the button it stands for.
4. **The footer's VRAM peak came before *GPU*;** it is now last, as in the mockup.
5. **At 1024 px a single image filled the column;** images stay at most 256 px and shrink only when four do not fit.

## Differences from the mockup, for sign-off

1. ***Stop* keeps the app's approved style** (the default button with the stop icon, as for an LLM answer since M12), not the mockup's red outline.
2. **The loading line** reads "Loading SD 1.5 (fp16)…" and "The model is loaded for each request, so the first image takes a few seconds more."; the mockup has a shimmer bar beside it. The live cold start was 35.3 s once (the weights read from disk after a restart) and 9.8 s the next time.
3. **The progress line has no "≈ 2 s left":** the stage reports steps, and the time left over 25 short steps jumped about; it was left out rather than shown wrong.
4. ***Use seed* wraps under the seed** when a seed is long (ten digits), as the mockup allowed after its own fix; with short seeds all three actions sit on one line.
5. **The *Settings…* button shows a dot when a setting differs from the default,** as the review list said, though the mockup frame did not draw it.
6. **The footer of an *Auto* answer** also has *Answer with…*, as every *Auto* answer does.

## Screenshots

Not saved as files this time: the comparison was made in the browser pane during the session (dark at 1280, light at 1280 and 1024). They can be retaken on request.
