# SCR-12 Auto mode and attached images — Gate 3 comparison

| | |
|---|---|
| Mockup | [`screens/SCR-12auto_v1.html`](../screens/SCR-12auto_v1.html), G2 approved 2026-12-01 |
| Built | `frontend/src/screens/chat/auto.tsx`, `ChatScreen.tsx`, `frontend/src/api/chat.ts`, `frontend/src/styles/scr12.css`; the API and the router behind them (ADR-0025) |
| Checked | 2026-12-01, live at 1280 × 800 and 1024 × 700, with the real router, Qwen3-1.7B, Florence-2 and coco10k's CLIP vectors |
| Status | **Approved by the owner, 2026-12-01** |
| Not in this gate | The assistant's look-ups (mockup frame B): its backend is not built yet, so neither is its part of the screen |

## Seen live

| What | Dark | Light |
|---|---|---|
| Empty, with the four modes | yes | yes |
| *Sources* open, the latest preselected; `Esc` closes it | yes | yes |
| A RAG answer: route line, citations, footer with the time to choose | yes | no |
| Loading the LLM after the route is known | yes | no |
| An image attached, described by Florence-2, its thumbnail kept | yes | yes (stored) |
| An image refused before sending (`scan.tiff`) | no | yes |
| Image search from *Auto* | yes | no |
| `route_unavailable` with *Ask the LLM instead*; pressed, the LLM answered ("Bonjour.") | yes | yes (not pressed) |
| RAG's passages with no answer, naming the job; `gpu_busy` for the LLM. The GPU lease was held by a stand-in for `job_0181/refine` | yes | yes |
| *Answer with…* open | yes | no |
| `Alt+3` and `Alt+1` change the mode | yes | – |
| 1024 px: nothing overflows | yes | no |

## Not seen live (covered by Vitest only)

- "Choosing…", which lasts about 20 ms, and "Describing the image…".
- The LLM answering instead of RAG, the router unavailable, and an answer that failed part-way.
- `image_required` and its *Attach image*; choosing a file through the system's dialog (the test set the file on the input); paste; dropping a file, with its "Drop the image" state; *Remove*.
- *Answer with…* picking a mode; *Retry* on an image answer.
- A screen reader.

## Contrast (measured live, on the states seen)

Lowest: 5.54:1 dark (citation numbers and the job link), 5.20:1 light (the route line's reason). *Sources* 5.63:1 light. The menu measured in dark only. The attached-image row and its error in dark, and the drop state, were not measured.

## Found and fixed at this gate

1. **The chosen mode was not shown.** SCR-12 never had the pressed style of the approved mockups, since M12. Added.
2. **The empty state left a gap** above the four boxes (a minimum height).
3. **A 47 KB image read "0.0 MB".** Sizes under 1 MB are in KB.
4. **A thumbnail that loaded late pushed the answer below the fold.** Its size is now given, and the conversation scrolls when the route, details or an error arrive.
5. **The passages had no *Retry***, which the mockup has.

## Differences from the mockup, for sign-off

1. **The passages' notice** starts with the API's own sentence ("The GPU is in use by job_0181/refine. The LLM needs the GPU and does not run on the CPU."), then "These are the passages found; no answer was written."
2. **The passages' footer** has both *Retry* and *Answer with…*; the mockup has *Retry* only.
3. **A refusal** keeps the approved layout with the suggested action as a second line, which the mockup leaves out.
4. **An index that cannot be read for another reason** (the embedder not pulled) gives that reason instead of "No index could be read".
5. **The captioner's wait** reads "Describing the image… The first one after a pause loads Florence-2, which takes a few seconds." The mockup's "the LLM was unloaded first" is not known to the screen.
6. **RAG's footer** keeps its index version, as in manual mode.
7. **The route line's tooltip** (the runner-up) is the browser's own.
8. **The *Answer with…* shortcuts** use the app's menu style with key boxes.

## Screenshots (in `SCR-12auto/`)

The browser pane captures the 1280 × 800 page at 800 × 500.

| File | What it shows |
|---|---|
| `empty-dark`, `sources-dark`, `refused-sources-light` | Empty; *Sources* open; an image refused |
| `loading-llm-dark`, `rag-dark` | A RAG answer, loading and done |
| `attached-dark`, `caption-unavailable-dark`, `caption-unavailable-light` | An image attached (before fix 3), described, then a translation refused |
| `passages-gpu-busy-dark` (before fix 5), `passages-gpu-busy-light`, `answer-with-dark` | The GPU held by a job; the menu |
| `images-dark`, `images-1024-dark` | Image search from *Auto*, at 1280 and 1024 px |
| `ask-llm-instead-dark` | After *Ask the LLM instead* |
