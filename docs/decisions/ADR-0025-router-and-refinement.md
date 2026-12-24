# ADR-0025 — Router, fallbacks, tools and caption refinement

**Status:** Accepted by the owner on 2026-12-01, as proposed, with its SPEC rows and the LangGraph download ("Approved, all three"; M13). It applies the M13 kickoff decisions K1 to K9 ("Approve all", 2026-12-01). QLoRA (K10) is M13b's and gets ADR-0014 Addendum B. The phase-3 plan called this ADR-0023; that number went to streaming training. Builds on [ADR-0006](ADR-0006-gpu-ownership-and-vram-policy.md), [ADR-0016](ADR-0016-inference-service.md), [ADR-0021](ADR-0021-llm-serving.md) and [ADR-0022](ADR-0022-corpora-and-retrieval.md); amends ADR-0021 rules 1, 2 and 5.

## Context

- **What is required:** LLM-3.1 (a LangGraph router; at least 90 % of 50 labelled requests), LLM-3.2 (a failure gives a clear error or an alternative), LLM-4.1 (P2: read-only tools), LABEL-1.6 (captions refined into a schema, the raw one kept), LABEL-1.7 (P2: CLIP of raw against refined), MON-3.1's Inference row.
- **What exists:** one LLM, reachable only from `inference`; captioners that run only in the `label` job; no image generation or translation before phases 4 and 5.
- **What is in the way:** one GPU job at a time; `api` has reached its 400 MiB limit; `inference` holds one GPU model; an LLM reload takes 4–9 s.
- **Spike [S-13](../spikes/S-13-router.md):** embeddings and the LLM classify about equally well on SPEC's five routes (46 and 47 of 50 on the dev set); embeddings need 18 ms and no GPU.

## Decision

### The router (LLM-3.1)

1. **A LangGraph graph in `inference`** (K1), not in `api` as the phase-3 plan said. `api` still stores messages and relays the stream. LangGraph joins the `gpu` extra, and the `dev` group for types and tests; `api` does not import it.
2. **The graph chooses and starts an answer; it does not carry tokens.** Nodes: `classify`, one per route, `fallback`. A route node calls the existing service (`LlmAdapter.start`, `RagService.start`, `ImageSearch.search`, the captioner, the assistant) and puts its event iterator, or its error, in the state. Conditional edges on an error lead to `fallback`. The iterator is streamed as today, so *Stop* still closes the chain. No checkpointer and no memory: the conversation is in PostgreSQL.
3. **Routes:** SPEC's `llm`, `rag`, `image_gen`, `captioner`, `translator`, plus `images` (image search, SCREENS.md point 8d) and `assistant` (LLM-4.1). An attached image goes to `captioner` by rule, before classification.
4. **The classifier is nearest-centroid over bge vectors** (K2, S-13), on the CPU, with no GPU and no lease. Its examples are the dev set, embedded at first use. Examples and rule may change on the dev set until they are frozen (rule 6). *Amended 2026-12-02, the owner ("Three centroids"):* each route has three centroids, found by a deterministic spherical k-means over its examples, and a route scores as its most alike centroid (S-13, addendum).
5. **The result is shown, not hidden:** a `route` event comes first, with the route, what chose it (`rule` or `classifier`), and the runner-up.
6. **The test set is the owner's 50 requests**, 10 per SPEC route, of which 5 `captioner` requests have no image. They stay outside the repository, unread by the agent, until the router is frozen. The order is:
   1. the owner records the file's SHA-256;
   2. the router is frozen in a commit;
   3. the test runs once, and the result is recorded whatever it is;
   4. the file is committed.

   Below 45, that file joins the dev set and the owner writes a new one. `images` and `assistant` get 10 requests each, reported apart. Accuracy without the image-rule requests is reported beside the 50.

### Fallbacks (LLM-3.2, K7)

7. **Before the first token only.** After it, the partial answer is kept with the error; there is no switch mid-answer. Every fallback is named in the answer and stored.

| Failure | Answer |
|---|---|
| `image_gen`, `translator` | `route_unavailable` (501), naming the phase; the UI offers *Ask the LLM instead* |
| `captioner` with no image | `image_required` (422) |
| RAG: no index, or the embedder is missing | the LLM alone, and it says so |
| RAG: below the abstention threshold | an abstention. It is not a failure, so no LLM (LLM-2.3) |
| RAG in *Auto*: the LLM is down or the GPU is busy | the retrieved sources with no written answer |
| LLM down, timed out, out of VRAM, busy | its existing error; there is no second LLM |
| Captioner: GPU busy, out of VRAM, not pulled | its error. No fallback to BLIP: its 1.9 GB file does not fit `inference` |
| The classifier fails | `llm`, marked "router unavailable" |
| `inference` down | `dependency_unavailable` |

### The captioner in chat (K4, K5)

8. **Florence-2-base in `inference`, on the GPU,** through the VRAM manager, as the service's one GPU model. The LLM or a `/predict` model is unloaded first, with the unload verified; it is released after 60 s idle or when a job waits, as the LLM is. While a job holds the lease the request gets `gpu_busy`. It describes an image; it does not answer questions about one, and the answer says so.
9. **An attached image is not stored.** The request carries it (JPEG, PNG or WebP, at most 8 MB, decoded with `/predict`'s guards). Only a thumbnail of at most 256 px is kept, in the message. A blob would belong to no manifest, so the purge sweep (ADR-0024 rule 7) would delete it.

### The assistant (LLM-4.1, P2)

10. **Six fixed, read-only tools:** `list_datasets`, `list_versions`, `best_model`, `get_run`, `get_config`, `list_studies`. Each is one typed query in a `READ ONLY` transaction with a 2 s timeout, at most 20 rows, at most 1,500 tokens of result. At most 3 calls per answer. No SQL from the model, and no tool that starts, changes or deletes.
11. **The answer is checked, not trusted.** Tool calls and results are streamed (`tool` events), shown under the answer and stored. A number or ID in the answer that is in no result is marked `unverified`.
12. **Names:** "v3" of a dataset is its third split version by creation time; "F1" is `test_macro_f1`. An unnamed or ambiguous dataset returns the candidates, and the answer asks.

### Caption refinement (LABEL-1.6)

13. **An optional stage, `filter → refine → split`**, on the `gpu` queue, like `transform` (only when the request configures it). Pipelines without it are unchanged and keep their version IDs.
14. **Schema** (Pydantic, extra fields forbidden): `subject` (1–80 characters), `attributes` (up to 8, 40 characters each), `setting` and `style` (up to 80, may be empty). Ollama's output is constrained to it, then validated. A fixed template joins the fields into `refined_caption`.
15. **Rows:** new nullable manifest columns, appended so earlier version IDs do not change: the four fields, `refined_caption`, `refine_model`, `refine_model_revision`, `refine_reason`. The raw `caption` is not touched. A caption invalid twice stays accepted, with a reason.
16. **Cache:** kind `refined_caption`, keyed by the caption's hash and the parameters (model, revision, prompt, options). It is text-keyed, so it never joins the sweep's image-keyed kinds (E-029). The purge's `ROLE_STAGES["llm"]` gains `refine`.
17. **`worker-gpu` joins the internal `llm` network** and drives Ollama through the same adapter, holding the lease as `job_…/refine` (ADR-0021 rule 1 amended). Chat meanwhile gets `gpu_busy` naming the job.
18. **A killed job must not leave the LLM on the card.** Ollama outlives the job, and the lease is freed when the job dies. So:
    - refine's calls use `keep_alive` 30 s instead of never, and the stage unloads at its end;
    - `inference`, whenever it finds a model in Ollama while nobody holds the lease, takes the lease, unloads, and releases it;
    - `inference`'s start-up clean-up runs only while holding the lease. Today it runs without it and would unload the LLM under a running refine job.

### The comparison (LABEL-1.7, P2)

19. **A `caption_compare` report** on a refine version, on `worker-cpu`. Both captions are encoded by CLIP's text tower on the CPU and compared with the `clip_image_embedding` vectors that exist, so both sides are measured the same way. Text vectors are cached, text-keyed. Shown on SCR-06.

### Storage and messages

20. **One migration:** `chat_messages.mode` and `inference_requests.kind` gain `auto`; `inference_requests` gains `routed_by`, `fallback_from` and `fallback_reason`.
21. **MON-3.1:** a routed request emits "Request r_… → router → captioner", then the existing load and generation messages.
22. **NFR-7:** langsmith's tracing is switched off by environment in the image, and a test runs a routed request with outbound connections refused.
23. **Memory:** limits stay as they are. Peaks of `inference` (LangGraph, the captioner), `worker-gpu`, `worker-cpu` and `ollama` are measured in M13; a peak within 10 % of its limit comes back to the owner.

### Who writes what (ADR-0012)

| Owner 👤 | Contract |
|---|---|
| `refine_items` (LABEL-1.6) | Refine each caption once, in order; commit every `commit_every` results; retry an invalid output once, then record its reason; call `checkpoint` before each caption; on a resume only uncommitted captions are passed |
| `routing_report` (LLM-3.1) | From expected and given routes: total and per-route accuracy, confusion counts, a 95 % Wilson interval |
| `compare_captions` (LABEL-1.7) | From paired scores: means, mean difference with a 95 % interval, how many improved, tied and worsened |

Everything else is the agent's. Stubs, strict expected-failure tests and fakes come first.

## SPEC changes (made 2026-12-01)

| Row | Text |
|---|---|
| CL-20 | §2 gains *Phase-3 slice of phase-5 items*: SCR-12 in manual and *Auto* mode; UI-1.1's test stays owed in phase 5. Accepted with M12's decision 9 on 2026-11-27 but never entered: MILESTONES.md and SCREENS.md cite CL-18, which is streaming |
| OC-13 to OC-15 | M12's decision 11 (NFR-6, LLM-2.1, LLM-2.4 readings), accepted 2026-11-27 but never entered |
| OC-16 | LLM-4.1.AC1's "dataset v3" and "F1", as rule 12 reads them; in the AC, "dataset" stands for a dataset's name |
| OC-17 | LLM-3.1.AC1's 50 requests are over SPEC's five routes; image search and the assistant are reported apart |
| OC-18 | The `phase-3` tag may come before LLM-5.1 (P2), which M13b delivers, as DATA-2.3 moved from phase 1 to M11 |

## New dependency

LangGraph 1.2.22 with 24 packages it needs, 10.0 MB in all, resolved to releases no newer than 2026-11-17: certifi 2026.10.23, charset-normalizer 3.5.2, distro 1.9.0, httpcore 1.0.9, httpx 0.28.1, jsonpatch 1.47, jsonpointer 3.12, langchain-core 1.8.2, langchain-protocol 0.0.21, langgraph-checkpoint 4.3.2, langgraph-prebuilt 1.1.2, langgraph-sdk 0.4.14, langsmith 0.15.0, orjson 3.13.0, ormsgpack 1.13.1, requests 2.34.2, requests-toolbelt 1.0.0, sniffio 1.3.1, tenacity 9.2.1, urllib3 2.8.0, uuid-utils 0.19.0, websockets 17.4, xxhash 4.1.0, zstandard 0.25.0. Licences MIT, BSD, Apache-2.0; certifi and orjson MPL-2.0. From PyPI, no account.

## As built (in progress)

- **2026-12-01, the router.** Importing LangGraph adds 27 MiB to `inference` (rule 23). Live, choosing took 16–23 ms. The packages are pinned in `pyproject.toml` to the releases approved.
- **`AutoRequest` is in `stratal.inference.auto`**, apart from the graph, so the HTTP app does not import LangGraph.
- **The captioner (2026-12-01).** Live: a correct caption, 6–12 s cold and 0.7–0.8 s warm. `inference` held 1,240 MiB of process memory after it, and 1,257 with image search and RAG used too, of its 1,350: above rule 23's 90 %, so the limit comes back to the owner. The kernels PyTorch loads for Florence are the cost (about 600 MiB); a kept CUDA cache, cuDNN off and fewer beams did not lower it in the service, so none of them is used. `scripts/spikes/s13_captioner_memory.py` measures it.
- **The answer queue.** An image is described while holding the LLM's answer slot (`LlmAdapter.holding_slot`), so the two never load together.
- **`refine` (2026-12-01).** Live: 40 of 40 captions valid on S-11's prompt, then 60 of 60 on the one used, 0.35 s a caption (coco10k in about an hour, estimate). S-11's prompt gave every caption a style and 59 of 60 a word it does not have; one with an example gives 10 and 11. The prompt's version is in the config, so memoization never reuses a version made with another.
- **Leftovers.** `inference` looks every 10 s for an LLM in Ollama while nobody holds the lease, and before each load. Live: a job killed with SIGKILL while refining; the card was back at 0 MiB within 9 s.
- **The assistant (2026-12-01).** Live, with Qwen3-1.7B: the best F1 on a dataset, a config's learning rate, a run's state, versions and rows were answered from the right look-up in 0.5–0.8 s warm. Seen and handled: a look-up written as text instead of called, a version put in the dataset's place, an answer given without any look-up (it is told once to look). A dataset that is not clear is asked for word for word, not by the model. Seen and not handled: it sometimes picks the wrong look-up ("top accuracy on wine" listed the versions).
- **Rule 12, for texts.** A text's models are trained on the tokenized version made from its split, so "v1" of a text dataset includes them.
- **The comparison (2026-12-01).** Live on 116 images, with the owner's unit replaced by a placeholder for the interval and the counts: the refined captions scored lower on average, 0.296 against 0.305. The stage took 8.4 s, most of it loading CLIP's text tower. Read on screen: the LLM repeats the subject as an attribute ("group of people, group of people"), drops nouns ("next to a black car" became "next to"), and still writes "photo" as a style.
- **A look-up's columns** are sent as a list: the rows are stored as JSONB, which keeps no key order. A model's `lineage` is in the row for the page's link and is not shown to the LLM.
- **Router tuning and freeze (2026-12-02).** On the agent's dev set, the service's own code: 167 of 182 leave-one-out (91.8 %) with three centroids per route, 159 (87.4 %) with one; on the probe set 41 of 43, 31 of 31 on SPEC's routes. Frozen in the commit that switched to them: `requests-dev-v2.jsonl` (SHA-256 `268f0990…07c2`, checked by a test) and three centroids per route. The owner's test set has not been seen; rule 6's order applies from here.
- **The test set (2026-12-02), recorded before the run.** At the owner's request ("Do it yourself") the agent wrote both `routing_report` and the test set, which rule 6 gives to the owner: 70 requests (10 per SPEC route, 5 of the captioner's with an image; 10 `images`, 10 `assistant`), in `D:stratal-privateouter-test-v1.jsonl`, SHA-256 `adb094c457df5ec84a93b45caf4ec3f32884a2732ed1ed92dfc59bed689154ee`. Its author had seen the dev set, the probe and the router's mistakes, so its score is weaker evidence than an owner's set would be. It runs once, with `scripts/router/test_run.py`, on the router frozen in `7992e83`.
- **The test's one run (2026-12-02).** SPEC's routes: **47 of 50** (94 %, 95 % Wilson interval 84–98 %); without the 5 routed by the image rule, 42 of 45 (93 %). Reported apart: `images` 9 of 10, `assistant` 8 of 10. Missed: a birthday message sent to the translator; two picture requests ("generate an image of a rainy street in Tokyo", "I need a picture of a cozy cabin") sent to image search; "search the dataset for a cat sleeping" to the assistant; two questions naming a version or a dataset (`mv_…`, "split versions does m13-check have") to RAG. LLM-3.1.AC1 is met. The file and its result are committed as `requests-test-v1.jsonl` and `requests-test-v1-result.json`; `test_LLM_3_1_AC1_*` routes them again and fails if any answer changes.
- **Refining and comparing coco1k (2026-12-02), with the owner's units written by the agent at the owner's request.** `refine_items` retries an invalid output once and commits what is finished before a stop or failure goes on. coco1k (`job_0190`): 912 distinct captions, 985 of 985 rows refined, none invalid, no retry, 2.9 captions/s with the LLM's load. A first run had reused 115 captions refined on 2026-12-01 by the stand-in loop, which marked some failed on purpose; the loop's `ALGORITHM_VERSION` went to 2 so they cannot be reused, and that version was purged. The comparison (`job_0191`, 15 s on the CPU): **refined 0.302, raw 0.314**; paired difference −0.012 (95 % −0.014 to −0.010); 396 images better, 589 worse. The refined captions lose the objects that tie a caption to its picture ("a man holding a baby while sitting at a table with pizzas" became "man, holding, sitting, table").
- **Memory (2026-12-02, the owner).** `inference` 1,350 → 1,550 MiB, from `redis` (256 → 156) and `worker-gpu` (2,750 → 2,650); the sum stays 9,024 MiB (ARCHITECTURE.md §2).
- **The pixel limit.** An attached image is also refused above 16 megapixels: a small file can decode to more memory than `api` has (rule 9 gave only the 8 MB).

## Alternatives

| Option | Why not |
|---|---|
| The router in `api` | No memory for it, and every route's model is in `inference`; two steps would queue twice for the LLM |
| A plain Python `if` chain | Simpler, but SPEC names LangGraph (LLM-3.1); a change to it is the owner's |
| The LLM as classifier | Level on the five routes, behind on seven; needs the GPU and 80–100 ms, and its accuracy moved by 20 of 50 with the prompt (S-13) |
| Captioning as a queued GPU job | A process start and model load per image |
| `refine` calling `inference` | The lease would not be the job's, so chat and jobs could take the card between captions |
| Comparing with the stored `clip_score` | Computed in fp16 on the GPU with another code path; the two sides would differ by more than the caption |

## Consequences

- *Auto* works without the GPU for image search, abstentions and the unavailable routes; the rest say which job holds it.
- A text question after an image, or the reverse, pays a model swap.
- `worker-gpu` can reach Ollama: two adapters now share it, with the lease deciding which.
- Refining coco1k takes about 12 minutes and coco10k under 2 hours at S-11's 0.71 s a caption (estimate), and chat waits meanwhile.

## Addendum A: the translator route and manual *Caption* (2026-12-11, accepted)

**Accepted by the owner on 2026-12-11, as proposed ("Approve as proposed").** **For** UI-1.1, TRANS-1.1 and LLM-3.2 (M15's K10, approved 2026-12-11), with [ADR-0028](ADR-0028-translation-and-seq2seq.md). It amends rule 7's fallback table for `translator`, as ADR-0026 did for `image_gen`. The classifier is unchanged, so LLM-3.1's frozen 47 of 50 stands.

1. **`translator` hands off.**
   - `inference` answers the route by calling its own translation (ADR-0028 rules 2–7) and streams the answer.
   - The answer names the model, the direction and how the direction was chosen ("Hindi → English, found from the script").
2. **What to translate:**
   - **A part marked out:** the text inside quotation marks, or after a colon, if the request has one ("Translate: …", "how do you say "…" in Hindi").
   - **A request that is itself non-English** with no instruction around it is translated whole.
   - **Otherwise** the answer asks back: "What should I translate, and into which language?" It is not a failure; it is stored as `details.asked`.
3. **Into which language:**
   - **A language named in the request** wins: "in Hindi" or "into Kannada", in English or in the language's own name.
   - **Otherwise:** English if the text to translate is not English. An English text with no target named is asked back, as rule 2.
4. **Fallbacks, replacing `route_unavailable` for `translator`:**

   | Failure | Answer |
   |---|---|
   | Hindi↔Kannada | `pair_unsupported`, offering the two steps through English |
   | The model is not pulled | `model_not_pulled`, naming it |
   | A job holds the lease | `gpu_busy`, naming the job, as the captioner |
   | Too long | `text_too_long` |

   *Ask the LLM instead* is offered as for other routes.
5. **When `translator` and `llm` are each other's runner-up,** the answer carries `details.alternative`, and SCR-12 offers *Ask the LLM instead* or *Translate instead*, as ADR-0026 rule 30 does for images.
6. **Manual *Caption*** (ADR-0028 rule 34) uses rule 8's captioner directly, without the LLM. *Auto*'s `captioner` route is unchanged.
7. **LLM-3.2's test is updated:** `translator` now answers in *Auto*. `route_unavailable` remains only for a service started without a translation handler.
