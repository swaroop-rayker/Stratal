# S-13 — What classifies a chat request

| | |
|---|---|
| For | M13 kickoff K2; LLM-3.1; [ADR-0025](../decisions/ADR-0025-router-and-refinement.md) rules 3 to 5 |
| Run | 2026-12-01, RTX 4050 Laptop, driver 621.40, Ollama 0.40.16, Qwen3-1.7B Q4_K_M, bge-small-en-v1.5 |
| Scripts | `scripts/spikes/s13_router.ps1`, `s13_router.py` |
| Data | `src/stratal/eval/router/requests-dev-v1.jsonl` (written by the agent); results in `S-13-results.json` |
| Status | **Decided 2026-12-01: the embedding classifier, by nearest centroid** (the owner, with ADR-0025) |

## How it was run

- **The dev set:** 154 requests over seven routes. `examples` has 12 per route (S-11's routing requests included); `check` has 10 per route, worded differently. The owner's 50 test requests do not exist yet and were not seen.
- **Embeddings:** `check` requests embedded on the CPU and compared with the `examples`. No network.
- **LLM:** the same `check` requests, temperature 0, the answer constrained to the route names. Ollama ran with no network; `inference` and `worker-gpu` were stopped, then started again.

## Results

Correct on `check`. "Five routes" are SPEC's; the other two are image search and the assistant.

| Candidate | All 70 | Five routes, 50 | LLM | RAG | Median time |
|---|---|---|---|---|---|
| **bge, nearest centroid** | 65 | 46 | 8 | 8 | 18 ms |
| bge, logistic regression, C = 10 | 66 | 46 | 8 | 8 | 18 ms |
| bge, logistic regression, C = 1 | 63 | 44 | 5 | 9 | 18 ms |
| bge, logistic regression, C = 100 | 65 | 45 | 8 | 7 | 18 ms |
| bge, nearest 5 examples | 55 | 39 | 1 | 10 | 18 ms |
| bge, nearest example | 53 | 35 | 2 | 8 | 18 ms |
| Qwen3, routes defined | 62 | **47** | 7 | 10 | 80 ms |
| Qwen3, routes defined, 13 examples | 59 | 44 | 10 | 6 | 103 ms |
| Qwen3, S-11's short prompt | 41 | 27 | 2 | 3 | 83 ms |

## What the numbers say

- **On SPEC's five routes the two are level** (46 against 47 of 50). On all seven, embeddings lead by 3 or 4. K2's rule for a tie is embeddings: 18 ms, no GPU, and the same answer every time, so *Auto* still routes while a job holds the card.
- **Embeddings' mistakes are almost all between LLM and RAG:** "What does SQL stand for?", "explain overfitting like I'm five", "how are citations checked in RAG answers". The LLM's are spread: poems and rewrites sent to the assistant, run questions sent to RAG.
- **The LLM is sensitive to its prompt** (27 to 47 of 50 across three prompts). One prompt raised LLM from 7 to 10 and dropped RAG from 10 to 6.
- **One LLM request took 9.2 s** (the first with a new prompt), and the first request after a load 67 s with a cold CUDA cache.

## What they do not say

- **Not a forecast of the test.** The agent wrote both the examples and the checks, and the best of nine variants was read from the same 70 requests. The owner's wording will differ, so expect the test to score lower.
- **46 of 50 is one above the 45 that LLM-3.1.AC1 needs.** To tune on the dev set only: more LLM and RAG examples, and the retrieval relevance of the question as a second signal (answerable questions scored 0.650–0.861 on the 128-token index, unanswerable ones 0.396–0.626; ADR-0022).

## Addendum, 2026-12-02: tuning on the dev set

Scripts `scripts/router/tune.py` and `scripts/router/rules.py`, in the worker-cpu image with no network. Two new files, both by the agent: `requests-dev-v2.jsonl` (v1 plus 28 examples for LLM, RAG, the assistant and image search) and `requests-probe-v1.jsonl` (43 requests written before any tuning, never used as examples). The owner's test set was not seen. **The service still uses v1 and one centroid per route.**

| Rule | v1, leave-one-out (154) | v2, leave-one-out (182) | Probe on v2 (43) | Probe, five routes (31) |
|---|---|---|---|---|
| One centroid per route (today) | 137 (89.0 %) | 159 (87.4 %) | 38 | 29 |
| Three centroids per route (k-means, seed 0) | 133 (86.4 %) | **169 (92.9 %)** | 40 | 29 |
| Five centroids per route | 133 (86.4 %) | 168 (92.3 %) | 41 | 30 |
| Logistic regression, C = 10 | 138 (89.6 %) | 168 (92.3 %) | 41 | 31 |
| Any of them, plus "an ID like `job_0179` goes to the assistant" | +0 to +4 | +0 to +4 | +0 to +1 | +0 |

- **More examples alone made one centroid worse** (89.0 % to 87.4 %): the mean of a route as wide as "anything general" points nowhere in particular. With more examples, a rule that lets a route have several shapes gains about 5 points.
- **What still fails:** general explanations sent to RAG ("How does gradient descent work?"), project questions sent to the LLM, and questions about one job sent to RAG ("Which settings did job_0179 use?").
- **Not a forecast.** The probe was read after the first tuning round, and the v2 examples were written knowing its failures, so it is no longer clean. Leave-one-out on 182 requests moves by about 4 points with one request in 25. The gain is likely, not proven.
- **Logistic regression** needs scikit-learn in `inference` (it is in the image, 1.9.1, but not used there). **Several centroids** need only NumPy, already there; k-means with a fixed seed gives the same centroids every start.
- ADR-0025 rule 4 names the nearest centroid; either change is the owner's decision.

**Decided 2026-12-02 by the owner: three centroids per route.** Built in `stratal.inference.classify` without NumPy or scikit-learn: k-means on the unit sphere, started from the example most like the route's mean and then, one at a time, the example least like every start so far, so there is no randomness. Measured with the service's own code (`scripts/router/service.py`): 167 of 182 leave-one-out (91.8 %; scikit-learn's k-means gave 169), the probe 41 of 43, SPEC's five routes 31 of 31 on the probe. With one centroid the same code gives 159 of 182, the same as before. Still wrong on the probe: "show a kitchen with a sink" (to image generation) and "Which studies do I have?" (to the LLM). `requests-dev-v2.jsonl` and the rule are frozen.
