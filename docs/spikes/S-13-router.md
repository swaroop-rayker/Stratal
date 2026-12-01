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
