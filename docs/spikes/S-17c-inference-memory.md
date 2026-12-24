# S-17c: where `inference`'s host memory goes

| | |
|---|---|
| For | ADR-0028 rule 8 (K5); the owner's "Keep, investigate first" (2026-12-11), after the live check at 1,800 MiB still reached the limit and swapped 343 MiB |
| Run | 2026-12-11. A one-off container from the `worker-gpu` image with 3,000 MiB and no swap, so nothing is pushed out; the service's steps in one process. torch 2.15.0+cu132, cuDNN 9.26 |
| Script | `scripts/spikes/s17c_inference_memory.py`; every run is in `S-17c-results.jsonl` |
| Status | **Done 2026-12-11.** The owner chose "Keep 1,800, accept swap" (`inference` stays at 1,800 MiB, no requirement change). Almost half of `inference`'s memory is a one-time cost on the first GPU call, which no setting tried here reduces. Translation adds little |

## The steps (anonymous memory, no swap)

| Step | Anonymous memory (MiB) | Added |
|---|---|---|
| Python | 10 | |
| `inference`'s imports (transformers, sentence-transformers, LangGraph, FAISS, …) | 519 | +509 |
| The RAG embedder used (bge-small, CPU) | 666 | +147 |
| An image search (CLIP's text tower, CPU) | 755 | +89 |
| CUDA context | 755 | 0 |
| Florence-2 loaded to the card | 775 | +20 |
| **The first caption** | **1,635** | **+860** |
| A second caption | 1,672 | +37 |
| Florence-2 released | 1,672 | 0 |
| MarianMT loaded and translating | 1,736 | +64 |

On the live service, the router, the LLM's adapter and the web server come on top. That fits the live figure: 1,617 MiB resident plus 343 MiB in swap, about 1.96 GB.

## What the first caption's 860 MiB is not

| Tried | After the first caption | Change |
|---|---|---|
| As served | 1,610 | (baseline) |
| glibc's `malloc_trim(0)` after each step (free heap returned to the system) | 1,603 | −7 |
| cuDNN turned off | 1,525 | −86 |
| `MALLOC_ARENA_MAX=2` | 1,610 | 0 |
| `CUDA_MODULE_LOADING=LAZY` with `CUDA_MODULE_DATA_LOADING=LAZY` | 1,610 | 0 |

- **It is not free heap kept by the allocator, and mostly not cuDNN.**
- **It is not just-in-time compilation either:** the PyTorch build carries SASS for sm_86, which runs on the RTX 4050 (sm_89).
- **What remains:** it is the host-side cost of loading the GPU kernels Florence-2's operations use (vision encoder, attention, beam search) on first use. It stays until the process exits.
- **The first caption took 3.5 to 17 s** across runs, in fresh containers with no kernel cache.

## What this means

- **`inference` needs about 1.95 GB** once it has captioned, searched images, answered with RAG and translated. The 860 MiB has been there since M13 put Florence-2 in `inference`. M13's 1,257 MiB did not count swap.
- **MarianMT costs about 64 MiB** in a process that has already used the GPU.
- **Releasing a model does not give this memory back**; only a process restart does.

## Not measured

- Florence-2 run on a CPU-only path (ADR-0025 keeps it on the GPU).
- A restart of `inference` after an idle release, which would bring it back to about 760 MiB until the next GPU use.
- `inference`'s imports trimmed (509 MiB, the second-largest part).
