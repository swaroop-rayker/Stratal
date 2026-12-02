# pyright: basic, reportMissingImports=false
"""Tuning the router on the agent's own requests (LLM-3.1; ADR-0025 rule 6), never on the
owner's test set. Runs in the worker-cpu image (bge-small on the CPU), with no network:

    docker run --rm --network none -v stratal_stratal-data:/data:ro -v ./src:/app/src:ro
        -v ./scripts:/app/scripts:ro stratal-worker-cpu python scripts/router/tune.py DEV [DEV…]

For each dev file it prints three scores of the same nearest-centroid rule the service uses:

* ``check``: centroids from the file's ``examples`` only, scored on its ``check`` requests
  (S-13's measure).
* ``leave-one-out``: every request scored by centroids built from all the others.
* ``probe``: centroids from the whole file (as the service builds them), scored on
  ``requests-probe-v1.jsonl``, written before any tuning and never used as an example.

All three are by the dev set's author, so they rank versions; they do not predict the test.
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

from stratal.data.rag_index import BgeEmbedder
from stratal.eval.routing import ROUTES, SPEC_ROUTES, read_requests

HERE = Path("/app/src/stratal/eval/router")
PROBE = HERE / "requests-probe-v1.jsonl"


def centroids(vectors: np.ndarray, labels: list[str]) -> tuple[list[str], np.ndarray]:
    routes = [r for r in ROUTES if r in labels]
    means = np.stack(
        [vectors[[i for i, label in enumerate(labels) if label == r]].mean(axis=0) for r in routes]
    )
    return routes, means / np.linalg.norm(means, axis=1, keepdims=True)


def pick(routes: list[str], means: np.ndarray, vectors: np.ndarray) -> list[str]:
    # Ties go to the earlier route in ROUTES, as in stratal.inference.classify.
    return [routes[int(i)] for i in (vectors @ means.T).argmax(axis=1)]


def score(name: str, truth: list[str], got: list[str], texts: list[str]) -> None:
    right = sum(t == g for t, g in zip(truth, got, strict=True))
    spec = [(t, g) for t, g in zip(truth, got, strict=True) if t in SPEC_ROUTES]
    per = {
        r: f"{sum(t == g == r for t, g in zip(truth, got, strict=True))}/{truth.count(r)}"
        for r in ROUTES
        if r in truth
    }
    print(
        f"  {name:14} {right}/{len(truth)}  five routes "
        f"{sum(t == g for t, g in spec)}/{len(spec)}  {per}"
    )
    for text, t, g in zip(texts, truth, got, strict=True):
        if t != g:
            print(f"      {t:>10} -> {g:<10} {text}")


def main() -> None:
    embedder = BgeEmbedder(Path("/data/models"))
    probe, _ = read_requests(PROBE)
    probe_vectors = np.asarray(embedder.embed([r.text for r in probe]))
    for name in sys.argv[1:]:
        rows, sha = read_requests(HERE / name)
        print(
            f"{name}  {len(rows)} requests  {dict(Counter(r.route for r in rows))}  sha {sha[:12]}"
        )
        vectors = np.asarray(embedder.embed([r.text for r in rows]))
        labels = [r.route for r in rows]
        ex = [i for i, r in enumerate(rows) if r.id.startswith("e-")]
        ck = [i for i, r in enumerate(rows) if r.id.startswith("c-")]
        if ex and ck:
            routes, means = centroids(vectors[ex], [labels[i] for i in ex])
            score(
                "check",
                [labels[i] for i in ck],
                pick(routes, means, vectors[ck]),
                [rows[i].text for i in ck],
            )
        loo = []
        for i in range(len(rows)):
            keep = [j for j in range(len(rows)) if j != i]
            routes, means = centroids(vectors[keep], [labels[j] for j in keep])
            loo.append(pick(routes, means, vectors[i : i + 1])[0])
        score("leave-one-out", labels, loo, [r.text for r in rows])
        routes, means = centroids(vectors, labels)
        score(
            "probe",
            [r.route for r in probe],
            pick(routes, means, probe_vectors),
            [r.text for r in probe],
        )


if __name__ == "__main__":
    main()
