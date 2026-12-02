# pyright: basic, reportMissingImports=false
"""The service's own classifier (``stratal.inference.classify``) scored on a dev file,
leave-one-out, and on the probe file (LLM-3.1). Same container and mounts as ``tune.py``:

    python scripts/router/service.py DEV [PER_ROUTE]
"""

import sys
from collections.abc import Sequence
from pathlib import Path

from stratal.data.rag_index import BgeEmbedder
from stratal.eval.routing import SPEC_ROUTES, LabelledRequest, read_requests
from stratal.inference.classify import CentroidClassifier

HERE = Path("/app/src/stratal/eval/router")


def main() -> None:
    rows, sha = read_requests(HERE / sys.argv[1])
    per_route = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    probe, _ = read_requests(HERE / "requests-probe-v1.jsonl")
    embedder = BgeEmbedder(Path("/data/models"))
    texts = [r.text for r in rows] + [r.text for r in probe]
    known = {t: list(map(float, v)) for t, v in zip(texts, embedder.embed(texts), strict=True)}

    def embed(asked: Sequence[str]) -> list[list[float]]:
        return [known[t] for t in asked]

    def score(name: str, truth: list[LabelledRequest], got: list[str]) -> None:
        right = sum(r.route == g for r, g in zip(truth, got, strict=True))
        five = [(r, g) for r, g in zip(truth, got, strict=True) if r.route in SPEC_ROUTES]
        print(
            f"  {name:14} {right}/{len(truth)} ({100 * right / len(truth):.1f} %)  "
            f"five routes {sum(r.route == g for r, g in five)}/{len(five)}"
        )
        for r, g in zip(truth, got, strict=True):
            if r.route != g:
                print(f"      {r.route:>10} -> {g:<10} {r.text}")

    print(f"{sys.argv[1]} sha {sha[:12]}, {per_route} centroids per route")
    loo = []
    for i, row in enumerate(rows):
        others = rows[:i] + rows[i + 1 :]
        loo.append(CentroidClassifier(embed, others, per_route=per_route).choose(row.text).route)
    score("leave-one-out", rows, loo)
    whole = CentroidClassifier(embed, rows, per_route=per_route)
    score("probe", probe, [whole.choose(r.text).route for r in probe])


if __name__ == "__main__":
    main()
