# pyright: basic, reportMissingImports=false
"""The one run of the frozen router on a test set (LLM-3.1.AC1; ADR-0025 rule 6).

Refuses a file whose SHA-256 is not the one recorded before the run. Routes each request as
the service does: an attached image goes to the captioner by rule, the rest through
:class:`stratal.inference.classify.CentroidClassifier` with its frozen dev set, embedded by the
same bge-small on the CPU. Scores with :func:`stratal.eval.routing.routing_report`. In the
worker-cpu image, with no network:

    docker run --rm --network none -v stratal_stratal-data:/data:ro -v ./src:/app/src:ro
        -v ./scripts:/app/scripts:ro -v D:/stratal-private:/test:ro -v ./out:/out
        stratal-worker-cpu python scripts/router/test_run.py /test/FILE SHA256 /out/RESULT.json
"""

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from stratal.data.rag_index import BgeEmbedder
from stratal.eval.routing import SPEC_ROUTES, read_requests, routing_report
from stratal.inference.classify import DEV_SET, DEV_SET_SHA256, PER_ROUTE, CentroidClassifier


def main() -> None:
    path, recorded, out = Path(sys.argv[1]), sys.argv[2].lower(), Path(sys.argv[3])
    requests, sha256 = read_requests(path)
    if sha256 != recorded:
        raise SystemExit(f"{path.name} hashes to {sha256}, not the recorded {recorded}: not run")
    embedder = BgeEmbedder(Path("/data/models"))
    classifier = CentroidClassifier(
        lambda texts: [list(map(float, v)) for v in embedder.embed(texts)]
    )
    classifier.prepare()
    rows = []
    for r in requests:
        started = time.monotonic()
        if r.image:
            got, by, score, second = "captioner", "rule", None, None
        else:
            choice = classifier.choose(r.text)
            got, by, score, second = choice.route, "classifier", choice.score, choice.runner_up
        ms = round(1000 * (time.monotonic() - started), 1)
        rows.append(
            {
                "id": r.id,
                "text": r.text,
                "image": r.image,
                "expected": r.route,
                "got": got,
                "by": by,
                "score": score,
                "runner_up": second,
                "ms": ms,
            }
        )

    def part(keep) -> dict:
        chosen = [row for row in rows if keep(row)]
        report = routing_report([x["expected"] for x in chosen], [x["got"] for x in chosen])
        return {**asdict(report), "missed": [x for x in chosen if x["expected"] != x["got"]]}

    result = {
        "file": path.name,
        "sha256": sha256,
        "router": {"dev_set": DEV_SET, "dev_set_sha256": DEV_SET_SHA256, "per_route": PER_ROUTE},
        "spec_routes": part(lambda x: x["expected"] in SPEC_ROUTES),
        "spec_routes_without_image_rule": part(
            lambda x: x["expected"] in SPEC_ROUTES and not x["image"]
        ),
        "images": part(lambda x: x["expected"] == "images"),
        "assistant": part(lambda x: x["expected"] == "assistant"),
        "rows": rows,
    }
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for name in ("spec_routes", "spec_routes_without_image_rule", "images", "assistant"):
        p = result[name]
        a = p["accuracy"]
        print(
            f"{name:32} {p['correct']}/{p['total']}  {a['estimate']:.1%}  "
            f"95 % {a['low']:.1%} to {a['high']:.1%}"
        )
        for x in p["missed"]:
            print(f"    {x['expected']:>10} -> {x['got']:<10} {x['text']}")


if __name__ == "__main__":
    main()
