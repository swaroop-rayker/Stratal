# pyright: basic, reportMissingImports=false
"""Spike S-13: what classifies a chat request (M13 kickoff K2; LLM-3.1).

Two candidates on the agent's dev set (``stratal/eval/router/requests-dev-v1.jsonl``),
never on the owner's 50 test requests:

* ``--part embed``: bge-small vectors on the CPU, against the dev set's ``examples``
  (12 per route); scored on its ``check`` requests (10 per route).
* ``--part llm``: Qwen3-1.7B in Ollama, its answer constrained to the route names; scored
  on the same ``check`` requests, with three prompts.

Run by ``s13_router.ps1``. Both parts are by the same author as the dev set, so the figures
compare the candidates; they do not predict the test score.
"""

import argparse
import json
import statistics
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

DEV = Path("/dev-set/requests-dev-v1.jsonl")
OUT = Path("/out/S-13-results.json")
OLLAMA = "http://127.0.0.1:11434"
ROUTES = ["llm", "rag", "image_gen", "captioner", "translator", "images", "assistant"]
SPEC_ROUTES = ROUTES[:5]

BARE = (
    "Classify the request into one route: llm (general chat), rag (questions about Stratal's "
    "own documents), image_gen (make a picture), captioner (describe an attached image), "
    "translator, images (find pictures in a dataset), assistant (facts about the user's own "
    "datasets, runs and models). Answer JSON."
)
DEFINED = """Choose the one route that should handle the user's request.
- llm: anything general: facts, writing, code, advice, maths, jokes. The default.
- rag: how the Stratal project works: its docs, ADRs, spec, milestones, design decisions.
- image_gen: the user wants a NEW picture made (draw, paint, generate, design).
- captioner: the user asks about ONE picture they sent or attached (describe, caption, count).
- translator: turn words from one language into another, or ask what a foreign phrase means.
- images: find EXISTING pictures in a dataset that match a description.
- assistant: look up the user's own records: datasets, versions, jobs, runs, metrics, studies.
Answer JSON: {"route": "..."}."""
SHOTS = [
    ("Who painted the Mona Lisa?", "llm"),
    ("write a limerick about rain", "llm"),
    ("What does the architecture document say about the event pipeline?", "rag"),
    ("why does stratal use parquet manifests", "rag"),
    ("draw a tiger in ink", "image_gen"),
    ("make a picture of a castle", "image_gen"),
    ("what is shown in my photo?", "captioner"),
    ("how do you say dog in french", "translator"),
    ("what does 'gracias' mean", "translator"),
    ("find photos of horses", "images"),
    ("pictures with a bridge", "images"),
    ("highest accuracy on the diabetes data?", "assistant"),
    ("status of job_0101", "assistant"),
]
SCHEMA = {
    "type": "object",
    "properties": {"route": {"type": "string", "enum": ROUTES}},
    "required": ["route"],
}


def dev_set() -> list[dict[str, Any]]:
    return [json.loads(line) for line in DEV.read_text(encoding="utf-8").splitlines()]


def report(pairs: list[tuple[dict[str, Any], str]], times_ms: list[float]) -> dict[str, Any]:
    def share(rows: list[tuple[dict[str, Any], str]]) -> str:
        return f"{sum(r['route'] == got for r, got in rows)}/{len(rows)}"

    return {
        "all_routes": share(pairs),
        "spec_routes": share([p for p in pairs if p[0]["route"] in SPEC_ROUTES]),
        "per_route": {r: share([p for p in pairs if p[0]["route"] == r]) for r in ROUTES},
        "wrong": [
            {"text": r["text"], "route": r["route"], "got": g} for r, g in pairs if r["route"] != g
        ],
        "ms_median": round(statistics.median(times_ms), 1),
        "ms_max": round(max(times_ms), 1),
    }


def embed_part() -> dict[str, Any]:
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    from stratal.data.rag_index import BgeEmbedder

    rows = dev_set()
    examples = [r for r in rows if r["part"] == "examples"]
    check = [r for r in rows if r["part"] == "check"]
    embedder = BgeEmbedder(Path("/data/models"))
    embedder.embed(["warm up"])
    train = np.asarray(embedder.embed([r["text"] for r in examples]))
    labels = np.asarray([r["route"] for r in examples])
    vectors, times = [], []
    for row in check:
        started = time.monotonic()
        vectors.append(np.asarray(embedder.embed([row["text"]]))[0])
        times.append(1000 * (time.monotonic() - started))
    test = np.asarray(vectors)
    similarity = test @ train.T
    out: dict[str, Any] = {}
    centroids = np.stack([train[labels == r].mean(axis=0) for r in ROUTES])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    picks = {
        "centroid": [ROUTES[i] for i in (test @ centroids.T).argmax(axis=1)],
        "nearest_1": [str(labels[i]) for i in similarity.argmax(axis=1)],
        "nearest_5": [
            max(ROUTES, key=lambda r, s=s: sum(s[j] for j in np.argsort(-s)[:5] if labels[j] == r))
            for s in similarity
        ],
    }
    for c in (1.0, 10.0, 100.0):
        model = LogisticRegression(C=c, max_iter=2000).fit(train, labels)
        picks[f"logistic_C{c:g}"] = [str(p) for p in model.predict(test)]
    for name, got in picks.items():
        out[name] = report(list(zip(check, got, strict=True)), times)
    return out


def ask(model: str, messages: list[dict[str, str]]) -> tuple[str, float]:
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": "30m",
        "format": SCHEMA,
        "options": {"temperature": 0, "num_predict": 24, "num_ctx": 4096},
    }
    request = urllib.request.Request(
        OLLAMA + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=300) as response:
        text = json.loads(response.read())["message"]["content"]
    ms = 1000 * (time.monotonic() - started)
    try:
        return str(json.loads(text)["route"]), ms
    except (ValueError, KeyError, TypeError):
        return "invalid", ms


def llm_part(model: str) -> dict[str, Any]:
    check = [r for r in dev_set() if r["part"] == "check"]
    shots: list[dict[str, str]] = []
    for text, route in SHOTS:
        shots.append({"role": "user", "content": text})
        shots.append({"role": "assistant", "content": json.dumps({"route": route})})
    prompts = {
        "bare": [{"role": "system", "content": BARE}],
        "defined": [{"role": "system", "content": DEFINED}],
        "defined_shots": [{"role": "system", "content": DEFINED}, *shots],
    }
    started = time.monotonic()
    ask(model, [{"role": "user", "content": "warm up"}])
    out: dict[str, Any] = {"first_request_s": round(time.monotonic() - started, 1)}
    for name, head in prompts.items():
        pairs, times = [], []
        for row in check:
            got, ms = ask(model, [*head, {"role": "user", "content": row["text"]}])
            pairs.append((row, got))
            times.append(ms)
        out[name] = report(pairs, times)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["embed", "llm"], required=True)
    parser.add_argument("--model", default="s13-qwen")
    args = parser.parse_args()
    result = embed_part() if args.part == "embed" else llm_part(args.model)
    everything = json.loads(OUT.read_text()) if OUT.is_file() else {}
    everything["dev_set"] = dict(Counter(f"{r['part']}/{r['route']}" for r in dev_set()))
    everything[args.part] = result
    OUT.write_text(json.dumps(everything, indent=1) + "\n", encoding="utf-8")
    for name, value in result.items():
        if isinstance(value, dict):
            print(
                args.part,
                name,
                "all",
                value["all_routes"],
                "spec",
                value["spec_routes"],
                value["per_route"],
                "ms",
                value["ms_median"],
                value["ms_max"],
            )
        else:
            print(args.part, name, value)


if __name__ == "__main__":
    main()
