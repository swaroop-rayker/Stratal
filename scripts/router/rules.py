# pyright: basic, reportMissingImports=false
"""Candidate routing rules compared on the agent's own requests (LLM-3.1), leave-one-out on a
dev file and once on the probe file. For the owner's decision; nothing here is used by the
service. Same container and mounts as ``tune.py``:

    python scripts/router/rules.py DEV
"""

import re
import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

from stratal.data.rag_index import BgeEmbedder
from stratal.eval.routing import ROUTES, SPEC_ROUTES, read_requests

HERE = Path("/app/src/stratal/eval/router")
ID = re.compile(r"\b(?:job|ds|mv|ml|st)_[0-9a-z]+\b", re.I)


def centroid(train, labels, test):
    routes = [r for r in ROUTES if r in labels]
    means = np.stack(
        [train[[i for i, label in enumerate(labels) if label == r]].mean(axis=0) for r in routes]
    )
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    return [routes[int(i)] for i in (test @ means.T).argmax(axis=1)]


def sub_centroids(k):
    def rule(train, labels, test):
        names, means = [], []
        for r in ROUTES:
            group = train[[i for i, label in enumerate(labels) if label == r]]
            if not len(group):
                continue
            n = min(k, len(group))
            km = KMeans(n_clusters=n, n_init=10, random_state=0).fit(group)
            for c in km.cluster_centers_:
                names.append(r)
                means.append(c / np.linalg.norm(c))
        return [names[int(i)] for i in (test @ np.stack(means).T).argmax(axis=1)]

    return rule


def logistic(train, labels, test):
    return [
        str(p) for p in LogisticRegression(C=10, max_iter=3000).fit(train, labels).predict(test)
    ]


def without_ids(rule):
    def wrapped(train, labels, test, texts):
        return rule(train, labels, test)

    return wrapped


def with_ids(rule):
    def wrapped(train, labels, test, texts):
        got = rule(train, labels, test)
        return ["assistant" if ID.search(t) else g for g, t in zip(got, texts, strict=True)]

    return wrapped


def line(name, truth, got):
    right = sum(t == g for t, g in zip(truth, got, strict=True))
    spec = [(t, g) for t, g in zip(truth, got, strict=True) if t in SPEC_ROUTES]
    five = sum(t == g for t, g in spec)
    share = 100 * right / len(truth)
    return f"{name:28} {right}/{len(truth)} ({share:.1f} %)  five routes {five}/{len(spec)}"


def main():
    embedder = BgeEmbedder(Path("/data/models"))
    rows, _ = read_requests(HERE / sys.argv[1])
    probe, _ = read_requests(HERE / "requests-probe-v1.jsonl")
    vectors = np.asarray(embedder.embed([r.text for r in rows]))
    pv = np.asarray(embedder.embed([r.text for r in probe]))
    labels = [r.route for r in rows]
    texts = [r.text for r in rows]
    plain = {
        "centroid": centroid,
        "3 centroids per route": sub_centroids(3),
        "5 centroids per route": sub_centroids(5),
        "logistic C=10": logistic,
    }
    rules = {
        **{n: without_ids(r) for n, r in plain.items()},
        **{f"{n} + IDs": with_ids(r) for n, r in plain.items()},
    }
    print(sys.argv[1], len(rows))
    for name, rule in rules.items():
        loo = []
        for i in range(len(rows)):
            keep = [j for j in range(len(rows)) if j != i]
            loo.append(
                rule(vectors[keep], [labels[j] for j in keep], vectors[i : i + 1], [texts[i]])[0]
            )
        print("  loo  ", line(name, labels, loo))
        print(
            "  probe",
            line(
                name, [r.route for r in probe], rule(vectors, labels, pv, [r.text for r in probe])
            ),
        )


if __name__ == "__main__":
    main()
