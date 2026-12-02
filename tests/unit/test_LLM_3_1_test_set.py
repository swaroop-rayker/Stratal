# pyright: basic, reportMissingImports=false
# NumPy and sentence-transformers are in the worker images only.
"""LLM-3.1.AC1 (ADR-0025 rule 6): the frozen router on the test set, with the real bge-small.

The set was run once on 2026-12-02 (``scripts/router/test_run.py``) and its result committed
beside it. This test routes the same requests again and asserts the same answers, request by
request: it checks the acceptance figure and that the frozen router has not changed. It needs
sentence-transformers and the pulled embedder, so it runs in the worker-cpu image (marker ml).
"""

import json
from collections.abc import Sequence
from importlib import resources
from pathlib import Path
from typing import Any

import pytest

from stratal.eval.routing import SPEC_ROUTES, read_requests, routing_report

pytestmark = pytest.mark.ml
MODELS = Path("/data/models")
TEST_SET_SHA256 = "adb094c457df5ec84a93b45caf4ec3f32884a2732ed1ed92dfc59bed689154ee"


def _here(name: str) -> Path:
    return Path(str(resources.files("stratal.eval").joinpath(f"router/{name}")))


def test_LLM_3_1_AC1_the_test_set_is_the_one_recorded_before_its_run() -> None:
    requests, sha256 = read_requests(_here("requests-test-v1.jsonl"))
    assert sha256 == TEST_SET_SHA256 and len(requests) == 70
    result = json.loads(_here("requests-test-v1-result.json").read_text(encoding="utf-8"))
    assert result["sha256"] == TEST_SET_SHA256
    assert result["spec_routes"]["total"] == 50 and result["spec_routes"]["correct"] >= 45


def test_LLM_3_1_AC1_at_least_45_of_50_routed_right_and_as_recorded() -> None:
    pytest.importorskip("sentence_transformers")
    from stratal.data.rag_index import BgeEmbedder
    from stratal.inference.classify import CentroidClassifier

    try:
        embedder = BgeEmbedder(MODELS)
    except Exception as exc:  # not pulled here, e.g. a fresh volume
        pytest.skip(f"bge-small is not pulled: {exc}")

    def embed(texts: Sequence[str]) -> list[list[float]]:
        vectors: Any = embedder.embed(texts)  # NumPy, untyped here
        return [[float(x) for x in v] for v in vectors]

    classifier = CentroidClassifier(embed)
    requests, _ = read_requests(_here("requests-test-v1.jsonl"))
    got = {r.id: "captioner" if r.image else classifier.choose(r.text).route for r in requests}
    recorded = json.loads(_here("requests-test-v1-result.json").read_text(encoding="utf-8"))
    assert got == {row["id"]: row["got"] for row in recorded["rows"]}, "the router changed"
    spec = [r for r in requests if r.route in SPEC_ROUTES]
    report = routing_report([r.route for r in spec], [got[r.id] for r in spec])
    assert report.total == 50 and report.correct >= 45
