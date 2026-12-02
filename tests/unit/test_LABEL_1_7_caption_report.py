"""LABEL-1.7 (ADR-0025 rule 19): the caption comparison's report around the owner's
``compare_captions``, with a fake CLIP text tower and a fake comparison. No database, no model.

Vectors have two numbers: the image is (1, 0), so a text (x, y) scores x / |(x, y)|.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from stratal.core.errors import NoImageEmbeddings, StratalError
from stratal.data.commit import commit_version
from stratal.data.versioning import derive_version_identity
from stratal.eval.caption_compare import CaptionComparison
from stratal.eval.caption_report import EDGES, CaptionCompareConfig, assemble_caption_report
from stratal.eval.report_stats import Interval
from stratal.label.models import Vector
from stratal.storage.derivations import KIND_CLIP_TEXT, MemoryDerivationCache
from stratal.storage.manifest import Row
from stratal.testing.fakes import ListSink

TEXTS: dict[str, Vector] = {
    "raw a": [3.0, 4.0],  # 0.6
    "refined a": [4.0, 3.0],  # 0.8, better by 0.2
    "raw b": [1.0, 0.0],  # 1.0
    "refined b": [3.0, 4.0],  # 0.6, worse by 0.4
    "same": [1.0, 1.0],
}


def _row(key: str, raw: str, refined: str | None, *, vector: bool = True, **more: Any) -> Row:
    return {
        "row_key": key,
        "sha256": key[0] * 64,
        "derived_sha256": key[0] * 63 + ("1" if vector else "0"),
        "status": "accepted",
        "caption": raw,
        "clip_score": 0.99,  # the GPU's fp16 score, which the report must not use
        "refined_caption": refined,
        "refine_model": "qwen3-1.7b-q4km",
        "refine_model_revision": "r" * 40,
        **more,
    }


ROWS: list[Row] = [
    _row("a.jpg", "raw a", "refined a"),
    _row("b.jpg", "raw b", "refined b"),
    _row("c.jpg", "same", "same"),
    _row("d.jpg", "raw a", None, refine_reason="invalid_output: too long"),
    _row("e.jpg", "raw a", "refined a", vector=False),
    _row(
        "f.jpg",
        "raw a",
        None,
        status="filtered",
        decided_at_stage="filter",
        reason_code="clip_below_threshold",
    ),
]


class Encoder:
    def __init__(self, version: str = "1") -> None:
        self.version = version
        self.asked: list[str] = []

    def embed_many(self, texts: Sequence[str]) -> list[Vector]:
        self.asked += texts
        return [TEXTS[t] for t in texts]


class Compared:
    """Records what it was given. Deliberately not the owner's statistics."""

    def __init__(self) -> None:
        self.raw: list[float] = []
        self.refined: list[float] = []

    def __call__(
        self, raw: Sequence[float], refined: Sequence[float], *, confidence: float = 0.95
    ) -> CaptionComparison:
        self.raw, self.refined = list(raw), list(refined)
        return CaptionComparison(len(raw), 0.5, 0.6, Interval(0.1, 0.05, 0.15, confidence), 7, 8, 9)


class Report:
    def __init__(self, folder: Path, rows: list[Row] | None = None) -> None:
        record = commit_version(
            data_dir=folder,
            stage="refine",
            parent_version_id="ds_000000000001",
            rows=iter(rows or ROWS),
            config={},
            derive=derive_version_identity,
            sink=ListSink(),
        )
        self.manifest = folder / record.manifest_relpath
        self.cache = MemoryDerivationCache()
        self.encoder = Encoder()
        self.opened = 0
        self.compared = Compared()
        self.sink = ListSink()

    def _vectors(self, shas: Sequence[str]) -> dict[str, Vector]:
        return {sha: [1.0, 0.0] for sha in shas if sha.endswith("1")}

    def _open(self) -> Encoder:
        self.opened += 1
        return self.encoder

    def build(self, **config: Any) -> dict[str, Any]:
        return assemble_caption_report(
            manifest=self.manifest,
            version_id="ds_00000000000a",
            config=CaptionCompareConfig(**config),
            compare=self.compared,
            open_encoder=self._open,
            image_vectors=self._vectors,
            cache=self.cache,
            sink=self.sink,
        )


@pytest.fixture
def report(tmp_path: Path) -> Report:
    return Report(tmp_path)


def test_LABEL_1_7_both_captions_of_the_same_rows_are_scored(report: Report) -> None:
    report.build()
    near = [pytest.approx(x, abs=1e-3) for x in (0.6, 0.8, 1.0, 0.7071)]
    assert report.compared.raw == [near[0], near[2], near[3]]
    assert report.compared.refined == [near[1], near[0], near[3]]


def test_LABEL_1_7_what_is_left_out_is_counted(report: Report) -> None:
    body = report.build()
    assert body["rows"] == {"accepted": 5, "compared": 3, "not_refined": 1, "no_vector": 1}
    assert body["kind"] == "caption_compare" and body["clip"]["device"] == "cpu"
    assert body["refine"]["model"] == "qwen3-1.7b-q4km" and body["refine"]["display"]


def test_LABEL_1_7_the_owners_numbers_are_stored_as_they_are(report: Report) -> None:
    comparison = report.build(confidence=0.9)["comparison"]
    assert (comparison["improved"], comparison["tied"], comparison["worsened"]) == (7, 8, 9)
    assert comparison["difference"]["low"] == 0.05
    assert comparison["difference"]["confidence"] == 0.9


def test_LABEL_1_7_the_largest_changes_go_each_way_and_a_tie_is_neither(report: Report) -> None:
    largest = report.build()["largest"]
    assert [r["row_key"] for r in largest["improved"]] == ["a.jpg"]
    assert [r["row_key"] for r in largest["worsened"]] == ["b.jpg"]
    worst = largest["worsened"][0]
    assert worst["caption"] == "raw b" and worst["refined_caption"] == "refined b"
    assert worst["difference"] == pytest.approx(worst["refined"] - worst["raw"])
    assert worst["derived_sha256"].endswith("1")


def test_LABEL_1_7_the_list_of_changes_is_limited_and_ordered(tmp_path: Path) -> None:
    rows = [
        _row("a.jpg", "raw a", "refined a"),
        _row("b.jpg", "raw a", "raw b"),
        _row("c.jpg", "raw a", "refined a"),
    ]
    largest = Report(tmp_path, rows).build(largest=2)["largest"]
    assert [r["row_key"] for r in largest["improved"]] == ["b.jpg", "a.jpg"], "by size, then key"


def test_LABEL_1_7_both_distributions_use_the_same_bins(report: Report) -> None:
    parts = report.build()["distributions"]
    assert tuple(parts["raw"]["edges"]) == tuple(parts["refined"]["edges"]) == EDGES
    for part in parts.values():
        assert part["count"] == 3
        assert sum(part["histogram"]) + part["below"] + part["above"] == 3


def test_LABEL_1_7_each_text_is_encoded_once_and_cached_by_text(report: Report) -> None:
    first = report.build()
    assert sorted(report.encoder.asked) == sorted(TEXTS), "'same' is two captions, one text"
    assert first["texts"] == {"distinct": 5, "from_cache": 0}
    assert {kind for kind, _, _ in report.cache.values} == {KIND_CLIP_TEXT}
    again = report.build()
    assert len(report.encoder.asked) == 5 and again["texts"]["from_cache"] == 5
    assert again["distributions"] == first["distributions"]


def test_LABEL_1_7_another_library_version_is_not_read_from_the_cache(report: Report) -> None:
    report.build()
    report.encoder = Encoder("2")
    assert report.build()["texts"]["from_cache"] == 0


def test_LABEL_1_7_missing_image_vectors_are_said_before_a_model_loads(tmp_path: Path) -> None:
    rows = [
        _row("a.jpg", "raw a", "refined a", vector=False),
        _row("b.jpg", "raw b", "refined b"),
    ]
    report = Report(tmp_path, rows)
    with pytest.raises(NoImageEmbeddings, match="1 of 2 refined rows"):
        report.build()
    assert report.opened == 0


def test_LABEL_1_7_a_version_without_refined_captions_is_refused(tmp_path: Path) -> None:
    with pytest.raises(StratalError, match="no accepted row with a refined caption"):
        Report(tmp_path, [_row("d.jpg", "raw a", None)]).build()


def test_LABEL_1_7_encoding_reports_its_progress(report: Report) -> None:
    report.build()
    assert "Encoded 5 of 5 captions" in [e["message"] for e in report.sink.events]


def test_REG_1_5_clips_files_are_kept_while_a_comparison_runs() -> None:
    from stratal.pretrained.status import ROLE_STAGES

    assert "caption_compare" in ROLE_STAGES["clip"]
