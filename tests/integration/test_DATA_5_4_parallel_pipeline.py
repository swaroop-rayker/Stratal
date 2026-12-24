# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false
"""DATA-5.4: parallel text through ingest, clean_text and split, against the real database.

The source is shaped like IIT Bombay's: a Parquet file per split with a nested
``translation`` column. Bad pairs are rejected with their reasons, duplicates marked, and
the split keeps the files' own splits (ADR-0028 rule 12, as built).
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from stratal.api import chat as chat_api
from stratal.api.app import create_app
from stratal.core.settings import get_settings
from stratal.data import registry
from stratal.data.records import META_LANGUAGES
from stratal.db.engine import get_engine
from stratal.storage.manifest import iter_rows, read_metadata
from stratal.testing.harness import Runner
from stratal.testing.pipeline import PipelineApi

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("fake_units")]

HI = "आपकी कार में ब्लैक बॉक्स?"


def _write(folder: Path, name: str, pairs: list[tuple[str, str]]) -> None:
    pq.write_table(pa.table({"translation": [{"en": e, "hi": h} for e, h in pairs]}), folder / name)


def _manifest(version_id: str) -> Path:
    with Session(get_engine()) as session:
        _, manifest = registry.manifest_for(session, get_settings().data_dir, version_id)
    return manifest


def _iitb_tiny(runner: Runner, tmp_path: Path) -> dict[str, str]:
    """An IITB-shaped folder through ingest, clean_text and split: the stages' versions."""
    source = tmp_path / "iitb"
    source.mkdir()
    train = [(f"Sentence number {i}.", f"वाक्य संख्या {i}।") for i in range(12)]
    train += [
        ("", "खाली"),  # empty_side
        ("Open", "फ़ाइल खोलने के लिए ऊपर दिए गए मेनू में से चुनें"),  # length_ratio
        ("GNOME panel", "GNOME panel"),  # script_mismatch
        ("Sentence number 0.", "वाक्य संख्या 0।"),  # an exact duplicate
    ]
    _write(source, "train-00000-of-00001.parquet", train)
    _write(source, "validation-00000-of-00001.parquet", [("A box?", "एक बक्सा?")])
    _write(
        source, "test-00000-of-00001.parquet", [("A black box in your car?", HI), ("Hi", "नमस्ते")]
    )
    job = PipelineApi(runner).run(
        {
            "dataset": "iitb-tiny",
            "source": {"path": str(source)},
            "dataset_type": "parallel_text",
            "stages": {
                "ingest": {
                    "pairs_text": {
                        "source_column": "translation.en",
                        "target_column": "translation.hi",
                        "source_lang": "en",
                        "target_lang": "hi",
                        "own_split": True,
                    }
                }
            },
        }
    )
    assert job["state"] == "completed", job
    return {s["name"]: s["output_version_id"] for s in job["stages"]}


def test_DATA_5_4_AC1_pairs_are_ingested_checked_and_keep_their_own_split(
    runner: Runner, tmp_path: Path
) -> None:
    versions = _iitb_tiny(runner, tmp_path)
    assert list(versions) == ["ingest", "clean_text", "split"]
    manifest = _manifest(versions["split"])
    assert read_metadata(manifest)[META_LANGUAGES] == "en>hi"
    rows = list(iter_rows(manifest))
    reasons = sorted(str(r["reason_code"]) for r in rows if r["status"] == "rejected")
    assert reasons == ["empty_side", "length_ratio", "script_mismatch"]
    assert sum(1 for r in rows if r["status"] == "duplicate") == 1
    accepted = [r for r in rows if r["status"] == "accepted"]
    by_split = {s: sum(1 for r in accepted if r["split"] == s) for s in ("train", "val", "test")}
    assert by_split == {"train": 12, "val": 1, "test": 2}
    for row in accepted:
        assert (
            row["split"]
            == {"train": "train", "validation": "val", "test": "test"}[
                str(row["row_key"]).split("-")[0]
            ]
        )
    record = json.loads(str(next(r for r in accepted if r["split"] == "test")["record"]))
    assert record["source"] == "A black box in your car?" and record["target"] == HI

    client = TestClient(create_app())
    listed = {d["slug"]: d["modality"] for d in client.get("/api/v1/datasets").json()["items"]}
    assert listed["iitb-tiny"] == "parallel text"
    types = {t["name"]: t for t in client.get("/api/v1/dataset-types").json()}
    assert types["parallel_text"]["default_metrics"] == ["bleu", "chrf"]


def test_DATA_5_4_ingest_needs_its_languages(runner: Runner, tmp_path: Path) -> None:
    source = tmp_path / "pairs"
    source.mkdir()
    (source / "pairs.tsv").write_text("src\ttgt\nHello.\tनमस्ते।\n", encoding="utf-8")
    response = PipelineApi(runner).post(
        {"dataset": "no-langs", "source": {"path": str(source)}, "dataset_type": "parallel_text"}
    )
    assert response.status_code == 422, response.text
    assert "source_lang" in response.text


def test_DATA_5_4_pairs_in_figures_a_sample_and_the_language_pair(
    runner: Runner, tmp_path: Path
) -> None:
    versions = _iitb_tiny(runner, tmp_path)
    client = TestClient(create_app())
    split = versions["split"]
    version = client.get(f"/api/v1/versions/{split}").json()
    assert version["languages"] == {"source": "en", "target": "hi"}
    listed = client.get("/api/v1/datasets").json()["items"]
    latest = next(d for d in listed if d["slug"] == "iitb-tiny")["latest_version"]
    assert latest["languages"] == {"source": "en", "target": "hi"}

    facts = client.get(f"/api/v1/versions/{split}/pairs").json()
    assert facts["pairs"] == 15 and facts["by_split"] == {"train": 12, "val": 1, "test": 2}
    assert facts["languages"] == {"source": "en", "target": "hi"}
    assert facts["mean_chars"]["source"] > 0 and sum(facts["ratio"]["counts"]) == 15
    assert facts["ratio"]["edges"][0] == 1.0 and facts["ratio"]["median"] >= 1.0
    raw = client.get(f"/api/v1/versions/{versions['ingest']}/pairs").json()
    assert raw["by_split"] is None and raw["pairs"] == 19  # before clean_text, no split yet

    sample = client.get(f"/api/v1/versions/{split}/pairs/sample", params={"split": "test"})
    assert sample.status_code == 200, sample.text
    pair = sample.json()
    assert pair["split"] == "test" and pair["dataset"] == "iitb-tiny"
    assert pair["row_key"].startswith("test-00000-of-00001.parquet#") and pair["row"] in (1, 2)
    again = client.get(
        f"/api/v1/versions/{split}/pairs/sample", params={"row_key": pair["row_key"]}
    ).json()
    assert again["target"] == pair["target"]

    gone = client.get(f"/api/v1/versions/{split}/pairs/sample", params={"row_key": "nope#1"})
    assert gone.status_code == 404 and gone.json()["code"] == "not_found"


def test_DATA_5_4_pairs_only_for_parallel_text(runner: Runner, tmp_path: Path) -> None:
    source = tmp_path / "texts"
    source.mkdir()
    (source / "a.jsonl").write_text(json.dumps({"text": "Hello", "label": "x"}) + "\n")
    job = PipelineApi(runner).run(
        {
            "dataset": "some-texts",
            "source": {"path": str(source)},
            "dataset_type": "labelled_text",
            "until_stage": "ingest",
        }
    )
    ingest = job["stages"][0]["output_version_id"]
    client = TestClient(create_app())
    assert client.get(f"/api/v1/versions/{ingest}").json()["languages"] is None
    response = client.get(f"/api/v1/versions/{ingest}/pairs")
    assert response.status_code == 404 and "not parallel text" in response.json()["detail"]


def test_DATA_5_4_preview_endpoint(
    runner: Runner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del runner
    monkeypatch.setattr(get_settings(), "sources_dir", tmp_path)
    source = tmp_path / "iitb"
    source.mkdir()
    _write(source, "train-00000-of-00001.parquet", [(f"Line {i}.", f"पंक्ति {i}।") for i in range(7)])
    _write(source, "test-00000-of-00001.parquet", [("A box?", "एक बक्सा?")])
    client = TestClient(create_app())
    body = {"dataset_type": "parallel_text", "source": {"path": str(source)}}
    found = client.post("/api/v1/pipelines/preview", json=body)
    assert found.status_code == 200, found.text
    preview = found.json()
    assert preview["own_split"] is True and len(preview["pairs"]) == 5
    assert (preview["source_lang"], preview["target_lang"]) == ("en", "hi")
    wrong = client.post(
        "/api/v1/pipelines/preview",
        json={**body, "pairs_text": {"target_column": "translation.en", "target_lang": "hi"}},
    ).json()
    assert wrong["problem"]["title"] == "The target column is 0 % Devanagari: is it Hindi?"
    outside = client.post(
        "/api/v1/pipelines/preview",
        json={**body, "source": {"path": str(tmp_path.parent)}},
    )
    assert outside.status_code == 422 and outside.json()["errors"][0]["loc"][-1] == "path"
    other = client.post("/api/v1/pipelines/preview", json={**body, "dataset_type": "tabular"})
    assert other.status_code == 422


class _Fast:
    """``inference`` answering one MarianMT translation (as test_TRANS_1_1_chat_translate's)."""

    def __init__(self, body: dict[str, Any]) -> None:
        del body
        self.problem = None

    def lines(self) -> Iterator[dict[str, Any]]:
        yield {"event": "meta", "route": "translator", "model": "opus-mt-en-hi", "device": "cuda"}
        yield {"event": "answer", "text": "एक डिब्बा।", "pairs": [{"source": "x", "target": "y"}]}
        yield {"event": "done", "total_ms": 400.0}

    def close(self) -> None:
        pass


def test_TRANS_1_1_a_sample_is_answered_with_its_reference(runner: Runner, tmp_path: Path) -> None:
    """SCR-03's Translate a sample (SCREENS.md v9 §3f, SCR-12 region 17): the answer keeps the
    pair's own translation, read by the API from the version, through a reload."""
    versions = _iitb_tiny(runner, tmp_path)
    app = create_app()
    app.dependency_overrides[chat_api.get_chat_forward] = lambda: _Fast
    client = TestClient(app)
    split = versions["split"]
    pair = client.get(f"/api/v1/versions/{split}/pairs/sample", params={"split": "test"}).json()
    response = client.post(
        "/api/v1/chat",
        json={
            "message": pair["source"],
            "mode": "translate",
            "translate": {
                "target": "hi",
                "source": "en",
                "sample": {"version_id": split, "row_key": pair["row_key"]},
            },
        },
    )
    assert response.status_code == 200, response.text
    assert "event: sample" in response.text
    session_id = json.loads(response.text.split("data: ", 1)[1].split("\n", 1)[0])["session_id"]
    stored = client.get(f"/api/v1/chat/sessions/{session_id}").json()["messages"][1]
    assert stored["details"]["sample"] == {
        "version_id": split,
        "dataset": "iitb-tiny",
        "row_key": pair["row_key"],
        "row": pair["row"],
        "split": "test",
        "reference": pair["target"],
    }
    refused = client.post(
        "/api/v1/chat",
        json={
            "message": "A box.",
            "mode": "translate",
            "translate": {"target": "hi", "sample": {"version_id": split, "row_key": "no#1"}},
        },
    )
    assert refused.status_code == 404
