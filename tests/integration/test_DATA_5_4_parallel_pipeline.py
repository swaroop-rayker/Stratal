# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false
"""DATA-5.4: parallel text through ingest, clean_text and split, against the real database.

The source is shaped like IIT Bombay's: a Parquet file per split with a nested
``translation`` column. Bad pairs are rejected with their reasons, duplicates marked, and
the split keeps the files' own splits (ADR-0028 rule 12, as built).
"""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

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


def test_DATA_5_4_AC1_pairs_are_ingested_checked_and_keep_their_own_split(
    runner: Runner, tmp_path: Path
) -> None:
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
    versions = {s["name"]: s["output_version_id"] for s in job["stages"]}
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
