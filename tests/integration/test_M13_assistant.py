"""LLM-4.1 (ADR-0025 rules 10 to 12): the assistant's look-ups against the real PostgreSQL, and
whole answers with the real LLM adapter and a scripted Ollama. The real model is tried live."""

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from stratal.core.bus import Bus
from stratal.core.errors import GpuBusy
from stratal.core.settings import Settings
from stratal.db.engine import get_engine
from stratal.db.models import Dataset, DatasetVersion, Job, JobStage, ModelLineage, ModelVersion
from stratal.inference.assistant import MAX_CALLS, Assistant, unverified
from stratal.inference.llm import LlmAdapter
from stratal.inference.tools import (
    MAX_CHARS,
    MAX_ROWS,
    NAMES,
    SuiteTools,
    ToolResult,
    definitions,
    metric_key,
)
from stratal.pretrained.catalog import STAMP, get_model, model_dir
from stratal.testing.fake_llm import FakeCard, FakeOllama, FakeStream

pytestmark = [pytest.mark.integration]
Json = dict[str, Any]
START = datetime(2026, 11, 1, tzinfo=UTC)


class World:
    """Datasets with split versions, and models trained on them, as rows."""

    def __init__(self) -> None:
        self.engine = get_engine()
        self.tools = SuiteTools(self.engine)
        self._n = 0

    def dataset(self, slug: str, splits: int) -> list[str]:
        made: list[str] = []
        with Session(self.engine) as session, session.begin():
            dataset = Dataset(slug=slug, display_name=slug, modality="image")
            session.add(dataset)
            session.flush()
            for n in range(splits):
                self._n += 1
                version_id = f"ds_{self._n:012x}"
                session.add(
                    DatasetVersion(
                        version_id=version_id,
                        dataset_id=dataset.id,
                        stage="split",
                        content_hash=f"{self._n:064x}",
                        config_hash="0" * 64,
                        config={},
                        manifest_path=f"manifests/{version_id}.parquet",
                        manifest_bytes=1,
                        row_count=100,
                        counts={"accepted": 90},
                        new_blob_bytes=0,
                        schema_version=1,
                        created_at=START + timedelta(days=n),
                    )
                )
                made.append(version_id)
        return made

    def model(self, version_id: str, name: str, **metrics: Any) -> str:
        self._n += 1
        with Session(self.engine) as session, session.begin():
            version = session.get(DatasetVersion, version_id)
            assert version is not None
            lineage_id = f"ml_{self._n:012x}"
            session.add(
                ModelLineage(
                    id=lineage_id,
                    key_hash=lineage_id,
                    name=name,
                    task="classification",
                    model_spec={"name": "mlp"},
                    dataset_id=version.dataset_id,
                    input_shape=[1],
                    classes=["a"],
                    parameters=1,
                )
            )
            session.flush()
            model_id = f"mv_{self._n:012x}"
            session.add(
                ModelVersion(
                    id=model_id,
                    lineage_id=lineage_id,
                    state="trained",
                    weights_status="weights_deleted",
                    dataset_version_id=version_id,
                    config={"lr": 0.001, "epochs": 5, "model": {"graph": "x" * 500}},
                    config_hash="0" * 64,
                    metrics=metrics,
                )
            )
        return model_id


@pytest.fixture
def world(bus: Bus) -> World:
    return World()


# ------------------------------------------------------------------ the look-ups


def test_LLM_4_1_AC1_the_best_f1_on_v3_matches_the_registry(world: World) -> None:
    versions = world.dataset("cifar10", 3)
    world.dataset("wine", 1)
    world.model(versions[0], "other version", test_macro_f1=0.99)
    best = world.model(versions[2], "small_cnn", test_macro_f1=0.8391, val_macro_f1=0.9)
    world.model(versions[2], "mlp", test_macro_f1=0.5)
    result = world.tools.call("best_model", {"dataset": "cifar10", "version": "v3", "metric": "F1"})
    assert result.rows[0]["model_version"] == best
    assert result.rows[0]["test_macro_f1"] == 0.8391 and len(result.rows) == 2
    assert result.note is not None and versions[2] in result.note


@pytest.mark.parametrize("asked", ["v3", "3", "version 3", "V3"])
def test_LLM_4_1_a_version_number_is_the_nth_split_by_date(world: World, asked: str) -> None:
    versions = world.dataset("cifar10", 3)
    model = world.model(versions[2], "m", test_accuracy=0.5)
    given = {"dataset": "cifar10", "version": asked, "metric": "accuracy"}
    assert world.tools.call("best_model", given).rows[0]["model_version"] == model
    listed = world.tools.call("list_versions", {"dataset": "cifar10"}).rows
    assert [(r["version"], r["number"]) for r in listed] == [
        (versions[2], "v3"),
        (versions[1], "v2"),
        (versions[0], "v1"),
    ]


def test_LLM_4_1_a_texts_models_are_found_by_its_splits_number(world: World) -> None:
    """A text is trained on the tokenized version made from its split."""
    [split] = world.dataset("captions", 1)
    with Session(world.engine) as session, session.begin():
        row = session.get(DatasetVersion, split)
        assert row is not None
        session.add(
            DatasetVersion(
                version_id="ds_ffffffffffff",
                dataset_id=row.dataset_id,
                stage="tokenize",
                parent_version_id=split,
                content_hash="f" * 64,
                config_hash="0" * 64,
                config={},
                manifest_path="manifests/ds_ffffffffffff.parquet",
                manifest_bytes=1,
                row_count=1,
                counts={},
                new_blob_bytes=0,
                schema_version=1,
            )
        )
    model = world.model("ds_ffffffffffff", "lstm", test_macro_f1=0.31)
    result = world.tools.call("best_model", {"dataset": "captions", "version": "v1"})
    assert [r["model_version"] for r in result.rows] == [model]


def test_LLM_4_1_a_version_given_as_the_dataset_is_read_as_one(world: World) -> None:
    world.dataset("cifar10", 3)
    result = world.tools.call("best_model", {"dataset": "v3"})
    assert "no dataset was named; with a v3 there are cifar10" in str(result.note)


def test_LLM_4_1_a_loss_is_ranked_lowest_first_and_validation_stands_in_for_test(
    world: World,
) -> None:
    [version] = world.dataset("wine", 1)
    world.model(version, "worse", val_loss=0.9)
    best = world.model(version, "better", val_loss=0.2)
    result = world.tools.call("best_model", {"dataset": "wine", "metric": "loss"})
    assert result.rows[0]["model_version"] == best and "lowest first" in str(result.note)
    assert "val_loss" in result.rows[0]


def test_LLM_4_1_an_unnamed_or_unclear_dataset_gives_the_candidates(world: World) -> None:
    for slug, splits in (("cifar10", 3), ("coco1k", 3), ("coco10k", 1)):
        world.dataset(slug, splits)
    unnamed = world.tools.call("best_model", {"version": "v3"})
    assert [r["dataset"] for r in unnamed.rows] == ["cifar10", "coco1k"]
    assert "Ask the user which one" in str(unnamed.note)
    unclear = world.tools.call("list_versions", {"dataset": "coco"})
    assert {r["dataset"] for r in unclear.rows} == {"coco1k", "coco10k"}
    assert "Ask the user" in str(unclear.note)
    exact = world.tools.call("list_versions", {"dataset": "Coco1K"})
    assert len(exact.rows) == 3, "an exact name wins over one that contains it"
    assert "no dataset 'mnist'" in str(world.tools.call("list_versions", {"dataset": "mnist"}).note)


def test_LLM_4_1_what_is_not_there_is_said_not_raised(world: World) -> None:
    [version] = world.dataset("wine", 1)
    world.model(version, "m", test_accuracy=0.5)
    call = world.tools.call
    assert "no v7" in str(call("best_model", {"dataset": "wine", "version": "v7"}).note)
    assert "has macro_f1" in str(call("best_model", {"dataset": "wine"}).note)
    assert "no job" in str(call("get_run", {"job": "job_9999"}).note)
    assert "no job or model version" in str(call("get_config", {"id": "job_9999"}).note)
    assert "no model version" in str(call("get_config", {"id": "mv_000000000000"}).note)
    assert "no tool" in str(call("drop_table", {}).note)
    assert call("list_studies", {}).rows == []


def test_LLM_4_1_a_run_and_a_config_are_read(world: World) -> None:
    [version] = world.dataset("wine", 1)
    model = world.model(version, "m", test_accuracy=0.5)
    with Session(world.engine) as session, session.begin():
        started = START + timedelta(hours=1)
        session.add(
            Job(
                id="job_0140",
                kind="train",
                state="completed",
                spec={},
                started_at=started,
                finished_at=started + timedelta(seconds=90),
            )
        )
        session.flush()
        session.add(
            JobStage(
                job_id="job_0140",
                idx=0,
                name="train",
                queue="gpu",
                status="completed",
                config={"lr": 0.01, "seed": 3},
                config_hash="0" * 64,
                peaks={"vram_used_mb": 1234.5, "rss_mb": 900.0},
            )
        )
    [run] = world.tools.call("get_run", {"job": "job_0140"}).rows
    assert (run["state"], run["seconds"], run["peak_vram_mb"]) == ("completed", 90.0, 1234.5)
    [stage] = world.tools.call("get_config", {"id": "job_0140"}).rows
    assert stage == {"stage": "train", "config": {"lr": 0.01, "seed": 3}}
    [config] = world.tools.call("get_config", {"id": model}).rows
    assert config["config"]["lr"] == 0.001 and config["config"]["model"] == "(long, left out)"


def test_LLM_4_1_a_look_up_cannot_write_and_cannot_run_long(world: World) -> None:
    def writes(session: Session, given: Json) -> ToolResult:
        session.execute(text("UPDATE datasets SET display_name = 'changed'"))
        return ToolResult([])

    def slow(session: Session, given: Json) -> ToolResult:
        session.execute(text("SELECT pg_sleep(5)"))
        return ToolResult([])

    world.dataset("wine", 1)
    calls = world.tools._calls  # pyright: ignore[reportPrivateUsage]
    calls["list_datasets"] = writes
    with pytest.raises(DBAPIError, match="read-only"):
        world.tools.call("list_datasets", {})
    calls["list_datasets"] = slow
    with pytest.raises(DBAPIError, match="timeout"):
        world.tools.call("list_datasets", {})
    with Session(world.engine) as session:
        assert session.scalar(text("SELECT display_name FROM datasets")) == "wine"


def test_LLM_4_1_a_result_is_bounded_in_rows_and_in_size(world: World) -> None:
    for n in range(MAX_ROWS + 5):
        world.dataset(f"set-{n:02d}", 0)
    result = world.tools.call("list_datasets", {})
    assert len(result.rows) == MAX_ROWS and result.found == MAX_ROWS + 5
    told = json.loads(result.for_model())
    assert told["more_not_shown"] is True and told["count"] == MAX_ROWS + 5
    linked = json.loads(ToolResult([{"a": 1, "lineage": "ml_1"}]).for_model())
    assert linked["rows"] == [{"a": 1}], "the lineage is for the page's link only"
    long = ToolResult([{"a": "x" * 1000} for _ in range(20)])
    assert len(long.for_model()) <= MAX_CHARS and json.loads(long.for_model())["rows"]


def test_LLM_4_1_there_are_six_tools_and_none_of_them_changes_anything() -> None:
    assert NAMES == (
        "list_datasets",
        "list_versions",
        "best_model",
        "get_run",
        "get_config",
        "list_studies",
    )
    assert [d["function"]["name"] for d in definitions()] == list(NAMES)


@pytest.mark.parametrize(
    ("said", "key"),
    [
        ("F1", "macro_f1"),
        ("f1-score", "macro_f1"),
        ("test F1", "test_macro_f1"),
        ("val accuracy", "val_accuracy"),
        ("accuracy", "accuracy"),
        ("log loss", "log_loss"),
        ("R squared", "r2"),
    ],
)
def test_LLM_4_1_metric_names(said: str, key: str) -> None:
    assert metric_key(said) == key


# ------------------------------------------------------------------ the check


RESULT = (
    '{"rows": [{"model_version": "mv_a4a0fb846812", "test_macro_f1": 0.8391, "rows": 58538, '
    '"trained": "2026-12-02"}]}'
)


@pytest.mark.parametrize(
    ("answer", "missing"),
    [
        ("The best F1 is 0.8391, by mv_a4a0fb846812.", []),
        ("About 0.84.", []),
        ("About 84 %, over 58,538 rows.", []),
        ("It is 0.85.", ["0.85"]),
        ("It is 2 points above mv_000000000000.", ["mv_000000000000", "2"]),
        ("On v3 it is 0.8391.", []),
        ("You asked for the top 5.", []),
        ("There is none.", []),
        # E-033: a date is one fact. Its parts verify nothing, and it is checked whole.
        ("Trained on 2026-12-02, 2 points up.", ["2"]),
        ("Trained on 2026-12-03.", ["2026-12-03"]),
        ("It has 12 versions.", ["12"]),
    ],
)
def test_LLM_4_1_a_number_in_no_result_is_unverified(answer: str, missing: list[str]) -> None:
    assert unverified(answer, [RESULT], "the top 5 F1 on cifar10 v3?") == missing


# ------------------------------------------------------------------ whole answers


class Scripted(FakeOllama):
    """Answers each chat call with the next part of a script."""

    def __init__(self, script: list[Json]) -> None:
        super().__init__()
        self.script = script

    def chat(self, body: Json) -> FakeStream:
        self.calls.append(("chat", json.loads(json.dumps(body))))
        message = self.script.pop(0)
        done = {"done": True, "eval_count": 10, "eval_duration": 100_000_000}
        stream = FakeStream([{"message": message}, {**done, "prompt_eval_count": 50}])
        self.streams.append(stream)
        return stream


def _call(name: str, **arguments: Any) -> Json:
    return {"content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


class Owner:
    busy_with: str | None = None

    def claim_gpu_for_llm(self) -> None:
        if self.busy_with:
            raise GpuBusy(f"The GPU is in use by {self.busy_with}.")

    def note_gpu_use(self) -> None: ...


class Answers:
    def __init__(self, tmp_path: Path, world: World) -> None:
        entry = get_model("qwen3-1.7b-q4km")
        folder = model_dir(tmp_path / "models", entry)
        folder.mkdir(parents=True)
        (folder / entry.files[0].path).write_bytes(b"gguf")
        (folder / STAMP).write_text("{}", encoding="utf-8")
        self.ollama, self.owner = Scripted([]), Owner()
        settings = Settings(data_dir=tmp_path, llm_unload_wait_s=0.2, inference_timeout_s=0.3)
        self.llm = LlmAdapter(api=self.ollama, owner=self.owner, settings=settings, card=FakeCard())
        self.assistant = Assistant(llm=self.llm, tools=world.tools)

    def ask(self, question: str, *script: Json) -> list[Json]:
        self.ollama.script = list(script)
        return list(self.assistant.start(question))


@pytest.fixture
def answers(tmp_path: Path, world: World) -> Iterator[Answers]:
    yield Answers(tmp_path, world)


def test_LLM_4_1_the_answer_shows_its_look_ups_and_is_checked(
    world: World, answers: Answers
) -> None:
    versions = world.dataset("cifar10", 3)
    best = world.model(versions[2], "small_cnn", test_macro_f1=0.8391)
    events = answers.ask(
        "best F1 on cifar10 v3?",
        _call("best_model", dataset="cifar10", version="v3", metric="f1"),
        {"content": f"0.8391, by {best}, 2 points above the last."},
    )
    assert [e["event"] for e in events] == ["meta", "tool", "token", "checked", "done"]
    meta, tool, _, checked, done = events
    assert meta["route"] == "assistant"
    assert tool["name"] == "best_model" and tool["rows"][0]["model_version"] == best
    assert tool["columns"][:3] == ["model", "model_version", "lineage"], "JSONB keeps no order"
    assert tool["rows"][0]["lineage"].startswith("ml_"), "to link the row"
    assert checked == {"event": "checked", "unverified": ["2"], "look_ups": 1}
    assert done["output_tokens"] == 20 and done["prompt_tokens"] == 100
    asked, told = (c[1] for c in answers.ollama.calls if c[0] == "chat")
    assert len(asked["tools"]) == 6 and asked["options"]["temperature"] == 0
    assert told["messages"][-1]["role"] == "tool" and best in told["messages"][-1]["content"]


@pytest.mark.parametrize(
    "written",
    [
        '{"name": "list_datasets", "arguments": {}}',
        '<tool_call>\n{"name": "list_datasets", "arguments": {}}\n</tool_call>',
        '```json\n{"name": "list_datasets", "arguments": {}}\n```',
    ],
)
def test_LLM_4_1_a_look_up_written_as_text_is_still_made(answers: Answers, written: str) -> None:
    events = answers.ask("datasets?", {"content": written}, {"content": "None."})
    assert [e["event"] for e in events] == ["meta", "tool", "token", "checked", "done"]
    assert events[2]["text"] == "None."


@pytest.mark.parametrize("said", ['{"name": "drop_table"}', "{not json", '{"answer": 5}', "[1]"])
def test_LLM_4_1_other_text_is_the_answer(answers: Answers, said: str) -> None:
    events = answers.ask("datasets?", {"content": said}, {"content": said})
    assert [e["event"] for e in events] == ["meta", "token", "checked", "done"]


def test_LLM_4_1_an_unclear_dataset_is_asked_for_word_for_word(
    world: World, answers: Answers
) -> None:
    for slug, splits in (("cifar10", 3), ("coco1k", 3), ("wine", 1)):
        world.dataset(slug, splits)
    events = answers.ask("best f1 on v3?", _call("best_model", version="v3"))
    assert [e["event"] for e in events] == ["meta", "tool", "token", "checked", "done"]
    assert events[2]["text"] == (
        "Which dataset? No dataset was named; with a v3 there are cifar10, coco1k."
    )
    assert events[3]["unverified"] == [], "its names come from the look-up"


def test_LLM_4_1_at_most_three_look_ups_then_it_must_answer(world: World, answers: Answers) -> None:
    events = answers.ask(
        "what is there?",
        *[_call("list_datasets")] * MAX_CALLS,
        {"content": "Nothing.", "tool_calls": [{"function": {"name": "list_datasets"}}]},
    )
    assert [e["event"] for e in events].count("tool") == MAX_CALLS
    assert "tools" not in [c[1] for c in answers.ollama.calls if c[0] == "chat"][-1]
    assert events[-3]["text"] == "Nothing."


def test_LLM_4_1_a_model_that_did_not_look_up_is_told_to_once(answers: Answers) -> None:
    events = answers.ask(
        "datasets?",
        {"content": "Use the list_datasets function."},
        _call("list_datasets"),
        {"content": "None."},
    )
    assert [e["event"] for e in events] == ["meta", "tool", "token", "checked", "done"]
    assert events[2]["text"] == "None."


def test_LLM_4_1_an_answer_without_a_look_up_is_all_unverified(answers: Answers) -> None:
    events = answers.ask(
        "what is the best F1?", {"content": "It is 0.9."}, {"content": "It is 0.97."}
    )
    checked = next(e for e in events if e["event"] == "checked")
    assert checked["look_ups"] == 0 and checked["unverified"] == ["0.97"]


def test_LLM_4_1_a_failed_look_up_is_told_to_the_model(world: World, answers: Answers) -> None:
    def broken(session: Session, given: Json) -> ToolResult:
        raise RuntimeError("away")

    world.tools._calls["list_datasets"] = broken  # pyright: ignore[reportPrivateUsage]
    events = answers.ask("datasets?", _call("list_datasets"), {"content": "I could not look."})
    tool = next(e for e in events if e["event"] == "tool")
    assert tool["rows"] == [] and tool["note"] == "The look-up failed: RuntimeError."
    assert events[-1]["event"] == "done"


def test_LLM_4_1_the_slot_is_held_for_the_whole_answer_and_freed(
    world: World, answers: Answers
) -> None:
    answers.ollama.script = [_call("list_datasets"), {"content": "None."}]
    events = answers.assistant.start("datasets?")
    next(events)
    assert answers.llm.busy
    events.close()  # type: ignore[attr-defined]
    assert not answers.llm.busy, "stopped: the LLM is free again"
    script = [{"content": "None."}] * 2
    assert answers.ask("datasets?", *script)[-1]["event"] == "done"


def test_LLM_3_2_a_job_on_the_gpu_is_a_clear_error_before_any_event(answers: Answers) -> None:
    answers.owner.busy_with = "job_0181"
    with pytest.raises(GpuBusy, match="job_0181"):
        answers.assistant.start("datasets?")
