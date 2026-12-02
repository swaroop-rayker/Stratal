"""LABEL-1.6 (ADR-0025 rules 13 to 18): the refine stage around the owner's loop, with a fake
loop and a fake LLM, then the real Ollama adapter with Ollama faked. No GPU, no database."""

import hashlib
import json
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from stratal.core.errors import LlmUnavailable, StratalError, VramInsufficient
from stratal.core.settings import Settings
from stratal.data.commit import VersionRecord, commit_version
from stratal.data.versioning import derive_version_identity
from stratal.label.ollama_refiner import KEEP_ALIVE, open_ollama_refiner
from stratal.label.refine_stage import (
    PROMPT,
    PROMPT_VERSION,
    RefineConfig,
    RefineResult,
    run_refine,
)
from stratal.label.refining import (
    CaptionFields,
    RefineItem,
    RefineOutcome,
    RefineReport,
    caption_key,
)
from stratal.mon.sink import EventSink
from stratal.pretrained.catalog import STAMP, get_model, model_dir
from stratal.storage.derivations import KIND_REFINED_CAPTION, MemoryDerivationCache
from stratal.storage.manifest import Row, iter_rows
from stratal.testing.fake_llm import FakeCard, FakeOllama
from stratal.testing.fake_refine import FakeRefiner, refine_without_retry
from stratal.testing.fakes import ListSink

ROWS: list[Row] = [
    {"row_key": "a.jpg", "sha256": "a" * 64, "status": "accepted", "caption": "a red bus"},
    {"row_key": "b.jpg", "sha256": "b" * 64, "status": "accepted", "caption": "two dogs"},
    {"row_key": "c.jpg", "sha256": "c" * 64, "status": "accepted", "caption": "a red bus"},
    {
        "row_key": "d.jpg",
        "sha256": "d" * 64,
        "status": "filtered",
        "caption": "noise",
        "decided_at_stage": "filter",
        "reason_code": "clip_below_threshold",
    },
]


def _version(data: Path, stage: str = "filter", rows: list[Row] | None = None) -> VersionRecord:
    return commit_version(
        data_dir=data,
        stage=stage,
        parent_version_id=None if stage == "ingest" else "ds_000000000001",
        rows=iter(rows or ROWS),
        config={},
        derive=derive_version_identity,
        sink=ListSink(),
    )


class Stage:
    def __init__(self, data: Path, **more: Any) -> None:
        self.data, self.sink = data, ListSink()
        self.parent = _version(data, **more)
        self.cache = MemoryDerivationCache()
        self.refiner = FakeRefiner()
        self.opened = 0
        self.leased = 0
        self.loop: Any = refine_without_retry

    @contextmanager
    def _open(self, config: RefineConfig, sink: EventSink) -> Generator[FakeRefiner]:
        assert self.leased == 1, "the lease is held before the LLM loads"
        self.opened += 1
        yield self.refiner

    @contextmanager
    def _lease(self) -> Generator[None]:
        self.leased += 1
        try:
            yield
        finally:
            self.leased -= 1

    def run(self, config: RefineConfig | None = None) -> RefineResult:
        return run_refine(
            parent_manifest=self.data / self.parent.manifest_relpath,
            parent_version_id=self.parent.version_id,
            data_dir=self.data,
            config=config or RefineConfig(),
            derive=derive_version_identity,
            sink=self.sink,
            cache=self.cache,
            open_refiner=self._open,
            loop=self.loop,
            lease=self._lease,
        )

    def rows(self, result: RefineResult) -> dict[str, Row]:
        path = self.data / result.record.manifest_relpath
        return {str(r["row_key"]): r for r in iter_rows(path)}


@pytest.fixture
def stage(tmp_path: Path) -> Stage:
    return Stage(tmp_path)


# ------------------------------------------------------------------ the stage


def test_LABEL_1_6_each_distinct_caption_is_refined_once_and_the_raw_one_is_kept(
    stage: Stage,
) -> None:
    result = stage.run()
    assert sorted(stage.refiner.asked) == ["a red bus", "two dogs"]
    rows = stage.rows(result)
    for key in ("a.jpg", "c.jpg"):
        assert rows[key]["caption"] == "a red bus"
        assert rows[key]["refined_caption"] == "bus, a, red"
        assert json.loads(rows[key]["refined_attributes"]) == ["a", "red"]
        assert rows[key]["refine_model"] == "qwen3-1.7b-q4km"
        assert rows[key]["refine_reason"] is None
    assert rows["d.jpg"]["refined_caption"] is None, "a filtered row is not refined"
    assert [r["status"] for r in rows.values()] == [r["status"] for r in ROWS]
    assert result.record.counts["refine"] == {
        "captions": 2,
        "rows_refined": 3,
        "rows_not_refined": 0,
    }


def test_LABEL_1_6_AC1_a_row_without_fields_keeps_its_status_and_says_why(stage: Stage) -> None:
    def half(items: list[RefineItem], *, commit: Any, **_: Any) -> RefineReport:
        fields = CaptionFields(subject="bus", attributes=[], setting="", style="")
        commit(
            {
                item.key: RefineOutcome(fields, None)
                if item.caption == "a red bus"
                else RefineOutcome(None, "invalid_output: subject: too short")
                for item in items
            }
        )
        return RefineReport(1, 1, 1, 1)

    stage.loop = half
    result = stage.run()
    row = stage.rows(result)["b.jpg"]
    assert row["status"] == "accepted" and row["refined_caption"] is None
    assert row["refine_reason"] == "invalid_output: subject: too short"
    assert result.metrics["rows_not_refined"] == 1 and result.metrics["captions_failed"] == 1


def test_LABEL_1_6_a_resume_refines_only_what_is_missing(stage: Stage) -> None:
    def dies(items: list[RefineItem], *, refiner: Any, commit: Any, **_: Any) -> RefineReport:
        refine_without_retry(
            items[:1],
            refiner=refiner,
            commit_every=1,
            commit=commit,
            sink=ListSink(),
            checkpoint=lambda: None,
        )
        raise LlmUnavailable("the LLM went away")

    stage.loop = dies
    with pytest.raises(LlmUnavailable):
        stage.run()
    assert stage.leased == 0
    done = list(stage.refiner.asked)
    stage.loop = refine_without_retry
    stage.run()
    assert len(stage.refiner.asked) == 2 and stage.refiner.asked[0] == done[0]


def test_LABEL_1_6_everything_cached_takes_no_gpu(stage: Stage) -> None:
    first = stage.run()
    again = stage.run()
    assert stage.opened == 1, "the second run loaded nothing"
    assert again.record.version_id == first.record.version_id
    assert again.metrics["used_gpu"] == 0 and again.metrics["refine_cache_hits"] == 2


def test_LABEL_1_6_another_setting_is_another_cache_entry(stage: Stage) -> None:
    stage.run()
    stage.run(RefineConfig(max_tokens=100))
    assert stage.opened == 2
    stage.run(RefineConfig(commit_every=1))
    assert stage.opened == 2, "how often it commits does not change a caption"


def test_DATA_3_6_the_cache_is_keyed_by_the_captions_text(stage: Stage) -> None:
    """E-029: the purge's sweep drops cached facts about gone images by file hash; this kind
    is not one of them."""
    from stratal.purge.sweep import IMAGE_KINDS

    stage.run()
    kinds = {kind for kind, _, _ in stage.cache.values}
    assert kinds == {KIND_REFINED_CAPTION} and KIND_REFINED_CAPTION not in IMAGE_KINDS
    assert {h for _, h, _ in stage.cache.values} == {
        caption_key("a red bus"),
        caption_key("two dogs"),
    }


@pytest.mark.parametrize(
    ("outcome", "match"),
    [
        (RefineOutcome(None, None), "or neither"),
        (
            RefineOutcome(CaptionFields(subject="x", attributes=[], setting="", style=""), "why"),
            "both fields and a reason",
        ),
    ],
)
def test_LABEL_1_6_a_broken_loop_is_refused(
    stage: Stage, outcome: RefineOutcome, match: str
) -> None:
    def broken(items: list[RefineItem], *, commit: Any, **_: Any) -> RefineReport:
        commit({item.key: outcome for item in items})
        return RefineReport(0, 0, 0, 1)

    stage.loop = broken
    with pytest.raises(StratalError, match=match):
        stage.run()


def test_LABEL_1_6_a_loop_that_skips_a_caption_is_refused(stage: Stage) -> None:
    def skips(items: list[RefineItem], **_: Any) -> RefineReport:
        return RefineReport(0, 0, 0, 0)

    stage.loop = skips
    with pytest.raises(StratalError, match="no refined caption"):
        stage.run()


def test_LABEL_1_6_only_a_filter_version_is_refined(tmp_path: Path) -> None:
    with pytest.raises(StratalError, match="made by 'filter'"):
        Stage(tmp_path, stage="label").run()


def test_LABEL_1_6_the_stage_is_optional_and_split_takes_its_version() -> None:
    from stratal.data import split_stage
    from stratal.runtime import stages

    order = stages.PIPELINE_ORDERS["image_caption"]
    assert order[order.index("filter") + 1 : order.index("split") + 1] == ("refine", "split")
    assert "refine" in stages.OPTIONAL_STAGES
    assert stages.registered()["refine"].queue == "gpu"
    assert split_stage.OPTIONAL_PARENT_STAGE == "refine"


def test_REG_1_5_the_llm_is_in_use_while_refine_runs() -> None:
    from stratal.pretrained.status import ROLE_STAGES

    assert "refine" in ROLE_STAGES["llm"]


# ------------------------------------------------------------------ Ollama under the job's lease


class Ollama:
    def __init__(self, tmp_path: Path) -> None:
        entry = get_model("qwen3-1.7b-q4km")
        folder = model_dir(tmp_path / "models", entry)
        folder.mkdir(parents=True)
        (folder / entry.files[0].path).write_bytes(b"gguf")
        (folder / STAMP).write_text("{}", encoding="utf-8")
        self.api, self.card, self.sink = FakeOllama(), FakeCard(), ListSink()
        self.api.card = self.card
        self.settings = Settings(data_dir=tmp_path, llm_unload_wait_s=0.3)

    def open(self) -> Any:
        return open_ollama_refiner(
            self.settings, RefineConfig(), self.sink, api=self.api, card=self.card
        )


@pytest.fixture
def ollama(tmp_path: Path) -> Ollama:
    return Ollama(tmp_path)


def test_LABEL_1_6_the_llm_is_asked_for_the_schema_and_leaves_the_card(ollama: Ollama) -> None:
    ollama.api.parts = [{"message": {"content": '{"subject":'}}, {"message": {"content": '"bus"}'}}]
    with ollama.open() as refiner:
        assert refiner.display == "Qwen3-1.7B (Q4_K_M)"
        assert refiner.refine("a red bus") == '{"subject":"bus"}'
        assert ollama.card.used > ollama.card.base
    assert ollama.card.used == ollama.card.base and not ollama.api.loaded
    body = next(c[1] for c in ollama.api.calls if c[0] == "chat")
    assert body["format"]["required"] == ["subject", "attributes", "setting", "style"]
    assert body["options"]["temperature"] == 0 and body["options"]["num_predict"] == 200
    assert body["messages"][-1] == {"role": "user", "content": "a red bus"}
    assert ollama.api.streams[0].closed
    assert {e["stage"] for e in ollama.sink.events} == {"refine"}


def test_BUG6_a_killed_job_leaves_ollama_a_deadline(ollama: Ollama) -> None:
    """Ollama outlives a killed job (ADR-0025 rule 18): every call tells it to unload by
    itself, where inference's calls tell it never to."""
    with ollama.open() as refiner:
        refiner.refine("a red bus")
        assert ollama.api.keep_alive == KEEP_ALIVE
        body = next(c[1] for c in ollama.api.calls if c[0] == "chat")
        assert body["keep_alive"] == KEEP_ALIVE


def test_BUG6_the_llm_leaves_the_card_when_refining_fails(ollama: Ollama) -> None:
    with pytest.raises(RuntimeError), ollama.open():
        raise RuntimeError("stopped")
    assert not ollama.api.loaded and ollama.card.used == ollama.card.base


def test_NFR_1_a_full_card_refuses_the_load(ollama: Ollama) -> None:
    ollama.card.used = 5_000.0
    with pytest.raises(VramInsufficient), ollama.open():
        pass
    assert not ollama.api.loaded


def test_LABEL_1_6_a_prompt_change_needs_a_new_version_number() -> None:
    """The prompt is not in the config, its version is: changing one without the other would
    let memoization reuse a version made with the old prompt. Update both here together."""
    digest = hashlib.sha256(PROMPT.encode()).hexdigest()[:12]
    assert (PROMPT_VERSION, digest) == (1, "d649753648f8")
    assert RefineConfig().prompt_version == PROMPT_VERSION
