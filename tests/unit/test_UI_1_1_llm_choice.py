"""UI-1.1 (slice), ADR-0024 rule 6: chat's LLM picked per answer, and the inference
service letting go of a downloaded model before its files are removed.

A second LLM is not on the allow-list yet, so one is made here from the first, under
another name and revision; Ollama, the card and the lease owner are fakes.
"""

import dataclasses
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from stratal.core.errors import ModelNotAllowed, ModelNotPulled
from stratal.core.settings import Settings
from stratal.inference import llm as llm_module
from stratal.inference.app import create_inference_app
from stratal.inference.llm import LlmAdapter, ollama_name
from stratal.pretrained import catalog
from stratal.pretrained.catalog import STAMP, PretrainedModel, get_model, model_dir
from stratal.testing.fake_llm import FakeCard, FakeOllama
from stratal.testing.fakes import ListSink

FIRST = get_model("qwen3-1.7b-q4km")
SECOND = dataclasses.replace(FIRST, name="tiny-0.5b-q4km", display="Tiny 0.5B", revision="b" * 40)


class Owner:
    def claim_gpu_for_llm(self) -> None:
        pass

    def note_gpu_use(self) -> None:
        pass


def _pull(models: Path, entry: PretrainedModel) -> None:
    folder = model_dir(models, entry)
    folder.mkdir(parents=True)
    (folder / entry.files[0].path).write_bytes(b"gguf")
    (folder / STAMP).write_text("{}", encoding="utf-8")


@pytest.fixture
def adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[LlmAdapter, FakeOllama, FakeCard]:
    monkeypatch.setattr(catalog, "CATALOG", {**catalog.CATALOG, SECOND.name: SECOND})
    monkeypatch.setattr(llm_module, "get_model", catalog.get_model)
    _pull(tmp_path / "models", FIRST)
    _pull(tmp_path / "models", SECOND)
    api, card = FakeOllama(), FakeCard()
    api.card = card
    settings = Settings(data_dir=tmp_path, llm_unload_wait_s=0.3, inference_timeout_s=2.0)
    llm = LlmAdapter(api=api, owner=Owner(), settings=settings, card=card, sink=ListSink())
    return llm, api, card


def _ask(adapter: LlmAdapter, model: str | None = None) -> list[dict[str, Any]]:
    return list(adapter.start([{"role": "user", "content": "Hi"}], model=model).events())


def test_UI_1_1_the_llm_picked_answers_after_the_last_one_is_unloaded(adapter: Any) -> None:
    llm, api, card = adapter
    assert _ask(llm)[0]["model"] == FIRST.name
    api.calls.clear()

    events = _ask(llm, SECOND.name)

    assert events[0]["model"] == SECOND.name and events[0]["cold_start"] is True
    assert events[0]["display"] == "Tiny 0.5B"
    order = [c[0] for c in api.calls]
    assert order.index("unload") < order.index("create") < order.index("load")
    assert ("unload", ollama_name(FIRST)) in api.calls
    created = next(c[1] for c in api.calls if c[0] == "create")
    assert created[0] == ollama_name(SECOND) and created[0] != ollama_name(FIRST)
    chat = [c[1] for c in api.calls if c[0] == "chat"][-1]
    assert chat["model"] == ollama_name(SECOND)
    assert llm.status()["catalog_name"] == SECOND.name
    assert _ask(llm, SECOND.name)[0]["cold_start"] is False  # no switch: stays loaded
    assert card.used > card.base


def test_UI_1_1_the_same_llm_named_again_does_not_reload(adapter: Any) -> None:
    llm, api, _ = adapter
    _ask(llm, FIRST.name)
    loads = sum(1 for c in api.calls if c[0] == "load")
    _ask(llm, FIRST.name)
    _ask(llm)
    assert sum(1 for c in api.calls if c[0] == "load") == loads


def test_UI_1_1_a_model_that_is_not_an_llm_or_not_pulled_is_refused(
    adapter: Any, tmp_path: Path
) -> None:
    llm, api, _ = adapter
    with pytest.raises(ModelNotAllowed, match="not a language model"):
        llm.start([{"role": "user", "content": "Hi"}], model="bge-small-en-v1.5")
    with pytest.raises(ModelNotAllowed, match="allow-list"):
        llm.start([{"role": "user", "content": "Hi"}], model="nope-1b")
    (model_dir(tmp_path / "models", SECOND) / STAMP).unlink()
    with pytest.raises(ModelNotPulled):
        llm.start([{"role": "user", "content": "Hi"}], model=SECOND.name)
    assert not any(c[0] == "load" for c in api.calls)
    assert _ask(llm)[0]["model"] == FIRST.name  # each refusal gave the slot back


def test_REG_1_5_release_unloads_and_deletes_the_ollama_copy(adapter: Any) -> None:
    llm, api, card = adapter
    _ask(llm)
    assert llm.release(FIRST.name) is True
    assert ("delete", ollama_name(FIRST)) in api.calls and not llm.loaded
    assert card.used == card.base and ollama_name(FIRST) not in api.models()
    assert llm.release(SECOND.name) is True  # never built: nothing to delete
    assert ("delete", ollama_name(SECOND)) not in api.calls


def test_REG_1_5_release_is_refused_while_an_answer_runs(adapter: Any) -> None:
    llm, api, _ = adapter
    api.gate = threading.Event()
    events = llm.start([{"role": "user", "content": "Hi"}]).events()
    next(events)  # meta: the answer holds the slot
    assert llm.release(FIRST.name) is False
    assert not any(c[0] == "delete" for c in api.calls)
    api.gate.set()
    list(events)
    assert llm.release(FIRST.name) is True


# ---------------------------------------------------------------------------- /release


class Chatter:
    def __init__(self, busy: bool = False) -> None:
        self.released: list[str] = []
        self.busy = busy

    def start(self, messages: Any, **_: Any) -> Any:
        raise AssertionError("not asked")

    def status(self) -> dict[str, Any]:
        return {}

    def release(self, name: str) -> bool:
        self.released.append(name)
        return not self.busy


class Cache:
    def __init__(self) -> None:
        self.released = 0
        self.forgotten: list[str] = []

    def release(self) -> None:
        self.released += 1

    def forget(self, versions: Sequence[str]) -> None:
        self.forgotten.extend(versions)

    def search(self, *_: Any, **__: Any) -> Any:
        raise AssertionError("not asked")


class NoPredictor:
    def status(self) -> dict[str, Any]:
        return {}


def _service(chatter: Chatter, images: Cache, retriever: Cache) -> TestClient:
    app = create_inference_app(
        NoPredictor(),  # type: ignore[arg-type]
        lambda **_: None,  # pyright: ignore[reportUnknownLambdaType]
        chatter,
        None,
        images,
        retriever,
    )
    return TestClient(app)


def test_REG_1_5_release_reaches_what_holds_each_role() -> None:
    chatter, images, retriever = Chatter(), Cache(), Cache()
    client = _service(chatter, images, retriever)
    models = ["qwen3-1.7b-q4km", "bge-small-en-v1.5", "clip-vit-b-32-laion2b", "blip-large"]
    answer = client.post("/release", json={"models": models, "versions": ["ds_0123456789ab"]})
    assert answer.json() == {"released": models, "busy": []}
    assert chatter.released == ["qwen3-1.7b-q4km"]
    assert (retriever.released, images.released) == (1, 1)
    assert retriever.forgotten == images.forgotten == ["ds_0123456789ab"]


def test_REG_1_5_release_names_an_llm_that_is_answering() -> None:
    client = _service(Chatter(busy=True), Cache(), Cache())
    answer = client.post("/release", json={"models": ["qwen3-1.7b-q4km"]}).json()
    assert answer == {"released": [], "busy": ["qwen3-1.7b-q4km"]}
    refused = client.post("/release", json={"models": ["nope-1b"]})
    assert refused.status_code == 422 and refused.json()["code"] == "model_not_allowed"
