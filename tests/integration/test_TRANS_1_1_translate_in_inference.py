# pyright: basic, reportMissingImports=false
"""TRANS-1.1 in ``inference`` (ADR-0028 rules 2 to 7): MarianMT as the service's one GPU model,
with the real holder, lease and VRAM manager; the card and the model are faked. Runs in the GPU
worker's image (PyTorch), as the captioner's test does."""

import json
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from stratal.core.bus import Bus  # noqa: E402
from stratal.core.errors import GpuBusy, GpuOom  # noqa: E402
from stratal.core.settings import get_settings  # noqa: E402
from stratal.db.engine import get_engine  # noqa: E402
from stratal.inference.app import create_inference_app  # noqa: E402
from stratal.inference.holder import ModelHolder  # noqa: E402
from stratal.label.models import ModelInfo  # noqa: E402
from stratal.runtime.gpu_lease import HeldLease  # noqa: E402
from stratal.testing.fake_models import FakeCaptioner, FakeGpu, FakeWeights  # noqa: E402
from stratal.testing.fakes import ListSink  # noqa: E402
from stratal.translate.batches import BackendOutOfMemory  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.torch]


class Card:
    tensor_device = "cpu"

    def __init__(self) -> None:
        self.gpu = FakeGpu()

    def available(self) -> bool:
        return True

    def backend(self) -> FakeGpu:
        return self.gpu

    def prepare(self) -> None:
        pass


class FakeTranslator:
    """Upper-cases each sentence and tags it with the target, as a translation."""

    def __init__(self, gpu: FakeGpu, name: str, prefix: str, oom: bool) -> None:
        self._weights: FakeWeights | None = FakeWeights(gpu, 150.0)
        self._info = ModelInfo(name, "1" * 40, name, "fp16")
        self.prefix, self.oom = prefix, oom

    @property
    def info(self) -> ModelInfo:
        return self._info

    def token_count(self, text: str) -> int:
        return len(text.split())

    def translate(self, texts: list[str], max_new_tokens: int) -> list[str]:
        if self.oom:
            raise BackendOutOfMemory()
        return [f"{self.prefix}{t.upper()}" for t in texts]

    def close(self) -> None:
        self._weights = None


class Service:
    def __init__(self, tmp_path: Path) -> None:
        settings = get_settings().model_copy(
            update={"data_dir": tmp_path, "inference_idle_release_s": 0.0}
        )
        self.card = Card()
        self.loaded: list[str] = []
        self.oom = False

        def load(name: str, prefix: str, adapter_dir: Path | None) -> FakeTranslator:
            self.loaded.append(name)
            return FakeTranslator(self.card.gpu, name, prefix, self.oom)

        self.captioner_loads = 0

        def load_captioner() -> FakeCaptioner:
            self.captioner_loads += 1
            return FakeCaptioner(gpu=self.card.gpu)

        self.holder = ModelHolder(
            engine=get_engine(),
            settings=settings,
            bus=Bus(settings.redis_url, timeout_s=2.0),
            gpu=self.card,  # type: ignore[arg-type]
            sink=ListSink(),
            load_captioner=load_captioner,  # type: ignore[arg-type]
            load_translator=load,
        )


@pytest.fixture
def service(bus: Bus, tmp_path: Path) -> Any:
    made = Service(tmp_path)
    yield made
    made.holder.shutdown()


def test_TRANS_1_1_AC1_each_direction_translates_and_the_model_stays(service: Service) -> None:
    out = service.holder.translate("A black box. It was not wanted.", target="hi")
    assert out["text"] == "A BLACK BOX. IT WAS NOT WANTED."
    assert out["source"] == "en" and out["detected"] is True and out["sentences"] == 2
    assert out["model"] == "opus-mt-en-hi" and out["load_ms"] is not None
    again = service.holder.translate("Second request.", target="hi")
    assert again["load_ms"] is None and service.loaded == ["opus-mt-en-hi"]
    kn = service.holder.translate("Good morning.", target="kn")
    assert kn["model"] == "opus-mt-en-dra" and kn["text"] == ">>kan<< GOOD MORNING."
    back = service.holder.translate("ಶುಭೋದಯ.", target="en")
    assert back["source"] == "kn" and back["model"] == "opus-mt-dra-en"
    assert service.loaded == ["opus-mt-en-hi", "opus-mt-en-dra", "opus-mt-dra-en"]
    assert service.holder.status()["translator"] == "opus-mt-dra-en"


def test_TRANS_1_1_one_gpu_model_and_the_card_given_back(service: Service) -> None:
    service.holder.translate("Hello.", target="hi")
    used = service.card.gpu.allocated
    assert used > 0
    service.holder.caption(Image.new("RGB", (8, 8)))
    assert service.holder.status()["translator"] is None  # the captioner took its place
    assert service.holder.tick() == "idle"
    assert service.card.gpu.allocated == 0


def test_TRANS_1_1_gpu_busy_and_out_of_memory(service: Service) -> None:
    job = HeldLease(get_engine(), holder="job_0305")
    assert job.try_acquire()
    try:
        with pytest.raises(GpuBusy, match="job_0305"):
            service.holder.translate("Hello.", target="hi")
    finally:
        job.release()
    assert service.loaded == []
    service.oom = True
    with pytest.raises(GpuOom):
        service.holder.translate("Hello.", target="hi")


def test_TRANS_1_1_the_endpoint_and_its_refusals(service: Service) -> None:
    client = TestClient(
        create_inference_app(service.holder, lambda **_: None, None, None, None, None, None, None)
    )
    ok = client.post("/translate", json={"text": "Hello.", "target": "hi"})
    assert ok.status_code == 200 and ok.json()["text"] == "HELLO."
    refused = client.post("/translate", json={"text": "नमस्ते।", "target": "kn"})
    assert refused.status_code == 422 and refused.json()["code"] == "pair_unsupported"
    long = client.post("/translate", json={"text": "x " * 1001, "target": "hi"})
    assert long.json()["code"] == "text_too_long"
    nothing = client.post("/translate", json={"text": "12:05", "target": "hi"})
    assert nothing.json()["code"] == "no_text"
    marathi = client.post("/translate", json={"text": "Hello.", "target": "mr"})
    assert marathi.status_code == 422 and marathi.json()["code"] == "pair_unsupported"
    assert marathi.json()["detail"] == "Fast does not translate Marathi."
    klingon = client.post("/translate", json={"text": "Hello.", "target": "tlh"})
    assert klingon.status_code == 422 and klingon.json()["code"] == "validation_error"


def test_TRANS_1_1_fast_adds_tamil_telugu_and_malayalam(service: Service) -> None:
    """ADR-0028 Addendum B1: en-dra's other target tags, and dra-en back."""
    ta = service.holder.translate("Good morning.", target="ta")
    assert ta["model"] == "opus-mt-en-dra" and ta["text"] == ">>tam<< GOOD MORNING."
    te = service.holder.translate("Good morning.", target="te")
    assert te["text"] == ">>tel<< GOOD MORNING."
    back = service.holder.translate("காலை வணக்கம்.", target="en")
    assert back["source"] == "ta" and back["detected"] is True and back["model"] == "opus-mt-dra-en"


def test_TRANS_1_1_chat_translate_streams_meta_answer_and_done(service: Service) -> None:
    """ADR-0028 rule 33: *Fast* in chat is ``/chat`` in mode ``translate``; a refusal is a
    problem document before the stream."""
    client = TestClient(
        create_inference_app(service.holder, lambda **_: None, None, None, None, None, None, None)
    )
    body = {"mode": "translate", "question": "A box. Not wanted.", "target": "hi"}
    response = client.post("/chat", json=body)
    assert response.status_code == 200, response.text
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert [e["event"] for e in events] == ["meta", "answer", "done"]
    meta, answer, done = events
    assert (meta["route"], meta["engine"], meta["model"]) == ("translator", "fast", "opus-mt-en-hi")
    assert meta["cold_start"] is True and meta["detected"] is True
    assert answer["text"] == "A BOX. NOT WANTED."
    assert answer["pairs"] == [
        {"source": "A box.", "text": "A BOX."},
        {"source": "Not wanted.", "text": "NOT WANTED."},
    ]
    assert answer["licence"] and answer["sentences"] == 2
    assert done["total_ms"] >= 0 and done["sentences"] == 2
    refused = client.post("/chat", json={**body, "question": "नमस्ते।", "target": "kn"})
    assert refused.status_code == 422 and refused.json()["code"] == "pair_unsupported"
    missing = client.post("/chat", json={"mode": "translate", "question": "Hi."})
    assert missing.status_code == 422


def test_TRANS_1_1_chat_caption_is_the_captioner_alone(service: Service) -> None:
    """ADR-0028 rule 34: *Caption* streams the describer's events; no image is a 422."""
    seen: list[Any] = []

    def describe(image: Any) -> Any:
        seen.append(image)
        return iter([{"event": "meta", "route": "captioner"}, {"event": "token", "text": "A."}])

    client = TestClient(
        create_inference_app(
            service.holder,
            lambda **kw: ("decoded", kw["image_b64"]),
            None,
            None,
            None,
            None,
            None,
            None,
            describe,
        )
    )
    response = client.post("/chat", json={"mode": "caption", "image_b64": "aGk="})
    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert [e["event"] for e in events] == ["meta", "token"]
    assert seen == [("decoded", "aGk=")]
    assert client.post("/chat", json={"mode": "caption"}).status_code == 422
