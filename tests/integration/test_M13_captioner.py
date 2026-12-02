# pyright: basic, reportMissingImports=false
"""LLM-3.1's captioner route and BUG6 (ADR-0025 rule 8): Florence-2 as the inference
service's one GPU model, with the real holder, lease, VRAM manager and LLM adapter; the card,
the captioner's weights and Ollama are faked. Runs in the GPU worker's image (PyTorch)."""

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from stratal.core.bus import Bus  # noqa: E402
from stratal.core.errors import (  # noqa: E402
    CudaUnavailable,
    GpuBusy,
    GpuOom,
    LlmBusy,
    VramInsufficient,
)
from stratal.core.settings import get_settings  # noqa: E402
from stratal.db.engine import get_engine  # noqa: E402
from stratal.inference.captions import ImageDescriber  # noqa: E402
from stratal.inference.holder import ModelHolder  # noqa: E402
from stratal.inference.llm import LlmAdapter  # noqa: E402
from stratal.pretrained.catalog import STAMP, get_model, model_dir  # noqa: E402
from stratal.runtime.gpu_lease import HeldLease  # noqa: E402
from stratal.testing.fake_llm import FakeCard, FakeOllama  # noqa: E402
from stratal.testing.fake_models import FakeCaptioner, FakeGpu  # noqa: E402
from stratal.testing.fakes import ListSink  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.torch]
IMAGE = Image.new("RGB", (64, 48), "red")


class Card:
    tensor_device = "cpu"

    def __init__(self) -> None:
        self.gpu = FakeGpu()
        self.there = True

    def available(self) -> bool:
        return self.there

    def backend(self) -> FakeGpu:
        return self.gpu

    def prepare(self) -> None:
        pass


class LeakyCaptioner(FakeCaptioner):
    kept: list[Any] = []  # noqa: RUF012

    def close(self) -> None:
        LeakyCaptioner.kept.append(self._weights)
        super().close()


class Service:
    def __init__(self, tmp_path: Path) -> None:
        entry = get_model("qwen3-1.7b-q4km")
        folder = model_dir(tmp_path / "models", entry)
        folder.mkdir(parents=True)
        (folder / entry.files[0].path).write_bytes(b"gguf")
        (folder / STAMP).write_text("{}", encoding="utf-8")
        settings = get_settings().model_copy(
            update={
                "data_dir": tmp_path,
                "inference_idle_release_s": 0.0,
                "llm_unload_wait_s": 0.3,
                "inference_timeout_s": 0.3,
            }
        )
        self.card = Card()
        self.loads = 0
        self.oom_above: int | None = None
        self.captioner_type: type[FakeCaptioner] = FakeCaptioner
        self.leaks = 0
        self.sink = ListSink()

        def load() -> FakeCaptioner:
            self.loads += 1
            return self.captioner_type(gpu=self.card.gpu, oom_above=self.oom_above)

        def leaked() -> None:
            self.leaks += 1

        self.holder = ModelHolder(
            engine=get_engine(),
            settings=settings,
            bus=Bus(settings.redis_url, timeout_s=2.0),
            gpu=self.card,  # type: ignore[arg-type]
            sink=self.sink,
            on_leak=leaked,
            load_captioner=load,  # type: ignore[arg-type]
        )
        self.ollama, self.llm_card = FakeOllama(), FakeCard()
        self.ollama.card = self.llm_card
        self.llm = LlmAdapter(
            api=self.ollama,
            owner=self.holder,
            settings=settings,
            card=self.llm_card,
            sink=ListSink(),
        )
        self.holder.attach_llm(self.llm)
        self.describer = ImageDescriber(holder=self.holder, llm=self.llm)

    def describe(self) -> list[dict[str, Any]]:
        return list(self.describer.start(IMAGE))

    def answer(self) -> list[dict[str, Any]]:
        return list(self.llm.start([{"role": "user", "content": "Hi"}]).events())


@pytest.fixture
def service(bus: Bus, tmp_path: Path) -> Any:
    made = Service(tmp_path)
    yield made
    made.holder.shutdown()
    LeakyCaptioner.kept.clear()


def test_LLM_3_1_an_image_is_described_on_the_gpu_and_the_model_stays_for_the_next(
    service: Service,
) -> None:
    events = service.describe()
    assert [e["event"] for e in events] == ["meta", "token", "done"]
    assert events[0]["route"] == "captioner" and events[0]["cold_start"] is True
    assert events[1]["text"] == "a red picture, 64 by 48"
    again = service.describe()
    assert again[0]["cold_start"] is False and again[0]["load_ms"] is None
    assert service.loads == 1
    assert service.holder.status()["lease_held"] is True


def test_RUN_1_4_the_llm_leaves_the_card_before_the_captioner_loads(service: Service) -> None:
    service.answer()
    assert service.llm.loaded
    service.describe()
    assert not service.llm.loaded and service.llm_card.used == service.llm_card.base
    assert service.card.gpu.allocated > 0


def test_RUN_1_4_the_captioner_leaves_the_card_before_the_llm_loads(service: Service) -> None:
    service.describe()
    service.answer()
    assert service.card.gpu.allocated == 0 and service.llm.loaded
    service.describe()
    assert service.loads == 2


def test_BUG6_an_idle_captioner_gives_the_gpu_back(service: Service) -> None:
    service.describe()
    assert service.holder.tick() == "idle"
    assert service.card.gpu.allocated == 0
    job = HeldLease(get_engine(), holder="job_9003")
    assert job.try_acquire() is True
    job.release()


def test_BUG5_a_captioner_that_leaks_restarts_the_service(service: Service) -> None:
    service.captioner_type = LeakyCaptioner
    service.describe()
    service.holder.tick()
    assert service.leaks == 1


def test_LLM_3_2_gpu_busy_names_the_job_and_nothing_loads(service: Service) -> None:
    job = HeldLease(get_engine(), holder="job_0181")
    assert job.try_acquire()
    try:
        with pytest.raises(GpuBusy, match="job_0181"):
            service.describe()
    finally:
        job.release()
    assert service.loads == 0


def test_LLM_3_2_no_gpu_and_out_of_memory_are_clear_errors(service: Service) -> None:
    service.card.there = False
    with pytest.raises(CudaUnavailable):
        service.describe()
    service.card.there = True
    service.oom_above = 0
    with pytest.raises(GpuOom):
        service.describe()
    service.oom_above = None
    service.holder.tick()
    assert service.describe()[1]["text"], "the next image is described"


def test_RUN_1_4_an_image_waits_for_the_answer_in_progress(service: Service) -> None:
    """The describer waits in the LLM's queue, so the LLM is never unloaded under an answer,
    and the LLM cannot load while an image is being described."""
    service.ollama.gate = threading.Event()
    events = service.llm.start([{"role": "user", "content": "Hi"}]).events()
    next(events)
    with pytest.raises(LlmBusy):
        service.describe()
    assert service.loads == 0 and service.llm.loaded
    service.ollama.gate.set()
    list(events)
    assert service.describe()[-1]["event"] == "done"
    with service.llm.holding_slot(), pytest.raises(LlmBusy):
        service.answer()


def test_REG_1_5_removing_the_captioner_unloads_it(service: Service) -> None:
    service.describe()
    service.holder.release_captioner()
    assert service.card.gpu.allocated == 0
    assert service.describe()[0]["cold_start"] is True


def test_BUG6_an_llm_that_keeps_the_card_stops_the_captioner(service: Service) -> None:
    service.answer()
    service.llm_card.stuck = True
    with pytest.raises(VramInsufficient):
        service.describe()
    assert service.loads == 0
    assert service.holder.status()["lease_held"] is True, "no job loads onto a full card"
    service.llm_card.stuck = False
    service.llm_card.used = service.llm_card.base
    assert service.describe()[-1]["event"] == "done"


def test_RUN_1_4_the_captioner_leaves_the_card_before_a_predict_model_loads(
    service: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    service.describe()
    seen: list[float] = []

    def load(version: Any, lineage: Any, device: str) -> Any:
        seen.append(service.card.gpu.allocated)
        raise RuntimeError("far enough")

    version = SimpleNamespace(id="mv_000000000001", parameters=1)
    monkeypatch.setattr(service.holder, "_check", lambda _id: (version, version))
    monkeypatch.setattr(service.holder, "_gpu_unavailable", lambda: None)
    monkeypatch.setattr(service.holder, "_load", load)
    with pytest.raises(RuntimeError, match="far enough"):
        service.holder._place("mv_000000000001")
    assert seen == [0.0]
