# pyright: basic, reportMissingImports=false
# PyTorch exists only in the GPU and ML images, so this module is checked in
# basic mode (DECISIONS.md, "untyped libraries behind one module each").
"""The one model the inference service holds, and where it runs (ADR-0016 rules 2 to 6).

- **One model at a time.** A request for another version unloads the current one
  first; a GPU unload goes through the VRAM manager, which proves memory is back
  at its baseline. If it is not, the process exits and Compose restarts it.
- **GPU or CPU per request (decision 2).** A model on the GPU is used there. Else
  the lease is tried once, without waiting; if a job holds it, a model under
  ``inference_cpu_max_parameters`` runs on the CPU and a larger one is refused
  with ``gpu_busy`` naming the holder. Every result says which device served it.
- **The GPU is given back** after ``inference_idle_release_s`` without a GPU
  request, and at once when a job is waiting for the lease (``stratal:gpu:wanted``).
- **It reports what it holds** in ``stratal:inference:loaded``, set before the
  weights are read, and reads them under the lineage's lock, so retention never
  deletes a version while it is being loaded or served (REG-2.8).
- **Only with a working ``TrainingState.close()`` (RUN-1.4)** is the GPU used: it is
  tried once on a tiny CPU model, and without it no GPU unload could be proven. Then
  small models are served on the CPU, larger ones are refused, and the reason says
  why (the owner's choice, 2026-11-18). ``close()`` exists since 2026-11-19.

Weights are read from the registry's safetensors with the model rebuilt from its
spec; nothing is unpickled (NFR-8).

Since M10 (ADR-0019 rules 20 and 21) it also serves tables and texts: a classical
model's skops pipeline (on the CPU, never taking the lease; it counts as the one
model held), and table and text networks, whose input is encoded with the
version's own ``preprocess.json`` or its dataset version's vocabulary.
"""

import base64
import binascii
import contextlib
import gc
import io
import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import torch
from PIL import Image, UnidentifiedImageError
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session
from torch import nn

from stratal.build.shapes import Shape
from stratal.core.bus import Bus
from stratal.core.errors import (
    Conflict,
    CudaUnavailable,
    GpuBusy,
    GpuOom,
    LlmUnavailable,
    NotFound,
    ValidationFailed,
    VramInsufficient,
    WeightsDeleted,
    WrongInput,
)
from stratal.core.logging import get_logger
from stratal.core.settings import Settings
from stratal.data import registry
from stratal.data.records import META_TABLE_SCHEMA
from stratal.data.tokenize import Vocabulary, vocab_of
from stratal.inference import inputs
from stratal.inference.captions import WORKING_MB
from stratal.label.models import Captioner, GpuBackend, ModelInfo
from stratal.label.vram import VramManager
from stratal.mon.events import utc_now
from stratal.mon.sink import EventSink, LogSink
from stratal.pretrained.catalog import get_model
from stratal.registry import store
from stratal.runtime.gpu_lease import HeldLease, current_holder
from stratal.storage.blobs import BlobStore
from stratal.storage.manifest import read_metadata
from stratal.train.config import ModelSpec
from stratal.train.data import to_tensor
from stratal.train.memory import TrainingState
from stratal.train.reference import build_model
from stratal.train.table_input import with_table_input
from stratal.train.table_prep import PREPROCESS_FILE, TablePrep
from stratal.train.weights import read_tensors
from stratal.translate.batches import TranslateOutOfMemory, translate_batches
from stratal.translate.pairs import (
    FAST_LANGUAGES,
    Direction,
    check_text,
    detect_language,
    direction,
    join_sentences,
    split_sentences,
)

log = get_logger(__name__)

Device = Literal["cpu", "gpu"]
VRAM_FRACTION = 0.85
"""The per-process cap (ADR-0006 rule 8)."""
MB = 2**20
TOP_K = 5
CAPTIONER = "florence-2-base"


class GpuSide(Protocol):
    """The card as the holder uses it. :class:`TorchGpuSide` on the real card; tests
    pass a fake that counts memory without CUDA."""

    tensor_device: str

    def available(self) -> bool: ...
    def backend(self) -> GpuBackend: ...
    def prepare(self) -> None: ...
    def to_device(self, model: nn.Module) -> nn.Module: ...


class TorchGpuSide:
    tensor_device = "cuda"

    def __init__(self) -> None:
        self._prepared = False

    def available(self) -> bool:
        return torch.cuda.is_available()

    def backend(self) -> GpuBackend:
        from stratal.label.hf import TorchGpu

        return TorchGpu()

    def prepare(self) -> None:
        if not self._prepared:  # before the first allocation (ADR-0006 rule 8)
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
            self._prepared = True

    def to_device(self, model: nn.Module) -> nn.Module:
        return model.to("cuda")


def close_written(state_cls: type[TrainingState] = TrainingState) -> bool:
    """Whether ``TrainingState.close`` (RUN-1.4) works: tried on a tiny CPU
    model with no optimizer, as inference uses it (its contract's rule 6)."""
    probe = nn.Linear(1, 1)
    try:
        state_cls(probe, None, info=ModelInfo("probe", "probe", "probe", "fp32")).close()
    except NotImplementedError:
        return False
    except Exception as exc:  # written, but not for a model without an optimizer
        log.warning("training_state_close_failed", reason=str(exc))
        return False
    return True


def _exit_for_restart() -> None:
    """A GPU unload left memory behind (BUG5): exit, so Compose restarts us (rule 3)."""
    log.error("inference_unload_leaked", action="exiting so the container restarts")
    os._exit(3)


@dataclass
class _Loaded:
    version_id: str
    lineage_id: str
    name: str
    device: Device
    classes: list[str]
    shape: tuple[int, int, int]
    parameters: int
    model: nn.Module | None = None
    """The CPU model; a GPU model is held only by its TrainingState in the VRAM manager."""
    state: TrainingState | None = None
    since: str = field(default_factory=lambda: utc_now().isoformat())
    task: str = "classification"
    prep: TablePrep | None = None
    """A table network's fitted encoding (ADR-0019 rule 13)."""
    vocab: Vocabulary | None = None
    length: int = 0
    """A text network's vocabulary and L (ADR-0019 rule 11)."""
    classical: inputs.ClassicalModel | None = None
    """A classical model's pipeline, always on the CPU (ADR-0019 rule 20)."""
    lm_tokenizer: Any = None
    lm_ctx_len: int = 256
    lm_eos_id: int | None = None
    """A from-scratch LM's subword tokenizer, context length, and EOS ID (LLM-6.1, ADR-0031)."""
    adapter_role: str | None = None
    """For REG-1.7 adapters: encoder_base, vision_base, seq2seq_base, or translator."""
    hf_tokenizer: Any = None
    hf_image_processor: Any = None
    hf_max_tokens: int = 128
    hf_image_size: int = 224
    hf_prefix: str = ""


def decode_image(*, image_b64: str | None, blob: str | None, data_dir: Path) -> Image.Image:
    """The request's image: uploaded bytes, or a blob of the data folder by its SHA-256."""
    if (image_b64 is None) == (blob is None):
        raise ValidationFailed(
            "Send exactly one of image_b64 and blob.",
            errors=[{"loc": ["body"], "msg": "one of image_b64, blob", "code": "invalid"}],
        )
    if blob is not None:
        blobs = BlobStore(data_dir)
        if not blobs.exists(blob):
            raise NotFound(f"No blob {blob}.")
        source: Any = blobs.path_for(blob)
    else:
        try:
            source = io.BytesIO(base64.b64decode(str(image_b64), validate=True))
        except (binascii.Error, ValueError):
            raise ValidationFailed(
                "image_b64 is not valid base64.",
                errors=[{"loc": ["body", "image_b64"], "msg": "not base64", "code": "invalid"}],
            ) from None
    try:
        with Image.open(source) as image:
            image.load()
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise ValidationFailed(
            "The image could not be decoded.",
            suggested_action="Send a JPEG, PNG or WebP image.",
        ) from None


def prepare_input(image: Image.Image, shape: tuple[int, int, int]) -> torch.Tensor:
    """Resized to the model's input as the preprocess stage resizes (LANCZOS), and
    normalised as the training data is (``to_tensor``)."""
    _, height, width = shape
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    return to_tensor(image).unsqueeze(0)


class ModelHolder:
    """Holds at most one model and serves predictions from it. Thread-safe: requests and
    the background check take one lock, so a release waits for a request in flight."""

    def __init__(
        self,
        *,
        engine: Engine,
        settings: Settings,
        bus: Bus,
        gpu: GpuSide | None = None,
        state_cls: type[TrainingState] = TrainingState,
        on_leak: Callable[[], None] = _exit_for_restart,
        sink: EventSink | None = None,
        load_captioner: Callable[[], Captioner] | None = None,
        load_translator: Callable[[str, str, Path | None], Any] | None = None,
    ) -> None:
        self._engine = engine
        self._settings = settings
        self._bus = bus
        self._load_captioner = load_captioner
        self._captioner: Captioner | None = None
        self._load_translator = load_translator
        self._translator: Any = None  # a MarianTranslator (TRANS-1.1, ADR-0028 rule 2)
        self._translator_key: tuple[str, str | None] | None = None
        self._gpu: GpuSide = gpu or TorchGpuSide()
        self._state_cls = state_cls
        self._on_leak = on_leak
        self._sink: EventSink = sink or LogSink()
        self._lock = threading.RLock()
        self._lease = HeldLease(engine, holder="inference")
        self._loaded: _Loaded | None = None
        self._manager: VramManager | None = None
        self._last_gpu_use = 0.0
        self._last_sweep = float("-inf")
        self._close_written: bool | None = None
        self._llm: Any = None  # stratal.inference.llm.LlmAdapter, once attached (ADR-0021)

    # ------------------------------------------------------------------ the LLM (ADR-0021 rule 3)
    def attach_llm(self, llm: Any) -> None:
        """The LLM counts as this service's one GPU model and shares its lease."""
        self._llm = llm

    def claim_gpu_for_llm(self) -> None:
        """Take the lease for the LLM and unload a ``/predict`` model from the GPU first;
        ``gpu_busy`` naming the holder if a job has it (rule 4)."""
        with self._lock:
            if not self._gpu.available():
                raise CudaUnavailable(
                    "This container has no CUDA device, and the LLM runs only on the GPU.",
                    suggested_action="See ERRORS.md E-012: restart Docker Desktop's GPU support.",
                )
            if not self._lease.try_acquire():
                holder = current_holder(self._engine) or "another process"
                raise GpuBusy(
                    f"The GPU is in use by {holder}. The LLM needs the GPU and does not run on "
                    "the CPU.",
                    suggested_action="Try again when the job finishes, or pause it.",
                )
            if self._loaded is not None and self._loaded.device == "gpu":
                self._unload()
            self._unload_captioner()
            self._unload_translator()
            self._last_gpu_use = time.monotonic()

    # ------------------------------------------------------------------ the captioner
    def caption(self, image: Image.Image) -> tuple[str, ModelInfo, float | None]:
        """Describe one image with Florence-2, the service's one GPU model while it is loaded
        (ADR-0025 rule 8): the LLM or a ``/predict`` model is unloaded first. Its caller holds
        the LLM's answer slot, so no answer is running. Never on the CPU."""
        with self._lock:
            if self._load_captioner is None or not self._gpu.available():
                raise CudaUnavailable(
                    "This container has no CUDA device, and images are described on the GPU only.",
                    suggested_action="See ERRORS.md E-012: restart Docker Desktop's GPU support.",
                )
            if not self._lease.try_acquire():
                holder = current_holder(self._engine) or "another process"
                raise GpuBusy(
                    f"The GPU is in use by {holder}. Images are described on the GPU only.",
                    suggested_action="Try again when the job finishes, or pause it.",
                )
            load_ms: float | None = None
            if self._captioner is None:
                load_ms = self._place_captioner(self._load_captioner)
            captioner = self._captioner
            assert captioner is not None
            try:
                [text] = captioner.caption([image])
            finally:
                info = captioner.info
                del captioner  # the manager holds the only reference (RUN-1.4)
                self._last_gpu_use = time.monotonic()
            return text, info, load_ms

    def _place_captioner(self, load: Callable[[], Captioner]) -> float:
        started = time.monotonic()
        if not self._llm_off_gpu("an image is to be described"):
            raise VramInsufficient(
                "The LLM did not give the GPU back, so the captioner cannot load.",
                suggested_action="Restart the ollama service: docker compose restart ollama",
            )
        if self._loaded is not None and self._loaded.device == "gpu":
            self._unload()
        self._unload_translator()
        self._gpu.prepare()
        if self._manager is None:
            self._manager = VramManager(self._gpu.backend(), sink=self._sink, stage="inference")
        entry = get_model(CAPTIONER)
        try:
            self._captioner = self._manager.load(
                load, name=entry.display, estimate_mb=entry.weights_bytes / MB + WORKING_MB
            )
        except BaseException:
            self._lease.release()  # nothing is on the card: give it back at once
            raise
        return round(1000 * (time.monotonic() - started), 1)

    def _unload_captioner(self) -> None:
        if self._captioner is None:
            return
        self._captioner = None
        assert self._manager is not None
        if not self._manager.unload().returned_to_baseline:
            self._on_leak()

    def release_captioner(self) -> None:
        """Let go of the captioner before its files are removed (ADR-0024 rule 6)."""
        with self._lock:
            self._unload_captioner()

    # ------------------------------------------------------------------ the translator
    def translate(
        self,
        text: str,
        *,
        target: str,
        source: str | None = None,
        adapter_version_id: str | None = None,
    ) -> dict[str, Any]:
        """Translate ``text`` with MarianMT on the card (TRANS-1.1, ADR-0028 rules 1 to 5).

        The service's one GPU model while loaded, as the captioner (ADR-0025 rule 8): the
        LLM, a ``/predict`` model or the captioner is unloaded first; ``gpu_busy`` while a job
        holds the lease; released after idle or when a job waits (:meth:`tick`)."""
        text = check_text(text)
        detected = source is None
        source = detect_language(text, FAST_LANGUAGES) if source is None else source
        way = direction(source, target)
        adapter_dir: Path | None = None
        adapter_name: str | None = None
        if adapter_version_id is not None:  # rule 6: on its exact base and direction
            from stratal.translate.adapters import check_adapter

            with Session(self._engine) as session:
                adapter = check_adapter(
                    session, self._settings.data_dir, adapter_version_id, source, target
                )
            adapter_dir, adapter_name = adapter.folder, adapter.lineage
        sentences, breaks = split_sentences(text)
        with self._lock:
            if self._load_translator is None or not self._gpu.available():
                raise CudaUnavailable(
                    "This container has no CUDA device, and translation runs on the GPU.",
                    suggested_action="See ERRORS.md E-012: restart Docker Desktop's GPU support.",
                )
            if not self._lease.try_acquire():
                holder = current_holder(self._engine) or "another process"
                raise GpuBusy(
                    f"The GPU is in use by {holder}. Translation runs on the GPU.",
                    suggested_action="Try again when the job finishes, or pause it.",
                )
            load_ms: float | None = None
            key = (way.model, adapter_version_id)
            if self._translator is None or self._translator_key != key:
                load_ms = self._place_translator(way, adapter_dir, key)
            translator = self._translator
            assert translator is not None
            # en-dra serves four targets: the tag is this request's, not the load's (Addendum B1).
            translator.prefix = way.prefix
            started = time.monotonic()
            try:
                done = translate_batches(sentences, translator)
            except TranslateOutOfMemory as error:
                raise GpuOom(
                    f"Out of GPU memory translating a sentence of {error.tokens} tokens.",
                    suggested_action="Split the sentence, or try again when the card is free.",
                ) from error
            finally:
                self._last_gpu_use = time.monotonic()
            info = translator.info
            translations = [t or "" for t in done.texts]
            return {
                "text": join_sentences(translations, breaks),
                "pairs": [
                    {"source": s, "text": t} for s, t in zip(sentences, translations, strict=True)
                ],
                "source": source,
                "target": target,
                "detected": detected,
                "model": info.name,
                "revision": info.revision,
                "display": info.display,
                "adapter_version_id": adapter_version_id,
                "adapter_name": adapter_name,
                "sentences": len(sentences),
                "load_ms": load_ms,
                "translate_ms": round(1000 * (time.monotonic() - started), 1),
            }

    def _place_translator(
        self, way: Direction, adapter_dir: Path | None, key: tuple[str, str | None]
    ) -> float:
        started = time.monotonic()
        if not self._llm_off_gpu("a translation is to be made"):
            raise VramInsufficient(
                "The LLM did not give the GPU back, so the translator cannot load.",
                suggested_action="Restart the ollama service: docker compose restart ollama",
            )
        if self._loaded is not None and self._loaded.device == "gpu":
            self._unload()
        self._unload_captioner()
        self._unload_translator()
        self._gpu.prepare()
        if self._manager is None:
            self._manager = VramManager(self._gpu.backend(), sink=self._sink, stage="inference")
        entry = get_model(way.model)
        load = self._load_translator
        assert load is not None
        try:
            self._translator = self._manager.load(
                lambda: load(way.model, way.prefix, adapter_dir),
                name=entry.display,
                estimate_mb=entry.weights_bytes / 2 / MB + WORKING_MB,
            )
        except BaseException:
            self._lease.release()  # nothing is on the card: give it back at once
            raise
        self._translator_key = key
        return round(1000 * (time.monotonic() - started), 1)

    def _unload_translator(self) -> None:
        if self._translator is None:
            return
        self._translator = None
        self._translator_key = None
        assert self._manager is not None
        if not self._manager.unload().returned_to_baseline:
            self._on_leak()

    def note_gpu_use(self) -> None:
        self._last_gpu_use = time.monotonic()

    def _llm_off_gpu(self, reason: str) -> bool:
        """Unload the LLM if it is loaded; ``False`` if it is answering or did not give its
        VRAM back."""
        llm = self._llm
        if llm is None or not llm.loaded:
            return True
        return bool(llm.unload(reason))

    # ------------------------------------------------------------------ status
    def status(self) -> dict[str, Any]:
        with self._lock:
            loaded = self._loaded
            return {
                "loaded": None
                if loaded is None
                else {
                    "version_id": loaded.version_id,
                    "device": loaded.device,
                    "since": loaded.since,
                },
                "lease_held": self._lease.held,
                "gpu_unavailable": self._gpu_unavailable(),
                "translator": None if self._translator_key is None else self._translator_key[0],
            }

    def _gpu_unavailable(self) -> str | None:
        """Why the GPU cannot be used for inference at all, or ``None``."""
        if not self._gpu.available():
            return "this container has no CUDA device"
        if self._close_written is None:
            self._close_written = close_written(self._state_cls)
        if not self._close_written:
            return (
                "inference does not use the GPU until RUN-1.4 (TrainingState.close) is written, "
                "since a GPU unload could not be proven"
            )
        return None

    # ------------------------------------------------------------------ predict
    def predict(self, version_id: str, image: Image.Image) -> dict[str, Any]:
        with self._lock:
            started = time.monotonic()
            version, _ = self._check(version_id)
            self._refuse_input(version_id, self._meta(version), "image")
            loaded, fallback, load_ms = self._place(version_id)
            model = loaded.model if loaded.device == "cpu" else self._gpu_model()
            assert model is not None
            device = "cpu" if loaded.device == "cpu" else self._gpu.tensor_device
            if loaded.adapter_role == "vision_base":
                from stratal.train.adapter_stage import _preprocess_pil_images

                pixel_values = _preprocess_pil_images(
                    [image], loaded.hf_image_processor, fallback_size=loaded.hf_image_size
                ).to(device)
                with torch.no_grad():
                    logits = model(pixel_values=pixel_values).logits
                    probabilities = torch.softmax(logits.float(), dim=1)[0].cpu()
            else:
                x = prepare_input(image, loaded.shape)
                with torch.no_grad():
                    logits = model(x.to(device))
                    probabilities = torch.softmax(logits.float(), dim=1)[0].cpu()
            del model
            if loaded.device == "gpu":
                self._last_gpu_use = time.monotonic()
            k = min(TOP_K, len(loaded.classes))
            top = torch.topk(probabilities, k)
            return {
                "version_id": loaded.version_id,
                "lineage_id": loaded.lineage_id,
                "device": loaded.device,
                "fallback_reason": fallback,
                "top": [
                    {"class": loaded.classes[int(i)], "probability": round(float(p), 6)}
                    for p, i in zip(top.values, top.indices, strict=True)
                ],
                "load_ms": load_ms,
                "total_ms": round(1000 * (time.monotonic() - started), 1),
            }

    def predict_values(
        self, version_id: str, *, record: dict[str, Any] | None = None, text: str | None = None
    ) -> dict[str, Any]:
        """A prediction from a record (tables) or a text (ADR-0019 rules 20 and 21)."""
        with self._lock:
            started = time.monotonic()
            version, lineage = self._check(version_id)
            meta = self._meta(version)
            self._refuse_input(version_id, meta, "record" if record is not None else "text")
            values = (
                inputs.check_record(record, self._table_schema(meta)) if record is not None else {}
            )
            if meta.get("kind") == "sklearn":
                loaded, load_ms = self._place_classical(version, lineage)
                assert loaded.classical is not None
                result = loaded.classical.predict(values)
                fallback: str | None = None
            elif meta.get("kind") in ("pretrained_adapter", "seq2seq_adapter"):
                loaded, fallback, load_ms = self._place(version_id)
                assert text is not None
                model = loaded.model if loaded.device == "cpu" else self._gpu_model()
                assert model is not None
                device = "cpu" if loaded.device == "cpu" else self._gpu.tensor_device
                if loaded.adapter_role == "encoder_base":
                    enc = loaded.hf_tokenizer(
                        [text],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=loaded.hf_max_tokens,
                    )
                    enc = {k: v.to(device) for k, v in enc.items()}
                    with torch.no_grad():
                        logits = model(**enc).logits.float().cpu()
                    del model
                    if loaded.device == "gpu":
                        self._last_gpu_use = time.monotonic()
                    if loaded.task == "regression":
                        result = {"task": "regression", "value": round(float(logits.squeeze()), 6)}
                    else:
                        probs = torch.softmax(logits, dim=1)[0]
                        k = min(TOP_K, len(loaded.classes))
                        top = torch.topk(probs, k)
                        result = {
                            "task": "classification",
                            "top": [
                                {"class": loaded.classes[int(i)], "probability": round(float(p), 6)}
                                for p, i in zip(top.values, top.indices, strict=True)
                            ],
                        }
                else:
                    # seq2seq_base or translator adapter
                    enc = loaded.hf_tokenizer(
                        [loaded.hf_prefix + text],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=loaded.hf_max_tokens,
                    )
                    enc = {k: v.to(device) for k, v in enc.items()}
                    with torch.no_grad():
                        gen_ids = model.generate(**enc, max_new_tokens=256)
                    decoded = loaded.hf_tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0]
                    del model
                    if loaded.device == "gpu":
                        self._last_gpu_use = time.monotonic()
                    result = {"task": loaded.task or "translation", "text": str(decoded)}
            else:
                loaded, fallback, load_ms = self._place(version_id)
                if record is not None:
                    assert loaded.prep is not None
                    x = inputs.table_tensor(values, loaded.prep)
                else:
                    assert loaded.vocab is not None and text is not None
                    x = inputs.text_tensor(text, loaded.vocab, loaded.length)
                model = loaded.model if loaded.device == "cpu" else self._gpu_model()
                assert model is not None
                device = "cpu" if loaded.device == "cpu" else self._gpu.tensor_device
                with torch.no_grad():
                    output = model(x.to(device)).cpu()
                del model
                if loaded.device == "gpu":
                    self._last_gpu_use = time.monotonic()
                result = inputs.network_result(output, loaded.task, loaded.classes, loaded.prep)
                if text is not None and loaded.vocab is not None:
                    result["input"] = inputs.text_facts(text, loaded.vocab, loaded.length)
            return {
                **result,
                "version_id": loaded.version_id,
                "lineage_id": loaded.lineage_id,
                "device": loaded.device,
                "fallback_reason": fallback,
                "load_ms": load_ms,
                "total_ms": round(1000 * (time.monotonic() - started), 1),
            }

    def generate(
        self,
        version_id: str,
        *,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.1,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Autoregressive completion from a from-scratch LM/MoE version (LLM-6.1, ADR-0031 §3)."""
        from stratal.train.generate import generate_tokens

        with self._lock:
            started = time.monotonic()
            version, _ = self._check(version_id)
            meta = self._meta(version)
            if meta.get("task") != "language_modeling" and not meta.get("tokenizer_sha256"):
                raise WrongInput(
                    f"{version_id} is a {meta.get('task', 'non-LM')} model; /generate serves "
                    "from-scratch language models trained on a train_tokenizer corpus.",
                    suggested_action="Use /predict for classifiers and regressors.",
                )
            loaded, fallback, load_ms = self._place(version_id)
            if loaded.lm_tokenizer is None:
                raise NotFound(
                    f"{version_id} has no tokenizer blob available for generation.",
                    suggested_action="Ensure the dataset version's tokenizer blob is present.",
                )
            tok = loaded.lm_tokenizer
            prompt_ids = tok.encode_ids(prompt)
            if not prompt_ids:
                bos = int((meta.get("tokenizer_meta") or {}).get("bos_id", 1))
                prompt_ids = [bos]
            model = loaded.model if loaded.device == "cpu" else self._gpu_model()
            assert model is not None
            gen_started = time.monotonic()
            res = generate_tokens(
                model,
                prompt_ids,
                max_new_tokens=max_new_tokens,
                eos_id=loaded.lm_eos_id,
                ctx_len=loaded.lm_ctx_len,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                seed=seed,
            )
            gen_elapsed = max(time.monotonic() - gen_started, 1e-6)
            del model
            if loaded.device == "gpu":
                self._last_gpu_use = time.monotonic()
            completion = tok.decode(res.generated_tokens)
            n_gen = len(res.generated_tokens)
            return {
                "version_id": loaded.version_id,
                "lineage_id": loaded.lineage_id,
                "device": loaded.device,
                "fallback_reason": fallback,
                "prompt_tokens": len(res.prompt_tokens),
                "generated_tokens": n_gen,
                "text": completion,
                "tokens_per_s": round(n_gen / gen_elapsed, 1),
                "load_ms": load_ms,
                "total_ms": round(1000 * (time.monotonic() - started), 1),
                "stopped_by": res.stopped_by,
                "used_kv_cache": res.used_kv_cache,
            }

    def m19_predict(self, version_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Interactive inference for M19 dense & multimodal models (REG-1.4, ADR-0033)."""
        from stratal.data import registry as data_registry
        from stratal.inference.m19_serve import predict_m19_version
        from stratal.storage.manifest import STATUS_ACCEPTED, iter_rows

        with self._lock:
            started = time.monotonic()
            version, lineage = self._check(version_id)
            meta = self._meta(version)
            task = str(meta.get("task") or "")
            if task not in (
                "detection",
                "segmentation",
                "multimodal_dual",
                "multimodal_caption",
                "multimodal_hybrid",
            ):
                raise WrongInput(
                    f"{version_id} is a {task or 'standard'} model; /m19-predict serves "
                    "detection, segmentation, CLIP dual, captioner, and Hybrid VLM models.",
                    suggested_action="Use /predict for classifiers and regressors.",
                )
            folder = self._settings.data_dir / str(version.weights_path)

            test_images: list[tuple[Any, ...]] | None = None
            if (
                task == "multimodal_dual"
                and str(payload.get("mode") or "zero_shot") == "retrieve"
                and version.dataset_version_id
            ):
                with Session(self._engine) as session:
                    _, manifest = data_registry.manifest_for(
                        session, self._settings.data_dir, version.dataset_version_id
                    )
                blobs = BlobStore(self._settings.data_dir)
                test_rows: list[tuple[str, Any, str, str]] = []
                val_rows: list[tuple[str, Any, str, str]] = []
                for row in iter_rows(
                    manifest,
                    columns=[
                        "row_key",
                        "status",
                        "split",
                        "derived_sha256",
                        "sha256",
                        "caption",
                    ],
                ):
                    if row.get("status") != STATUS_ACCEPTED:
                        continue
                    sha = row.get("derived_sha256") or row.get("sha256")
                    if not sha:
                        continue
                    p = blobs.path_for(str(sha))
                    if not p.is_file():
                        continue
                    entry = (str(row["row_key"]), p, str(row.get("caption") or ""), str(sha))
                    if row.get("split") == "test":
                        test_rows.append(entry)
                        if len(test_rows) >= 256:
                            break
                    elif row.get("split") == "val" and len(val_rows) < 256:
                        val_rows.append(entry)
                test_images = test_rows or val_rows

            # Decide GPU vs CPU placement (same rules as _place)
            fallback: str | None = None
            unavailable = self._gpu_unavailable()
            if unavailable is None and self._llm is not None and self._llm.busy:
                unavailable = "the LLM is answering a chat request on the GPU"
            if (
                unavailable is None
                and self._lease.try_acquire()
                and not self._llm_off_gpu("an M19 model needs the GPU")
            ):
                unavailable = "the LLM did not give the GPU back"

            if unavailable is None and self._lease.held:
                self._unload()
                self._unload_captioner()
                self._unload_translator()
                self._gpu.prepare()
                device = self._gpu.tensor_device
                try:
                    result = predict_m19_version(
                        self._settings.data_dir,
                        folder,
                        payload,
                        device=device,
                        test_images=test_images,
                    )
                finally:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    self._last_gpu_use = time.monotonic()
            else:
                reason = (
                    unavailable
                    or f"{current_holder(self._engine) or 'another process'} holds the GPU"
                )
                limit = self._settings.inference_cpu_max_parameters
                if lineage.parameters >= limit:
                    error = CudaUnavailable if unavailable and "CUDA" in unavailable else GpuBusy
                    raise error(
                        f"{lineage.name} has {lineage.parameters / 1e6:.1f} M parameters, at or "
                        f"above the {limit / 1e6:g} M that run on the CPU, and {reason}.",
                        suggested_action=(
                            "Wait for the GPU job to finish, or pause it, and try again."
                        ),
                    )
                fallback = reason
                result = predict_m19_version(
                    self._settings.data_dir,
                    folder,
                    payload,
                    device="cpu",
                    test_images=test_images,
                )

            return {
                **result,
                "version_id": version.id,
                "lineage_id": lineage.id,
                "fallback_reason": fallback,
                "total_ms": round(1000 * (time.monotonic() - started), 1),
            }

    def _place_classical(self, version: Any, lineage: Any) -> tuple[_Loaded, float | None]:
        """A classical model on the CPU: it never takes the lease (ADR-0019 rule 20)."""
        loaded = self._loaded
        if loaded is not None and loaded.version_id == version.id:
            return loaded, None
        from stratal.ml import persist  # scikit-learn and skops load only for this

        started = time.monotonic()
        self._unload()
        since = utc_now().isoformat()
        self._announce({"version_id": version.id, "device": "cpu", "since": since})
        try:
            with Session(self._engine) as session, session.begin():
                store.lock_lineage(session, lineage.id)
                current = store.get_version(session, version.id)
                if current.weights_status != "present" or current.weights_path is None:
                    raise WeightsDeleted(
                        f"The model of {version.id} was deleted by retention as it was loaded.",
                        suggested_action="Re-train it, then predict with the new version.",
                    )
                folder = self._settings.data_dir / current.weights_path
                meta = json.loads((folder / store.META_FILE).read_text(encoding="utf-8"))
                pipeline = persist.load(folder / persist.MODEL_FILE)
        except BaseException:
            self._announce(None)
            raise
        self._loaded = _Loaded(
            version_id=version.id,
            lineage_id=lineage.id,
            name=f"{lineage.name} {version.id}",
            device="cpu",
            classes=list(meta.get("classes") or []),
            shape=(0, 0, 0),
            parameters=0,
            since=since,
            task=str(meta["task"]),
            classical=inputs.ClassicalModel(pipeline, meta),
        )
        self._sink.emit(
            stage="inference",
            message=f"Loaded {self._loaded.name} (skops) on the CPU",
            metrics={"version_id": version.id},
        )
        return self._loaded, round(1000 * (time.monotonic() - started), 1)

    def _gpu_model(self) -> nn.Module:
        assert self._manager is not None and self._loaded is not None
        assert self._loaded.state is not None
        return self._loaded.state.model

    def _meta(self, version: Any) -> dict[str, Any]:
        folder = self._settings.data_dir / str(version.weights_path)
        meta_path = folder / store.META_FILE
        if meta_path.is_file():
            return dict(json.loads(meta_path.read_text(encoding="utf-8")))
        run_path = folder / "run.json"
        if run_path.is_file() and (folder / "adapter_config.json").is_file():
            run_data = json.loads(run_path.read_text(encoding="utf-8"))
            base_ref = str(run_data.get("base_model") or version.base_model or "")
            return {
                "kind": "seq2seq_adapter",
                "role": "translator",
                "base_name": base_ref.split("@")[0],
                "base_model": base_ref,
                "family": str(run_data.get("family") or "marian"),
                "prefix": str(run_data.get("prefix") or ""),
                "task": "translation",
                "input_kind": "text",
                "classes": [],
                "input_shape": [],
                "max_tokens": int((run_data.get("config") or {}).get("max_tokens") or 128),
            }
        raise NotFound(f"No model metadata found for {version.id}.")

    @staticmethod
    def _takes(meta: dict[str, Any]) -> str:
        """What a version predicts from: ``image``, ``record`` or ``text``."""
        if meta.get("kind") == "sklearn":
            return "record"
        if meta.get("kind") in ("pretrained_adapter", "seq2seq_adapter"):
            return "image" if meta.get("input_kind") == "image" else "text"
        kind = (meta.get("input") or {}).get("kind", "image")
        return {"vector": "record", "tokens": "text"}.get(kind, "image")

    def _refuse_input(self, version_id: str, meta: dict[str, Any], given: str) -> None:
        wanted = self._takes(meta)
        if wanted != given:
            field_name = {"image": "image_b64 or blob", "record": "record", "text": "text"}[wanted]
            raise WrongInput(
                f"{version_id} predicts from a {wanted}, not a {given}.",
                suggested_action=f"Send {field_name} for this version (ADR-0019 rule 21).",
                errors=[{"loc": ["body"], "msg": f"send {field_name}", "code": "wrong_input"}],
            )

    def check_input(self, version_id: str, given: str) -> None:
        """Refuse an input the version does not take, before anything is read or loaded.
        A version that cannot be served at all (deleted, partial) is left to ``predict``,
        which refuses it after checking the input as before M10."""
        try:
            version, _ = self._check(version_id)
        except (WeightsDeleted, Conflict):
            return
        self._refuse_input(version_id, self._meta(version), given)

    def _check(self, version_id: str) -> tuple[Any, Any]:
        """The version and its lineage, refusing what cannot be served."""
        with Session(self._engine) as session:
            version = store.get_version(session, version_id)
            lineage = store.get_lineage(session, version.lineage_id)
            session.expunge_all()
        if version.state == "partial":
            raise Conflict(
                f"{version_id} is partial: its weights are its paused run's checkpoint.",
                suggested_action="Resume the run, then predict with the trained version.",
            )
        if version.weights_status != "present" or version.weights_path is None:
            raise WeightsDeleted(
                f"The weights of {version_id} were deleted by retention; its metadata remains.",
                suggested_action="Re-train it (POST /model-versions/{id}/retrain), then "
                "predict with the new version.",
            )
        return version, lineage

    def _place(self, version_id: str) -> tuple[_Loaded, str | None, float | None]:
        """Load ``version_id`` where decision 2 says, unless it is already there."""
        loaded = self._loaded
        if loaded is not None and loaded.version_id == version_id and loaded.device == "gpu":
            return loaded, None, None
        version, lineage = self._check(version_id)
        unavailable = self._gpu_unavailable()
        if unavailable is None and self._llm is not None and self._llm.busy:
            unavailable = "the LLM is answering a chat request on the GPU"
        if (
            unavailable is None
            and self._lease.try_acquire()
            and not self._llm_off_gpu("a /predict model needs the GPU")
        ):
            unavailable = "the LLM did not give the GPU back"
        if unavailable is None and self._lease.held:
            started = time.monotonic()
            self._unload()
            self._unload_captioner()
            self._unload_translator()
            try:
                self._loaded = self._load(version, lineage, "gpu")
            except BaseException:
                self._lease.release()  # nothing is on the card: give it back at once
                raise
            return self._loaded, None, round(1000 * (time.monotonic() - started), 1)
        reason = unavailable or f"{current_holder(self._engine) or 'another process'} holds the GPU"
        limit = self._settings.inference_cpu_max_parameters
        if lineage.parameters >= limit:
            error = CudaUnavailable if unavailable and "CUDA" in unavailable else GpuBusy
            raise error(
                f"{lineage.name} has {lineage.parameters / 1e6:.1f} M parameters, at or above "
                f"the {limit / 1e6:g} M that run on the CPU, and {reason}.",
                suggested_action="Wait for the GPU job to finish, or pause it, and try again.",
            )
        if loaded is not None and loaded.version_id == version_id and loaded.device == "cpu":
            return loaded, reason, None
        started = time.monotonic()
        self._unload()
        self._loaded = self._load(version, lineage, "cpu")
        return self._loaded, reason, round(1000 * (time.monotonic() - started), 1)

    # ------------------------------------------------------------------ load / unload
    def _load_peft_adapter_offline(
        self, base_model: nn.Module, folder: Path, meta: dict[str, Any] | None = None
    ) -> nn.Module:
        """Attach safetensors LoRA weights offline without contacting HF Hub (REG-1.7, NFR-8)."""
        from peft import LoraConfig, get_peft_model
        from peft.utils import set_peft_model_state_dict
        from safetensors.torch import load_file

        raw_cfg = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
        targets = raw_cfg.get("target_modules")
        if isinstance(targets, str) and meta and isinstance(meta.get("target_modules"), list):
            targets = list(meta["target_modules"])
        modules_to_save = raw_cfg.get("modules_to_save")
        if (
            isinstance(modules_to_save, str)
            and meta
            and isinstance(meta.get("modules_to_save"), list)
        ):
            modules_to_save = list(meta["modules_to_save"])
        lora_cfg = LoraConfig(
            r=int(raw_cfg["r"]),
            lora_alpha=int(raw_cfg["lora_alpha"]),
            lora_dropout=float(raw_cfg.get("lora_dropout", 0.0)),
            target_modules=targets,
            modules_to_save=modules_to_save or None,
            bias=str(raw_cfg.get("bias", "none")),
        )
        peft_model = get_peft_model(base_model, lora_cfg)
        state = load_file(str(folder / "adapter_model.safetensors"), device="cpu")
        set_peft_model_state_dict(peft_model, state)
        return peft_model.eval()

    def _read_weights(self, version: Any, lineage: Any) -> tuple[nn.Module, dict[str, Any]]:
        """Rebuild the model from its spec and load its safetensors, under the lineage's
        lock, after announcing what we hold (so retention keeps it)."""
        parent_folder: Path | None = None
        with Session(self._engine) as session, session.begin():
            store.lock_lineage(session, lineage.id)
            current = store.get_version(session, version.id)
            if current.weights_status != "present" or current.weights_path is None:
                raise WeightsDeleted(
                    f"The weights of {version.id} were deleted by retention as it was loaded.",
                    suggested_action="Re-train it, then predict with the new version.",
                )
            folder = self._settings.data_dir / current.weights_path
            meta = self._meta(current)
            if meta.get("kind") == "builder_adapter":
                parent_id = str(
                    meta.get("parent_version_id")
                    or str(current.base_model or "").removeprefix("version:")
                )
                parent_row = store.get_version(session, parent_id)
                if parent_row.weights_status != "present" or parent_row.weights_path is None:
                    raise WeightsDeleted(
                        f"Parent model {parent_id} of builder adapter {version.id} has no weights.",
                        suggested_action="Re-train the parent model, then fine-tune again.",
                    )
                parent_folder = self._settings.data_dir / parent_row.weights_path
                tensors = read_tensors(
                    parent_folder / store.WEIGHTS_FILE,
                    suggested_action="Re-train the parent version (REG-2.7).",
                )
            elif meta.get("kind") in ("pretrained_adapter", "seq2seq_adapter"):
                tensors = {}
            else:
                tensors = read_tensors(
                    folder / store.WEIGHTS_FILE,
                    suggested_action="Re-train the version (REG-2.7).",
                )

        if meta.get("kind") in ("pretrained_adapter", "seq2seq_adapter"):
            from transformers import (
                AutoImageProcessor,
                AutoModelForImageClassification,
                AutoModelForSeq2SeqLM,
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )

            from stratal.pretrained.catalog import local_path
            from stratal.pretrained.status import models_dir

            mdir = models_dir(self._settings.data_dir)
            base_name = str(meta["base_name"])
            base_dir = local_path(mdir, base_name)
            role = str(meta.get("role") or "encoder_base")
            meta["_adapter_role"] = role
            if role == "vision_base":
                try:
                    meta["_hf_image_processor"] = AutoImageProcessor.from_pretrained(
                        base_dir, local_files_only=True
                    )
                except Exception:
                    meta["_hf_image_processor"] = None
                num_labels = max(1, len(meta.get("classes") or []))
                base_model = AutoModelForImageClassification.from_pretrained(
                    base_dir,
                    num_labels=num_labels,
                    ignore_mismatched_sizes=True,
                    local_files_only=True,
                )
            elif role in ("seq2seq_base", "translator"):
                meta["_hf_tokenizer"] = AutoTokenizer.from_pretrained(
                    base_dir, local_files_only=True
                )
                base_model = AutoModelForSeq2SeqLM.from_pretrained(base_dir, local_files_only=True)
            else:
                tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
                if tok.pad_token is None and tok.eos_token is not None:
                    tok.pad_token = tok.eos_token
                meta["_hf_tokenizer"] = tok
                num_labels = (
                    1
                    if meta.get("task") == "regression"
                    else max(1, len(meta.get("classes") or []))
                )
                base_model = AutoModelForSequenceClassification.from_pretrained(
                    base_dir,
                    num_labels=num_labels,
                    ignore_mismatched_sizes=True,
                    local_files_only=True,
                )
            peft_model = self._load_peft_adapter_offline(base_model, folder)
            return peft_model, meta

        shape: Any = (
            Shape.from_json(meta["input"]) if meta.get("input") else tuple(meta["input_shape"])
        )
        outputs = 1 if meta.get("task") == "regression" else len(meta.get("classes") or [])
        if (folder / PREPROCESS_FILE).exists():
            meta["_prep"] = TablePrep.from_json((folder / PREPROCESS_FILE).read_text("utf-8"))
        elif parent_folder is not None and (parent_folder / PREPROCESS_FILE).exists():
            meta["_prep"] = TablePrep.from_json(
                (parent_folder / PREPROCESS_FILE).read_text("utf-8")
            )
        model_spec = ModelSpec.model_validate(meta["model"])
        if meta.get("task") == "language_modeling" or meta.get("tokenizer_sha256"):
            from stratal.build.compile_v2 import compile_graph_v2
            from stratal.build.spec_v2 import GraphSpecV2
            from stratal.data.tokenizer_stage import SampleTokenizer

            if not isinstance(model_spec.graph, GraphSpecV2):
                raise WrongInput(f"{version.id} language model does not carry a v2 graph spec.")
            in_key = next(iter(model_spec.graph.inputs))
            model = compile_graph_v2(model_spec.graph, input_shapes={in_key: shape})
            model.load_state_dict(tensors, strict=True)
            del tensors
            tok_sha = str(meta["tokenizer_sha256"])
            blob = BlobStore(self._settings.data_dir).path_for(tok_sha)
            if not blob.is_file():
                raise NotFound(f"Tokenizer blob {tok_sha[:12]} is missing from disk.")
            tok_meta = meta.get("tokenizer_meta") or {}
            meta["_lm_tokenizer"] = (
                SampleTokenizer.from_json(blob.read_text(encoding="utf-8")),
                int(meta.get("ctx_len") or tok_meta.get("max_length") or 256),
                int(tok_meta["eos_id"]) if "eos_id" in tok_meta else None,
            )
            return model.eval(), meta
        model = with_table_input(build_model(model_spec, shape, outputs), meta.get("_prep"))
        if meta.get("kind") == "builder_adapter":
            model.load_state_dict(tensors, strict=False)
            del tensors
            model = self._load_peft_adapter_offline(model, folder)
        else:
            model.load_state_dict(tensors, strict=True)
            del tensors
        if (meta.get("input") or {}).get("kind") == "tokens":
            meta["_vocab"] = self._vocabulary(str(meta["dataset_version"]))
        return model.eval(), meta

    def _table_schema(self, meta: dict[str, Any]) -> dict[str, Any]:
        """The table schema a record is checked against: from ``model.json``, or for a
        network trained before it was recorded there, from its dataset version."""
        if meta.get("table_schema"):
            return dict(meta["table_schema"])
        with Session(self._engine) as session:
            _, manifest = registry.manifest_for(
                session, self._settings.data_dir, str(meta["dataset_version"])
            )
        text = read_metadata(manifest).get(META_TABLE_SCHEMA)
        if text is None:
            raise WrongInput(f"{meta.get('version_id')} has no table to check a record against.")
        return dict(json.loads(text))

    def _vocabulary(self, dataset_version: str) -> tuple[Vocabulary, int]:
        """A text network's vocabulary and L, from its dataset version (ADR-0019 rule 11)."""
        with Session(self._engine) as session:
            _, manifest = registry.manifest_for(session, self._settings.data_dir, dataset_version)
        found = vocab_of(manifest)
        if found is None:
            raise NotFound(f"{dataset_version} has no vocabulary to tokenize with.")
        blob = BlobStore(self._settings.data_dir).path_for(str(found["sha256"]))
        return Vocabulary.from_json(blob.read_text(encoding="utf-8")), int(found["max_length"])

    def _announce(self, info: dict[str, Any] | None) -> None:
        with contextlib.suppress(Exception):
            self._bus.set_inference_loaded(info)

    def _load(self, version: Any, lineage: Any, device: Device) -> _Loaded:
        since = utc_now().isoformat()
        self._announce({"version_id": version.id, "device": device, "since": since})
        try:
            model, meta = self._read_weights(version, lineage)
        except BaseException:
            self._announce(None)
            raise
        raw_shape = meta.get("input_shape")
        shape: tuple[int, int, int] = (
            (int(raw_shape[0]), int(raw_shape[1]), int(raw_shape[2]))
            if isinstance(raw_shape, (list, tuple)) and len(raw_shape) == 3
            else (0, 0, 0)
        )
        loaded = _Loaded(
            version_id=version.id,
            lineage_id=lineage.id,
            name=f"{lineage.name} {version.id}",
            device=device,
            classes=list(meta.get("classes") or []),
            shape=shape,
            parameters=int(lineage.parameters),
            since=since,
            task=str(meta.get("task") or "classification"),
            prep=meta.get("_prep"),
            adapter_role=meta.get("_adapter_role"),
            hf_tokenizer=meta.get("_hf_tokenizer"),
            hf_image_processor=meta.get("_hf_image_processor"),
            hf_max_tokens=int(meta.get("max_tokens") or 128),
            hf_image_size=int(meta.get("image_size") or 224),
            hf_prefix=str(meta.get("prefix") or ""),
        )
        if "_vocab" in meta:
            loaded.vocab, loaded.length = meta["_vocab"]
        if "_lm_tokenizer" in meta:
            loaded.lm_tokenizer, loaded.lm_ctx_len, loaded.lm_eos_id = meta["_lm_tokenizer"]
        if device == "cpu":
            loaded.model = model
            self._sink.emit(
                stage="inference",
                message=f"Loaded {loaded.name} on the CPU",
                metrics={"version_id": version.id},
            )
            return loaded
        self._gpu.prepare()
        if self._manager is None:
            self._manager = VramManager(self._gpu.backend(), sink=self._sink, stage="inference")
        holder = [model]  # the manager's state must hold the only reference (RUN-1.4)
        del model
        info = ModelInfo(lineage.name, version.id, loaded.name, "fp32")

        def build() -> TrainingState:
            return self._state_cls(self._gpu.to_device(holder.pop()), None, info=info)

        estimate = loaded.parameters * 4 / MB + 256  # fp32 weights and the CUDA context
        try:
            loaded.state = self._manager.load(build, name=loaded.name, estimate_mb=estimate)
        except BaseException:
            self._announce(None)
            raise
        self._last_gpu_use = time.monotonic()
        return loaded

    def _unload(self) -> None:
        loaded, self._loaded = self._loaded, None
        if loaded is None:
            return
        if loaded.device == "cpu":
            loaded.model = None
            del loaded
            gc.collect()
            self._sink.emit(stage="inference", message="Unloaded the CPU model")
        else:
            loaded.state = None  # the manager holds the state; it closes and checks it
            del loaded
            assert self._manager is not None
            report = self._manager.unload()
            if not report.returned_to_baseline:
                self._announce(None)
                self._on_leak()
        self._announce(None)

    # ------------------------------------------------------------------ give the GPU back
    def tick(self) -> str | None:
        """Release the GPU if it has been idle long enough or a job wants it (rule 5).
        Returns why it released, or ``None``."""
        with self._lock:
            if not self._lease.held:
                self._sweep_leftovers()
                return None
            wanted: str | None = None
            with contextlib.suppress(Exception):
                wanted = self._bus.get_gpu_wanted()
            llm = self._llm
            last = max(self._last_gpu_use, llm.last_use if llm is not None else 0.0)
            idle = time.monotonic() - last >= self._settings.inference_idle_release_s
            if wanted is None and not idle:
                return None
            if llm is not None and llm.busy:
                return None  # the answer in progress finishes first (ADR-0021 rule 5)
            reason = f"{wanted} is waiting for the GPU" if wanted else "idle"
            if self._loaded is not None and self._loaded.device == "gpu":
                self._unload()
            self._unload_captioner()
            self._unload_translator()
            if not self._llm_off_gpu(reason):
                return None  # VRAM not given back: keep the lease (rule 5); the event says so
            self._lease.release()
            self._sink.emit(stage="inference", message=f"Released the GPU lease: {reason}")
            return reason

    def _sweep_leftovers(self) -> None:
        """Unload an LLM Ollama holds while nobody holds the lease: left by a restart of this
        service or by a job that was killed (ADR-0025 rule 18). The lease is taken first, so
        a running job's model is never touched."""
        if self._llm is None:
            return
        now = time.monotonic()
        if now - self._last_sweep < self._settings.llm_leftover_check_s:
            return
        self._last_sweep = now
        with contextlib.suppress(LlmUnavailable):  # Ollama is down: nothing is loaded
            if self._llm.leftovers() and self._lease.try_acquire():
                try:
                    self._llm.clear_leftovers()
                finally:
                    self._lease.release()

    def run_checks(self, stop: threading.Event) -> None:
        """The background loop: :meth:`tick` every ``inference_check_interval_s``."""
        while not stop.wait(self._settings.inference_check_interval_s):
            try:
                self.tick()
            except Exception as exc:
                log.warning("inference_check_failed", reason=str(exc))

    def shutdown(self) -> None:
        with self._lock:
            with contextlib.suppress(Exception):
                self._unload()
            with contextlib.suppress(Exception):
                self._unload_captioner()
            with contextlib.suppress(Exception):
                self._unload_translator()
            self._lease.release()
