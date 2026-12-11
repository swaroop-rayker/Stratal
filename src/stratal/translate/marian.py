# pyright: basic, reportMissingImports=false
# PyTorch and transformers are installed only in the worker images.
"""MarianMT on the card for ``inference`` (TRANS-1.1, ADR-0028 rules 2, 3 and 6).

A :class:`~stratal.label.models.GpuModel`, so the VRAM manager loads, unloads and checks it
as it does Florence-2, and a :class:`~stratal.translate.batches.Backend`, so
:func:`~stratal.translate.batches.translate_batches` drives it. Loaded fp16 straight to the
card (``device_map="cuda"``), offline from the pulled folder; an adapter, when given, is
applied with PEFT and merged (rule 6).
"""

from pathlib import Path

import torch

from stratal.label.models import ModelInfo
from stratal.pretrained.catalog import get_model, local_path
from stratal.translate.batches import BackendOutOfMemory

BEAMS = 4
"""Rule 3: the model's own beam count; decoding is deterministic (no sampling)."""


class MarianTranslator:
    def __init__(
        self, name: str, models_dir: Path, *, prefix: str = "", adapter_dir: Path | None = None
    ) -> None:
        from transformers import AutoTokenizer, MarianMTModel

        entry = get_model(name)
        folder = local_path(models_dir, name)
        self.prefix = prefix
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        model = MarianMTModel.from_pretrained(
            folder, dtype=torch.float16, device_map="cuda", local_files_only=True
        )
        if adapter_dir is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
        model.eval()
        self.model: torch.nn.Module | None = model
        self._info = ModelInfo(name, entry.revision, entry.display, "fp16")

    @property
    def info(self) -> ModelInfo:
        return self._info

    def token_count(self, text: str) -> int:
        return len(self.tokenizer(self.prefix + text)["input_ids"])

    def translate(self, texts: list[str], max_new_tokens: int) -> list[str]:
        assert self.model is not None
        batch = self.tokenizer(
            [self.prefix + t for t in texts],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to("cuda")
        try:
            with torch.inference_mode():
                out = self.model.generate(  # type: ignore[operator]
                    **batch, num_beams=BEAMS, do_sample=False, max_new_tokens=max_new_tokens
                )
        except torch.OutOfMemoryError as error:
            raise BackendOutOfMemory() from error
        return self.tokenizer.batch_decode(out, skip_special_tokens=True)

    def close(self) -> None:
        self.model = None
