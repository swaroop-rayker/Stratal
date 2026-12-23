# pyright: basic, reportMissingImports=false
# PyTorch and transformers are installed only in the worker images.
"""NLLB-200-distilled-600M on the card for the ``translate`` job (ADR-0028 Addendum A).

A :class:`~stratal.label.models.GpuModel`, so the VRAM manager loads and unloads it, and a
:class:`~stratal.translate.batches.Backend`, so
:func:`~stratal.translate.batches.translate_batches` drives it. The fp32 file is loaded as
fp16 straight to the card (A2), offline. The source language is the tokenizer's
``src_lang``; the target is forced as the first generated token (A4). Beam 4, no sampling.
"""

from pathlib import Path

import torch

from stratal.label.models import ModelInfo
from stratal.pretrained.catalog import get_model, local_path
from stratal.translate.batches import BackendOutOfMemory
from stratal.translate.pairs import NLLB, NLLB_CODES

BEAMS = 4


class NllbTranslator:
    def __init__(
        self, models_dir: Path, source: str, target: str, adapter_dir: Path | None = None
    ) -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        entry = get_model(NLLB)
        folder = local_path(models_dir, NLLB)
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, src_lang=NLLB_CODES[source], local_files_only=True
        )
        self.forced_bos = int(self.tokenizer.convert_tokens_to_ids(NLLB_CODES[target]))
        model = AutoModelForSeq2SeqLM.from_pretrained(
            folder, dtype=torch.float16, device_map="cuda", local_files_only=True
        )
        if adapter_dir is not None:  # ADR-0028 Addendum D5: an NLLB adapter, for its report
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
        model.eval()
        self.model: torch.nn.Module | None = model
        self._info = ModelInfo(NLLB, entry.revision, entry.display, "fp16")

    @property
    def info(self) -> ModelInfo:
        return self._info

    def token_count(self, text: str) -> int:
        return len(self.tokenizer(text)["input_ids"])

    def translate(self, texts: list[str], max_new_tokens: int) -> list[str]:
        assert self.model is not None
        batch = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=512
        ).to("cuda")
        try:
            with torch.inference_mode():
                out = self.model.generate(  # type: ignore[operator]
                    **batch,
                    num_beams=BEAMS,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    forced_bos_token_id=self.forced_bos,
                )
        except torch.OutOfMemoryError as error:
            raise BackendOutOfMemory() from error
        return self.tokenizer.batch_decode(out, skip_special_tokens=True)

    def close(self) -> None:
        import gc

        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
