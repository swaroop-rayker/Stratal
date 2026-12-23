"""ADR-0028 Addendum C2 and C4: ``GET /fine-tune/bases`` lists the bases a fine-tune adapts,
pulled or not, each method allowed or refused with its reason, and the adapters to continue.
The adapters themselves are listed in ``test_RUN_1_10_AC4_*`` after real runs."""

import json
import shutil
from collections.abc import Iterator
from typing import Any

import pytest

from stratal.core.settings import get_settings
from stratal.pretrained.catalog import STAMP, get_model, model_dir
from stratal.pretrained.status import models_dir
from stratal.testing.harness import Runner
from stratal.testing.pipeline import PipelineApi

pytestmark = [pytest.mark.integration]


@pytest.fixture
def stamped_marian() -> Iterator[None]:
    folder = model_dir(models_dir(get_settings().data_dir), get_model("opus-mt-en-hi"))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / STAMP).write_text(json.dumps({"name": "opus-mt-en-hi"}), encoding="utf-8")
    yield
    shutil.rmtree(folder, ignore_errors=True)


@pytest.mark.usefixtures("stamped_marian")
def test_TRANS_1_2_C2_the_bases_and_their_methods(runner: Runner) -> None:
    response = PipelineApi(runner).client.get("/api/v1/fine-tune/bases")
    assert response.status_code == 200, response.text
    bases: dict[str, Any] = {b["name"]: b for b in response.json()["items"]}
    assert {
        "opus-mt-en-hi",
        "opus-mt-en-dra",
        "qwen3-1.7b",
        "sd-1.5",
        "nllb-200-distilled-600m",
    } <= set(bases)
    assert "florence-2-base" not in bases and "qwen3-1.7b-q4km" not in bases

    def methods(name: str) -> dict[str, Any]:
        return {m["method"]: m for m in bases[name]["methods"]}

    marian = bases["opus-mt-en-hi"]
    assert (marian["pulled"], marian["group"], marian["data"]) == (
        True,
        "translation",
        "parallel_text",
    )
    assert marian["directions"] == [["en", "hi"]]
    assert methods("opus-mt-en-hi")["lora"] == {
        "method": "lora", "allowed": True, "shape": "seq2seq", "reason": None,
    }  # fmt: skip
    assert "4-bit saves almost nothing" in methods("opus-mt-en-hi")["qlora"]["reason"]
    assert len(bases["opus-mt-en-dra"]["directions"]) == 4
    assert methods("opus-mt-hi-en")["lora"]["reason"] == "Download MarianMT Hindi→English first."
    qwen = methods("qwen3-1.7b")
    assert not qwen["lora"]["allowed"] and "Over the 5.1 GB cap" in qwen["lora"]["reason"]
    assert "7.0 GB" in qwen["lora"]["reason"]
    nllb = methods("nllb-200-distilled-600m")  # Addendum D1, D4; not pulled in this test
    assert nllb["lora"]["reason"] == "Download NLLB-200 distilled 600M first."
    assert "2.5 times slower" in nllb["qlora"]["reason"]
    assert "fp16 and already fits" in methods("sd-1.5")["qlora"]["reason"]
    groups = [b["group"] for b in response.json()["items"]]
    assert groups == sorted(groups, key=["translation", "language", "images", "trained"].index)
