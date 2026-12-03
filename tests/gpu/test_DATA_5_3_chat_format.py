# pyright: basic, reportMissingImports=false
# transformers is installed only in the worker images.
"""DATA-5.3 and LLM-5.1 (ADR-0014 Addendum B rules 3 and 4): the pairs' chat format shown on
SCR-03 is the pulled Qwen3 tokenizer's own rendering with thinking off, and the qlora
stage's labels start exactly at the answer.

Needs the pulled ``qwen3-1.7b`` (its tokenizer only); skipped when it is not pulled. Run in
the GPU image:

    docker compose run --rm --no-deps worker-gpu pytest -q -m gpu tests/gpu
"""

from pathlib import Path

import pytest

from stratal.core.errors import ModelNotPulled
from stratal.core.settings import get_settings
from stratal.data.corpus import chat_messages, qwen_chat_format
from stratal.pretrained.catalog import local_path
from stratal.pretrained.status import models_dir

pytestmark = pytest.mark.gpu

PAIRS = [
    {"instruction": "Name a primary colour.", "input": "", "output": "Red."},
    {
        "instruction": "Summarise the text.",
        "input": "Stratal runs on one laptop.\nIt has a 6 GB card.",
        "output": "A one-laptop ML platform with a small GPU.",
    },
    {"instruction": "Say nothing but OK", "input": "", "output": "OK"},
]


@pytest.fixture(scope="module")
def tokenizer() -> object:
    from transformers import AutoTokenizer

    try:
        folder: Path = local_path(models_dir(get_settings().data_dir), "qwen3-1.7b")
    except ModelNotPulled:
        pytest.skip("qwen3-1.7b is not pulled")
    return AutoTokenizer.from_pretrained(folder)


@pytest.mark.parametrize("pair", PAIRS, ids=["short", "with-input", "no-stop"])
def test_DATA_5_3_chat_format_is_the_templates_with_thinking_off(tokenizer, pair) -> None:
    messages = chat_messages(pair)
    theirs = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    assert qwen_chat_format(messages) == theirs


@pytest.mark.parametrize("pair", PAIRS, ids=["short", "with-input", "no-stop"])
def test_LLM_5_1_labels_start_at_the_answer(tokenizer, pair) -> None:
    from stratal.train.qlora_stage import render_pair

    rendered = render_pair(tokenizer, pair)
    answer = tokenizer.decode(rendered.ids[rendered.answer_from :])
    prompt = tokenizer.decode(rendered.ids[: rendered.answer_from])
    assert answer == pair["output"] + "<|im_end|>"
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
