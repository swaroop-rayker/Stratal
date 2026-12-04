# pyright: basic, reportMissingImports=false
"""The stand-ins for M14's owner units run and keep their signatures (ADR-0012), and the
two training modules stay importable without Stratal (ADR-0027 rule 4).

The torch part runs in ``worker-gpu``; the rest in dev. The LoRA fakes are checked on the
card in ``tests/gpu/test_IMG_1_2_lora_state.py``.
"""

import ast
import inspect
from pathlib import Path

import pytest

from stratal.eval import img_compare
from stratal.eval.img_compare import PairScore
from stratal.image import encode, generate, lora_checkpoint, lora_state, lora_train
from stratal.testing import fake_image


def test_IMG_1_4_training_modules_import_nothing_from_stratal() -> None:
    for module in (lora_state, lora_train, encode, lora_checkpoint):
        tree = ast.parse(Path(str(module.__file__)).read_text(encoding="utf-8"))
        names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not [n for n in names if n.split(".")[0] == "stratal"], module.__name__


@pytest.mark.parametrize(
    ("real", "fake"),
    [
        (generate.generate_batches, fake_image.fake_generate_batches),
        (lora_train.step_rows, fake_image.fake_step_rows),
        (lora_train.train_lora_steps, fake_image.fake_train_lora_steps),
        (lora_train.validation_loss, fake_image.fake_validation_loss),
        (img_compare.compare_generations, fake_image.plain_compare_generations),
    ],
)
def test_IMG_fakes_have_the_units_signatures(real: object, fake: object) -> None:
    assert list(inspect.signature(real).parameters) == list(inspect.signature(fake).parameters)  # type: ignore[arg-type]


def test_IMG_1_3_the_plain_comparison_gives_means_and_signs() -> None:
    pairs = [PairScore(0, 0, 0.3, 0.32), PairScore(0, 1, 0.3, 0.29), PairScore(1, 0, 0.3, 0.3)]
    result = fake_image.plain_compare_generations(pairs).to_prompt
    assert (result.better, result.same, result.worse) == (1, 1, 1)
    assert result.mean_difference == pytest.approx(0.01 / 3)


def test_IMG_1_2_the_plain_rows_are_in_order() -> None:
    assert [fake_image.fake_step_rows(s, batch_size=2, rows=5, seed=0) for s in range(3)] == [
        [0, 1],
        [2, 3],
        [0, 1],
    ]


@pytest.mark.torch
def test_IMG_1_1_the_fake_generation_makes_each_image_alone() -> None:
    pytest.importorskip("torch")
    pipe = fake_image.RecordingPipe()
    spec = generate.GenerationSpec("a cat", "", 10, 2, 3, 7.5, 32)
    images = fake_image.fake_generate_batches(
        pipe, spec, on_step=lambda d, n: None, should_stop=lambda: False
    )
    assert [(i.index, i.seed) for i in images] == [(0, 10), (1, 11)]
    assert len(pipe.calls) == 2
