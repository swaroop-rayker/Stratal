# pyright: basic, reportMissingImports=false
"""TRANS-1.2.AC1 and EVAL-1.4.AC1: compare_translations scores and compares systems.

An owner unit (ADR-0028 rule 41) on sacreBLEU and NumPy, so the tests are marked ``ml`` and
run in the ``worker-cpu`` image (check.ps1, step "ml"); elsewhere they skip.
"""

import pytest

sacrebleu = pytest.importorskip("sacrebleu")
pytest.importorskip("numpy")

from stratal.eval.translate_compare import compare_translations  # noqa: E402

pytestmark = [pytest.mark.ml, pytest.mark.xfail(raises=NotImplementedError, strict=True)]

REFS = [
    "the cat sat on the mat",
    "a black box in your car",
    "it was not something people wanted",
    "several states are not waiting",
    "the committee will report in three months",
    "wash the rice and soak it",
]
BASE = [
    "the cat sat on a mat",
    "black box in car",
    "it was nothing people wanted",
    "many states do not wait",
    "committee reports in three months",
    "rice wash soak",
]
GOOD = [*REFS[:5], "rice wash soak"]


def test_TRANS_1_2_scores_equal_sacrebleu() -> None:
    result = compare_translations({"base": BASE, "lora": GOOD}, REFS, base="base")
    base, lora = result.systems
    assert base.name == "base" and base.bleu_vs_base is None and base.examples == ()
    assert base.bleu == pytest.approx(sacrebleu.corpus_bleu(BASE, [REFS]).score)
    assert lora.chrf == pytest.approx(sacrebleu.corpus_chrf(GOOD, [REFS]).score)
    assert (
        result.pairs == 6
        and "nrefs" in result.bleu_signature
        and "chrF" not in result.bleu_signature
    )


def test_TRANS_1_2_better_system_and_its_interval() -> None:
    result = compare_translations({"base": BASE, "lora": GOOD}, REFS, base="base", resamples=200)
    lora = result.systems[1]
    assert lora.bleu_vs_base is not None and lora.bleu_vs_base.difference > 0
    assert lora.bleu_vs_base.low <= lora.bleu_vs_base.difference <= lora.bleu_vs_base.high
    assert (lora.better, lora.same, lora.worse) == (5, 1, 0)
    assert [e.index for e in lora.examples][:1] and all(e.gain > 0 for e in lora.examples)
    assert lora.chrf_vs_base is not None and lora.chrf_vs_base.verdict == "better"


def test_TRANS_1_2_identical_systems_are_the_same() -> None:
    result = compare_translations(
        {"base": BASE, "copy": list(BASE)}, REFS, base="base", resamples=200
    )
    copy = result.systems[1]
    assert copy.bleu_vs_base is not None
    assert (copy.bleu_vs_base.low, copy.bleu_vs_base.high) == (0.0, 0.0)
    assert copy.bleu_vs_base.verdict == "same" and copy.same == 6 and copy.examples == ()


def test_TRANS_1_2_seeded_and_ordered() -> None:
    a = compare_translations(
        {"base": BASE, "x": GOOD, "y": BASE[::-1]}, REFS, base="base", resamples=150, seed=4
    )
    b = compare_translations(
        {"base": BASE, "x": GOOD, "y": BASE[::-1]}, REFS, base="base", resamples=150, seed=4
    )
    assert a == b and [s.name for s in a.systems] == ["base", "x", "y"]


def test_TRANS_1_2_bad_input_refused() -> None:
    with pytest.raises(ValueError):
        compare_translations({"lora": GOOD}, REFS, base="base")
    with pytest.raises(ValueError):
        compare_translations({"base": BASE[:3]}, REFS, base="base")
    with pytest.raises(ValueError):
        compare_translations({"base": BASE[:1]}, REFS[:1], base="base")
    with pytest.raises(ValueError):
        compare_translations({"base": BASE}, REFS, base="base", resamples=10)
