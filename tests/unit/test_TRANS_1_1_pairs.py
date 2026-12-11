"""TRANS-1.1: directions, the source's script, sentences and limits (ADR-0028 rules 1, 4, 5)."""

import pytest

from stratal.core.errors import NoText, PairUnsupported, TextTooLong
from stratal.translate.pairs import (
    DIRECTIONS,
    check_text,
    detect_language,
    direction,
    join_sentences,
    split_sentences,
)


def test_TRANS_1_1_the_four_fast_directions() -> None:
    assert set(DIRECTIONS) == {("en", "hi"), ("hi", "en"), ("en", "kn"), ("kn", "en")}
    assert direction("en", "kn").model == "opus-mt-en-dra"
    assert direction("en", "kn").prefix == ">>kan<< "
    assert direction("kn", "en").prefix == ""


def test_TRANS_1_1_hindi_kannada_and_same_language_refused() -> None:
    with pytest.raises(PairUnsupported, match="English only") as caught:
        direction("hi", "kn")
    assert "Better" in str(caught.value.suggested_action)
    with pytest.raises(PairUnsupported):
        direction("en", "en")


def test_TRANS_1_1_source_found_from_the_script() -> None:
    assert detect_language("A black box in your car?") == "en"
    assert detect_language("आपकी कार में ब्लैक बॉक्स? (GPS)") == "hi"
    assert detect_language("ನಿಮ್ಮ ಕಾರಿನಲ್ಲಿ ಕಪ್ಪು ಪೆಟ್ಟಿಗೆ?") == "kn"
    with pytest.raises(NoText):
        detect_language("2026-12-11 · 14:05")


def test_TRANS_1_1_sentences_split_and_rejoined() -> None:
    text = "A black box in your car? It was not wanted.\nपहला वाक्य। दूसरा वाक्य।"
    sentences, breaks = split_sentences(text)
    assert sentences == [
        "A black box in your car?",
        "It was not wanted.",
        "पहला वाक्य।",
        "दूसरा वाक्य।",
    ]
    assert breaks == [" ", "\n", " ", ""]
    assert join_sentences([s.upper() for s in sentences], breaks) == text.upper()
    assert split_sentences("No end mark") == (["No end mark"], [""])


def test_TRANS_1_1_limits() -> None:
    assert check_text("  hello  ") == "hello"
    with pytest.raises(NoText):
        check_text("   ")
    with pytest.raises(TextTooLong):
        check_text("x" * 2001)
