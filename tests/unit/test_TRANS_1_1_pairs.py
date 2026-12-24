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


def test_TRANS_1_1_the_ten_fast_directions() -> None:
    """Rule 1 and Addendum B1: each of Fast's five other languages with English, both ways."""
    others = ("hi", "kn", "ml", "ta", "te")
    assert set(DIRECTIONS) == {(o, "en") for o in others} | {("en", o) for o in others}
    assert direction("en", "kn").model == "opus-mt-en-dra"
    assert [direction("en", o).prefix for o in ("ml", "ta", "te")] == [
        ">>mal<< ",
        ">>tam<< ",
        ">>tel<< ",
    ]
    assert direction("ta", "en").model == "opus-mt-dra-en" and direction("ta", "en").prefix == ""
    assert all(d.score for d in DIRECTIONS.values())
    assert direction("en", "kn").prefix == ">>kan<< "
    assert direction("kn", "en").prefix == ""


def test_TRANS_1_1_hindi_kannada_and_same_language_refused() -> None:
    with pytest.raises(PairUnsupported, match="English only") as caught:
        direction("hi", "kn")
    assert "Better" in str(caught.value.suggested_action)
    with pytest.raises(PairUnsupported):
        direction("en", "en")
    with pytest.raises(PairUnsupported, match=r"^Fast does not translate Marathi\.$"):
        direction("en", "mr")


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
    # Addendum B4: CJK, Arabic, Urdu and Ethiopic stops end a sentence with or without a space.
    assert split_sentences("你好。我很好！")[0] == ["你好。", "我很好！"]
    assert split_sentences("مرحبا؟ شكرا.")[0] == ["مرحبا؟", "شكرا."]
    assert split_sentences("ठीक है॥ अगला")[0] == ["ठीक है॥", "अगला"]


def test_TRANS_1_1_limits() -> None:
    assert check_text("  hello  ") == "hello"
    with pytest.raises(NoText):
        check_text("   ")
    with pytest.raises(TextTooLong):
        check_text("x" * 2001)
