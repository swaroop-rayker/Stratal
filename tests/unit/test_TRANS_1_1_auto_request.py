"""What an *Auto* translation request asks for (TRANS-1.1, UI-1.1; ADR-0025 Addendum A rules
2 and 3)."""

from typing import Any

import pytest

from stratal.inference.translation import auto_translation
from stratal.translate.request import AskBack, Wanted, read_request


@pytest.mark.parametrize(
    ("question", "text", "source", "target", "named"),
    [
        ('Translate "Good morning, friends" into Hindi', "Good morning, friends", "en", "hi", True),
        (
            "Translate into Kannada: Where is the station?",
            "Where is the station?",
            "en",
            "kn",
            True,
        ),
        ("translate good night to hindi", "good night", "en", "hi", True),
        ("How do you say thank you in Kannada?", "thank you", "en", "kn", True),
        ("Translate: आप कैसे हैं?", "आप कैसे हैं?", "hi", "en", False),
        ("आप कैसे हैं?", "आप कैसे हैं?", "hi", "en", False),
        ("ನಮಸ್ಕಾರ, ಹೇಗಿದ್ದೀರಿ?", "ನಮಸ್ಕಾರ, ಹೇಗಿದ್ದೀರಿ?", "kn", "en", False),
        ("आप कैसे हैं? in Kannada", "आप कैसे हैं?", "hi", "kn", True),
        ("“शुभ प्रभात” ಕನ್ನಡಕ್ಕೆ", "शुभ प्रभात", "hi", "kn", True),
    ],
)
def test_TRANS_1_1_auto_finds_the_text_and_the_direction(
    question: str, text: str, source: str, target: str, named: bool
) -> None:
    wanted = read_request(question)
    assert isinstance(wanted, Wanted), wanted
    assert (wanted.text, wanted.source, wanted.target, wanted.target_named) == (
        text,
        source,
        target,
        named,
    )


def test_TRANS_1_1_auto_says_how_the_direction_was_chosen() -> None:
    asked = read_request('Translate "Hello" into Hindi')
    assert isinstance(asked, Wanted)
    assert asked.how() == (
        "English → Hindi, found from the script; "
        "translated the quoted text, into Hindi, as you asked"
    )
    found = read_request("आप कैसे हैं?")
    assert isinstance(found, Wanted)
    assert found.how().endswith("into English, as the text is in Hindi")


@pytest.mark.parametrize(
    ("question", "text", "target"),
    [
        ("Can you translate something for me?", None, None),
        ("Translate this into Hindi", None, "hi"),
        ('Translate "good morning"', "good morning", None),
        ('Translate "Hello" into English', "Hello", None),
        ("Translate: 12:30", None, None),
    ],
)
def test_TRANS_1_1_auto_asks_back_when_it_cannot_tell(
    question: str, text: str | None, target: str | None
) -> None:
    asked = read_request(question)
    assert isinstance(asked, AskBack), asked
    assert (asked.text, asked.target) == (text, target)
    assert asked.question == "What should I translate, and into which language?"


def _fake_translate(text: str, *, target: str, source: str | None = None) -> dict[str, Any]:
    return {
        "text": text.upper(),
        "pairs": [{"source": text, "text": text.upper()}],
        "source": source,
        "target": target,
        "detected": False,
        "model": "opus-mt-en-hi",
        "revision": "4" * 40,
        "display": "MarianMT en→hi",
        "sentences": 1,
        "load_ms": None,
        "translate_ms": 12.0,
    }


def test_TRANS_1_1_auto_translates_fast_and_says_how() -> None:
    """ADR-0025 Addendum A rule 1: the answer names the direction and how it was chosen."""
    events = list(auto_translation('Translate "Good night" into Hindi', _fake_translate))
    assert [e["event"] for e in events] == ["meta", "answer", "done"]
    meta, answer, _ = events
    assert (meta["route"], meta["engine"], meta["detected"]) == ("translator", "fast", True)
    assert answer["text"] == "GOOD NIGHT" and answer["target"] == "hi"
    assert answer["how"].endswith("translated the quoted text, into Hindi, as you asked")


def test_TRANS_1_1_auto_hands_hindi_to_kannada_to_better() -> None:
    """ADR-0028 Addendum A6: no model is asked; the API makes the NLLB job."""
    called: list[str] = []

    def translate(text: str, **_: Any) -> dict[str, Any]:
        called.append(text)
        return {}

    events = list(auto_translation("Translate: आप कैसे हैं? into Kannada", translate))
    assert events == [
        {
            "event": "handoff",
            "to": "translate",
            "text": "आप कैसे हैं?",
            "source": "hi",
            "target": "kn",
            "how": "Hindi → Kannada, found from the script; translated the text after the colon, "
            "into Kannada, as you asked",
        }
    ]
    assert called == []


def test_TRANS_1_1_auto_asks_back_as_a_stored_answer() -> None:
    events = list(auto_translation("Can you translate something?", _fake_translate))
    assert [e["event"] for e in events] == ["asked", "token", "done"]
    assert events[1]["text"] == "What should I translate, and into which language?"
