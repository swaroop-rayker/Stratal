"""TRANS-1.1, ADR-0028 Addendum B: every language the translators know, and detection by script.

The table's codes are checked against NLLB-200's own tokenizer where the model is pulled
(``test_TRANS_1_1_the_table_matches_nllb``); here, its shape and the detection rules.
"""

import pytest
from pydantic import BaseModel, ValidationError

from stratal.core.errors import NoText
from stratal.translate.config import Language
from stratal.translate.languages import (
    BY_CODE,
    LANGUAGES,
    MEASURED,
    NLLB_CODES,
    detect,
    name,
    shared,
)
from stratal.translate.pairs import FAST_LANGUAGES, fast_lacks


def test_TRANS_1_1_the_table_holds_nllbs_202_languages() -> None:
    assert len(LANGUAGES) == 202 and len(BY_CODE) == 202 and len(set(NLLB_CODES.values())) == 202
    assert NLLB_CODES["en"] == "eng_Latn" and NLLB_CODES["hi"] == "hin_Deva"
    assert NLLB_CODES["kn"] == "kan_Knda" and NLLB_CODES["mr"] == "mar_Deva"
    assert NLLB_CODES["ar"] == "arb_Arab" and NLLB_CODES["kas_Deva"] == "kas_Deva"
    assert name("mr") == "Marathi" and name("zho_Hans") == "Chinese (Simplified)"
    assert name("xx") == "xx"
    assert MEASURED == ("en", "hi", "kn")
    assert all(code in BY_CODE for code in FAST_LANGUAGES)
    # A language with two scripts keeps NLLB's codes, so the menu can tell them apart.
    assert {"ace_Arab", "ace_Latn", "kas_Arab", "kas_Deva", "zho_Hans", "zho_Hant"} <= set(BY_CODE)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Where is the nearest railway station?", "en"),
        ("आपकी कार में ब्लैक बॉक्स?", "hi"),
        ("ನಿಮ್ಮ ಕಾರಿನಲ್ಲಿ", "kn"),
        ("அருகிலுள்ள ரயில் நிலையம் எங்கே?", "ta"),
        ("సమీప రైల్వే స్టేషన్ ఎక్కడ ఉంది?", "te"),
        ("ഏറ്റവും അടുത്തുള്ള റെയിൽവേ സ്റ്റേഷൻ", "ml"),
        ("أين أقرب محطة قطار؟", "ar"),
        ("Где ближайшая станция?", "ru"),
        ("最近的火车站在哪里？", "zho_Hans"),
        ("最寄りの駅はどこですか？", "ja"),
        ("가장 가까운 기차역은 어디입니까?", "ko"),
        ("Πού είναι ο σταθμός;", "el"),
        ("สถานีรถไฟที่ใกล้ที่สุดอยู่ที่ไหน", "th"),
    ],
)
def test_TRANS_1_1_the_source_found_from_its_script(text: str, expected: str) -> None:
    assert detect(text) == expected


def test_TRANS_1_1_a_shared_script_is_a_guess() -> None:
    """Rule B3: Latin, Devanagari, Arabic … give a default, marked as a guess; a script one
    language alone uses does not."""
    assert shared("en") and shared("hi") and shared("ar") and shared("zho_Hans")
    assert not shared("ta") and not shared("ko") and not shared("el")
    # Among Fast's six, every script is one language's: nothing is a guess.
    assert not any(shared(code, FAST_LANGUAGES) for code in FAST_LANGUAGES)


def test_TRANS_1_1_detection_among_an_engines_languages() -> None:
    assert detect("सर्वात जवळचे स्टेशन कुठे आहे?", FAST_LANGUAGES) == "hi"
    assert detect("Bonjour, où est la gare ?", ("en", "hi", "kn")) == "en"
    with pytest.raises(NoText):
        detect("أين أقرب محطة قطار؟", FAST_LANGUAGES)  # Fast has no Arabic-script language
    with pytest.raises(NoText):
        detect("2026-12-12 · 14:05")


def test_TRANS_1_1_why_fast_cannot() -> None:
    assert fast_lacks("en", "mr") == "Fast does not translate Marathi."
    assert fast_lacks("ar", "en") == "Fast does not translate Modern Standard Arabic."
    assert fast_lacks("ta", "hi") == "Fast translates to and from English only, not Tamil to Hindi."


def test_TRANS_1_1_a_request_names_a_known_language() -> None:
    class Body(BaseModel):
        target: Language

    assert Body(target="mr").target == "mr"
    assert Body(target="kas_Deva").target == "kas_Deva"
    with pytest.raises(ValidationError):
        Body(target="klingon")
