"""What an *Auto* translation request asks for (TRANS-1.1, UI-1.1; ADR-0025 Addendum A rules
2 and 3).

:func:`read_request` finds the text to translate and the language to translate it into, or
returns why it cannot, so the answer asks back instead of guessing.

**What to translate:**
1. A part marked out: the text in quotation marks, or after a colon ("Translate: …").
2. Or the request's own pattern: "translate X into Hindi", "how do you say X in Kannada".
3. Or, for a request that is itself not in English, the request with the instruction taken out.

**Into which language:** a language named in the request ("in Hindi", "into Kannada", "to
English", or the language's own name, "हिंदी में", "ಕನ್ನಡಕ್ಕೆ"); otherwise English for a text
not in English. An English text with no language named is asked back.
"""

import re
from dataclasses import dataclass

from stratal.core.errors import NoText
from stratal.translate.pairs import detect_language

NAMES = {"en": "English", "hi": "Hindi", "kn": "Kannada"}
_ENGLISH_NAMES = {"english": "en", "hindi": "hi", "kannada": "kn"}
_OWN_NAMES = {
    "हिंदी": "hi",
    "हिन्दी": "hi",
    "अंग्रेज़ी": "en",
    "अंग्रेजी": "en",
    "कन्नड़": "kn",
    "कन्नड": "kn",
    "ಕನ್ನಡ": "kn",
    "ಹಿಂದಿ": "hi",
    "ಇಂಗ್ಲಿಷ್": "en",
}
_NAMED = re.compile(r"\b(?:in|into|to)\s+(english|hindi|kannada)\b", re.IGNORECASE)
_OWN = re.compile("|".join(sorted(map(re.escape, _OWN_NAMES), key=len, reverse=True)))
_QUOTED = re.compile(r"\"([^\"]+)\"|“([^”]+)”|‘([^’]+)’|«([^»]+)»")
_PATTERNS = (
    re.compile(
        r"^\s*(?:please\s+)?translate\s+(?P<text>.+?)\s+(?:in|into|to)\s+"
        r"(?:english|hindi|kannada)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"^\s*how\s+(?:do|would|can)\s+(?:you|i|we)\s+say\s+(?P<text>.+?)\s+in\s+"
        r"(?:english|hindi|kannada)\b",
        re.IGNORECASE | re.DOTALL,
    ),
)
_INSTRUCTION = re.compile(
    r"\b(?:please\s+)?(?:translate|translation)\b|\b(?:in|into|to)\s+(?:english|hindi|kannada)\b"
    r"|(?:में|ಗೆ|ಕ್ಕೆ)?\s*(?:अनुवाद\s+(?:करें|करो|कीजिए)|ಅನುವಾದಿಸಿ)",
    re.IGNORECASE,
)
ASK = "What should I translate, and into which language?"
_VAGUE = frozenset({"this", "that", "it", "something", "these", "those", "the text"})
"""Words that stand for the text without being it: asked back."""


@dataclass(frozen=True)
class Wanted:
    text: str
    source: str
    target: str
    target_named: bool
    """True when the request named the language; False when English was assumed."""
    part: str = "your message"
    """What was taken as the text: "the quoted text", "the text after the colon"…"""

    def how(self) -> str:
        """How the direction was chosen, and what was translated, for the answer (ADR-0025
        Addendum A rule 1; the mockup's "Translated the quoted text, into Hindi…")."""
        into = (
            f"into {NAMES[self.target]}, as you asked"
            if self.target_named
            else f"into English, as the text is in {NAMES[self.source]}"
        )
        way = f"{NAMES[self.source]} → {NAMES[self.target]}, found from the script"
        return f"{way}; translated {self.part}, {into}"


@dataclass(frozen=True)
class AskBack:
    """The request is not clear enough: the answer asks back (rule 2), with what was found."""

    text: str | None
    target: str | None
    question: str = ASK


def _target(question: str) -> str | None:
    named = _NAMED.search(question)
    if named is not None:
        return _ENGLISH_NAMES[named.group(1).lower()]
    own = _OWN.search(question)
    return None if own is None else _OWN_NAMES[own.group(0)]


def _marked(question: str) -> tuple[str, str] | None:
    """The text marked out, and how it was marked."""
    quoted = _QUOTED.search(question)
    if quoted is not None:
        return next(g for g in quoted.groups() if g).strip(), "the quoted text"
    if ":" in question:
        # "Translate: … into Kannada": the language named after the text is not part of it
        after = _NAMED.sub(" ", question.split(":", 1)[1]).strip(" ,;")
        if after:
            return re.sub(r"[ \t]+", " ", after), "the text after the colon"
    for pattern in _PATTERNS:
        found = pattern.match(question)
        if found is not None and found.group("text").strip().lower() not in _VAGUE:
            return found.group("text").strip(), f"“{found.group('text').strip()}”"
    return None


def _without_instruction(question: str) -> str:
    text = _OWN.sub(" ", _INSTRUCTION.sub(" ", question))
    return re.sub(r"\s+", " ", text).strip(" ,;")


def _language(text: str) -> str | None:
    try:
        return detect_language(text, ("en", "hi", "kn"))  # Auto keeps its three (Addendum B6)
    except NoText:
        return None


def read_request(question: str) -> Wanted | AskBack:
    """Rules 2 and 3: the text and the direction, or why the answer must ask back."""
    target = _target(question)
    marked = _marked(question)
    text, part = marked if marked is not None else (None, "your message")
    if text is None:
        rest = _without_instruction(question)
        if _language(rest) not in (None, "en"):
            text = rest
    source = None if text is None else _language(text)
    if text is None or source is None:
        return AskBack(None, target)
    if target is None:
        if source == "en":
            return AskBack(text, None)
        return Wanted(text, source, "en", target_named=False, part=part)
    if target == source:
        return AskBack(text, None)
    return Wanted(text, source, target, target_named=True, part=part)
