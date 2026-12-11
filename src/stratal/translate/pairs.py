"""Which model serves which direction, the source's script, and sentences (ADR-0028 rules 1, 4, 5).

Plumbing for TRANS-1.1: no model is loaded here, so it is tested everywhere.
"""

import re
from dataclasses import dataclass

from stratal.core.errors import NoText, PairUnsupported, TextTooLong
from stratal.data.parallel import LANGUAGE_NAMES, SCRIPTS

MAX_CHARS = 2000
"""Rule 4: a request is at most this many characters."""


@dataclass(frozen=True)
class Direction:
    source: str
    target: str
    model: str
    """The allow-list name of the MarianMT model (*Fast*)."""
    prefix: str = ""
    """Prepended to every source sentence: a multi-target model's target tag."""


DIRECTIONS: dict[tuple[str, str], Direction] = {
    ("en", "hi"): Direction("en", "hi", "opus-mt-en-hi"),
    ("hi", "en"): Direction("hi", "en", "opus-mt-hi-en"),
    ("en", "kn"): Direction("en", "kn", "opus-mt-en-dra", ">>kan<< "),
    ("kn", "en"): Direction("kn", "en", "opus-mt-dra-en"),
}
"""Rule 1: MarianMT's four directions. NLLB's six are ADR-0028 Addendum A's."""
NLLB = "nllb-200-distilled-600m"
NLLB_CODES: dict[str, str] = {"en": "eng_Latn", "hi": "hin_Deva", "kn": "kan_Knda"}


def direction(source: str, target: str) -> Direction:
    """The *Fast* engine's model for ``source`` → ``target``, or ``pair_unsupported``."""
    if source == target:
        raise PairUnsupported(
            f"The text is already {LANGUAGE_NAMES.get(source, source)}.",
            suggested_action="Choose another target language.",
        )
    found = DIRECTIONS.get((source, target))
    if found is None:
        names = f"{LANGUAGE_NAMES.get(source, source)} to {LANGUAGE_NAMES.get(target, target)}"
        raise PairUnsupported(
            f"Fast translates to and from English only, not {names}.",
            suggested_action="Use Better (NLLB), which translates it directly, or translate "
            "through English in two steps.",
        )
    return found


def detect_language(text: str) -> str:
    """Rule 5: the language whose script holds most of ``text``'s letters; ``no_text`` if none."""
    counts = {
        language: sum(
            1 for c in text if c.isalpha() and any(lo <= ord(c) <= hi for lo, hi in ranges)
        )
        for language, ranges in SCRIPTS.items()
    }
    best = max(counts, key=lambda k: counts[k])
    if counts[best] == 0:
        raise NoText(
            "There are no letters to translate.",
            suggested_action="Type a sentence in English, Hindi or Kannada.",
        )
    return best


_SENTENCE_END = re.compile(r"(?<=[.?!।])\s+|\n+")


def check_text(text: str) -> str:
    """The request's text, stripped, within rule 4's limit."""
    text = text.strip()
    if not text:
        raise NoText("There is nothing to translate.", suggested_action="Type a sentence.")
    if len(text) > MAX_CHARS:
        raise TextTooLong(
            f"The text has {len(text):,} characters; at most {MAX_CHARS:,} are translated at once.",
            suggested_action="Shorten it, or send it in parts.",
        )
    return text


def split_sentences(text: str) -> tuple[list[str], list[str]]:
    """Rule 4: the sentences, and the break after each (so the translation keeps the
    paragraphs): splits after '.', '?', '!' or '।' followed by space, and at line breaks."""
    sentences: list[str] = []
    breaks: list[str] = []
    position = 0
    for match in _SENTENCE_END.finditer(text):
        piece = text[position : match.start()].strip()
        if piece:
            sentences.append(piece)
            breaks.append("\n" if "\n" in match.group() else " ")
        position = match.end()
    tail = text[position:].strip()
    if tail:
        sentences.append(tail)
        breaks.append("")
    return sentences, breaks


def join_sentences(translations: list[str], breaks: list[str]) -> str:
    return "".join(t + b for t, b in zip(translations, breaks, strict=True)).strip()
