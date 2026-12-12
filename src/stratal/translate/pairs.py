"""Which model serves which direction, the source's script, and sentences (ADR-0028 rules 1,
4, 5 and Addendum B).

Plumbing for TRANS-1.1: no model is loaded here, so it is tested everywhere.
"""

import re
from collections.abc import Collection
from dataclasses import dataclass

from stratal.core.errors import NoText, PairUnsupported, TextTooLong
from stratal.translate.languages import NLLB_CODES as NLLB_CODES  # Addendum B1: NLLB's codes
from stratal.translate.languages import detect, name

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
    score: str = ""
    """What is known of its quality, for SCR-12's tooltip (the model card's, or this app's)."""


DIRECTIONS: dict[tuple[str, str], Direction] = {
    ("en", "hi"): Direction(
        "en", "hi", "opus-mt-en-hi", score="measured here · IITB test BLEU 10.8"
    ),
    ("hi", "en"): Direction("hi", "en", "opus-mt-hi-en", score="Tatoeba BLEU 40.4"),
    ("en", "kn"): Direction("en", "kn", "opus-mt-en-dra", ">>kan<< ", "Tatoeba BLEU 4.7"),
    ("kn", "en"): Direction("kn", "en", "opus-mt-dra-en", score="Tatoeba BLEU 9.1"),
    ("en", "ml"): Direction("en", "ml", "opus-mt-en-dra", ">>mal<< ", "Tatoeba BLEU 13.1"),
    ("ml", "en"): Direction("ml", "en", "opus-mt-dra-en", score="Tatoeba BLEU 42.0"),
    ("en", "ta"): Direction("en", "ta", "opus-mt-en-dra", ">>tam<< ", "Tatoeba BLEU 9.0"),
    ("ta", "en"): Direction("ta", "en", "opus-mt-dra-en", score="Tatoeba BLEU 30.2"),
    ("en", "te"): Direction("en", "te", "opus-mt-en-dra", ">>tel<< ", "Tatoeba BLEU 7.1"),
    ("te", "en"): Direction("te", "en", "opus-mt-dra-en", score="Tatoeba BLEU 15.9"),
}
"""Rule 1 and Addendum B1: MarianMT's ten directions, each language with English. The scores
are the model cards' Tatoeba BLEU, except en→hi's, measured here (S-17)."""
FAST_LANGUAGES: tuple[str, ...] = ("en", "hi", "kn", "ml", "ta", "te")
NLLB = "nllb-200-distilled-600m"


def direction(source: str, target: str) -> Direction:
    """The *Fast* engine's model for ``source`` → ``target``, or ``pair_unsupported``."""
    if source == target:
        raise PairUnsupported(
            f"The text is already {name(source)}.",
            suggested_action="Choose another target language.",
        )
    found = DIRECTIONS.get((source, target))
    if found is None:
        raise PairUnsupported(fast_lacks(source, target), suggested_action=USE_BETTER)
    return found


USE_BETTER = "Use Better (NLLB), which translates it directly."


def fast_lacks(source: str, target: str) -> str:
    """Why *Fast* cannot translate ``source`` → ``target`` (SCREENS.md v10's line)."""
    missing = next((c for c in (target, source) if c not in FAST_LANGUAGES), None)
    if missing is not None:
        return f"Fast does not translate {name(missing)}."
    return f"Fast translates to and from English only, not {name(source)} to {name(target)}."


def detect_language(text: str, among: Collection[str] | None = None) -> str:
    """Rules 5 and B3: the language whose script holds most of ``text``'s letters, among
    ``among`` when given; ``no_text`` if none (:func:`stratal.translate.languages.detect`)."""
    return detect(text, among)


_SENTENCE_END = re.compile(r"(?<=[.?!।])\s+|(?<=[。？！؟۔።॥])\s*|\n+")
"""Rule B4: Latin and Devanagari stops need a space after them; CJK, Arabic, Urdu, Ethiopic
and Devanagari's double danda end a sentence with or without one."""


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
    paragraphs): splits after '.', '?', '!' or '।' followed by space, after '。', '？', '！',
    '؟', '۔', '።' or '॥', and at line breaks."""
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
