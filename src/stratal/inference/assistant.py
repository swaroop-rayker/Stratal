"""The suite assistant: the LLM with six read-only look-ups (LLM-4.1; ADR-0025 rules 10, 11).

The whole answer runs in one answer slot, with the LLM loaded once: the model is offered the
tools, what it calls is run and shown to it, at most :data:`MAX_CALLS` times, and then it
answers. Every look-up is streamed as a ``tool`` event and stored, so the facts are on screen
beside the sentence.

The answer is checked, not trusted: a number or an ID in it that is in no result (nor in the
question) is listed in the ``checked`` event as unverified. No tool starts, changes or deletes.
"""

import json
import re
import time
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Protocol, cast

from stratal.core.logging import get_logger
from stratal.inference.tools import NAMES, ToolResult, definitions

log = get_logger("stratal.inference.assistant")
Json = dict[str, Any]
MAX_CALLS = 3
SYSTEM = (
    "You are Stratal's assistant. You answer questions about the user's own datasets, versions, "
    "jobs, models and studies. Always look things up with a tool before you answer; never "
    "answer from memory. Answer in one or two short sentences, using only what the tools "
    "returned, with the exact numbers and IDs. If a result says to ask the user which one, ask."
)
NUDGE = "Do not answer yet. Call one of the tools now to look it up."
"""Said once when the model answers, or describes a tool, without having looked anything up."""
_ID = re.compile(r"\b(?:ds|mv|ml|job|st|rev)_[0-9a-z]+\b")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
"""A date is one fact, not three numbers: ``2026-12-02`` must not verify a 2 (E-033)."""
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?\s?%?")


class Tools(Protocol):
    def call(self, name: str, arguments: Mapping[str, Any]) -> ToolResult: ...


def _value(token: str) -> tuple[float, int, bool]:
    """A number as written: its value, its decimals, and whether it is a percentage."""
    percent = token.endswith("%")
    plain = token.rstrip("% ").replace(",", "")
    decimals = len(plain.split(".")[1]) if "." in plain else 0
    return float(plain), decimals, percent


def _known(texts: Sequence[str]) -> tuple[list[float], set[str]]:
    """The numbers, and the IDs and dates, that the texts hold."""
    plain = [_DATE.sub(" ", t) for t in texts]
    numbers = [_value(m)[0] for t in plain for m in _NUMBER.findall(t)]
    words = {i for t in texts for i in (*_ID.findall(t), *_DATE.findall(t))}
    return numbers, words


def unverified(answer: str, results: Sequence[str], question: str) -> list[str]:
    """The numbers and IDs of ``answer`` that no result and not the question holds (rule 11).

    A number is verified when some known number, rounded to as many decimals as it is written
    with, equals it; a percentage also when the known number is the share (0.839 → 84 %).
    """
    numbers, words = _known([*results, question])
    named = [*_ID.findall(answer), *_DATE.findall(answer)]
    missing = [w for w in dict.fromkeys(named) if w not in words]
    without_ids = _DATE.sub(" ", _ID.sub(" ", answer))
    for token in dict.fromkeys(m.strip() for m in _NUMBER.findall(without_ids)):
        value, decimals, percent = _value(token)
        known = [*numbers, *(100 * n for n in numbers)] if percent else numbers
        if not any(abs(round(n, decimals) - value) < 10 ** -(decimals + 6) for n in known):
            missing.append(token)
    return missing


def _arguments(given: Any) -> Json:
    if isinstance(given, str):
        try:
            given = json.loads(given)
        except ValueError:
            return {}
    return cast(Json, given) if isinstance(given, dict) else {}


def _written_call(said: str) -> Json | None:
    """A look-up the model wrote as its answer instead of calling it, as Qwen3 does now and
    then: ``{"name": "best_model", "arguments": {…}}``, with or without its tags."""
    plain = re.sub(r"</?tool_call>|```(?:json)?", "", said).strip()
    if not plain.startswith("{"):
        return None
    try:
        call: Any = json.loads(plain)
    except ValueError:
        return None
    if not isinstance(call, dict) or call.get("name") not in NAMES:  # pyright: ignore[reportUnknownMemberType]
        return None
    return {"function": cast(Json, call)}


class Assistant:
    def __init__(self, *, llm: Any, tools: Tools) -> None:
        self._llm = llm
        self._tools = tools

    def start(self, question: str, *, model: str | None = None) -> Iterator[Json]:
        """Take the slot, the GPU and the model now, so a refusal comes before any event."""
        messages: list[Json] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ]
        generation = self._llm.start(messages, route="assistant", model=model)
        return self._events(generation, question, messages)

    def _events(self, generation: Any, question: str, messages: list[Json]) -> Iterator[Json]:
        started: float = generation.started
        results: list[str] = []
        calls = tokens = prompt = 0
        eval_s = 0.0
        text = ""
        nudged = False
        try:
            yield {"event": "meta", **generation.meta}
            while True:
                offer = calls < MAX_CALLS
                reply, asked, final = self._round(generation, messages, offer)
                tokens += int(final.get("eval_count") or 0)
                prompt += int(final.get("prompt_eval_count") or 0)
                eval_s += float(final.get("eval_duration") or 0) / 1e9
                if not asked and calls == 0 and not nudged:
                    nudged = True
                    messages.append({"role": "user", "content": NUDGE})
                    continue
                if not asked or not offer:
                    text = reply
                    break
                messages.append({"role": "assistant", "content": reply, "tool_calls": asked})
                which: str | None = None
                for call in asked:
                    calls += 1
                    event, result = self._look_up(call)
                    results.append(result.for_model())
                    messages.append(
                        {"role": "tool", "tool_name": event["name"], "content": results[-1]}
                    )
                    yield event
                    which = result.ask or which
                    if calls >= MAX_CALLS:
                        break
                if which is not None:  # a question to the user, word for word (rule 12)
                    text = which
                    break
            first = round(1000 * (time.monotonic() - started), 1)
            yield {"event": "token", "text": text}
            yield {
                "event": "checked",
                "unverified": unverified(text, results, question),
                "look_ups": calls,
            }
            yield {
                "event": "done",
                "ttft_ms": first,
                "total_ms": round(1000 * (time.monotonic() - started), 1),
                "prompt_tokens": prompt,
                "output_tokens": tokens,
                "tokens_per_s": round(tokens / eval_s, 1) if eval_s else None,
            }
        finally:
            generation.close()

    def _round(
        self, generation: Any, messages: list[Json], offer: bool
    ) -> tuple[str, list[Json], Json]:
        """One call to the LLM: its text, the look-ups it asks for, and the counters."""
        body: Json = {**generation.body, "messages": messages}
        body["options"] = {**body["options"], "temperature": 0.0}
        if offer:
            body["tools"] = definitions()
        text: list[str] = []
        asked: list[Json] = []
        final: Json = {}
        stream = generation.adapter.api.chat(body)
        try:
            for part in stream:
                message: Json = part.get("message") or {}
                text.append(str(message.get("content") or ""))
                asked.extend(message.get("tool_calls") or [])
                if part.get("done"):
                    final = part
        finally:
            stream.close()
        said = "".join(text).strip()
        if offer and not asked and (written := _written_call(said)) is not None:
            return "", [written], final
        return said, asked, final

    def _look_up(self, call: Json) -> tuple[Json, ToolResult]:
        function: Json = call.get("function") or {}
        name = str(function.get("name") or "")
        arguments = _arguments(function.get("arguments"))
        started = time.monotonic()
        try:
            result = self._tools.call(name, arguments)
        except Exception as exc:  # a timeout, the database away: the model is told, not failed
            log.warning("look_up_failed", tool=name, reason=str(exc))
            result = ToolResult([], f"The look-up failed: {type(exc).__name__}.")
        return {
            "event": "tool",
            "name": name,
            "arguments": arguments,
            "columns": result.columns,
            "rows": result.rows,
            "note": result.note,
            "found": result.count,
            "ms": round(1000 * (time.monotonic() - started), 1),
        }, result
