"""A message in *Auto* mode, as the API hands it to the router (ADR-0025). Apart from
:mod:`stratal.inference.router` so only that module imports LangGraph."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

Json = dict[str, Any]
Events = Iterator[Json]


@dataclass(frozen=True)
class AutoRequest:
    """A message in *Auto* mode."""

    question: str
    messages: list[Json]
    """The conversation for the LLM, the question last."""
    index_version_id: str | None = None
    labelled_version_id: str | None = None
    model: str | None = None
    image: Any = None
    """A decoded PIL image, or ``None``."""
    request_id: str = "r_unknown"
