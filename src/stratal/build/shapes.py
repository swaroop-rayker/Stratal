"""Per-sample tensor shapes for the model builder (ADR-0017 rule 4, ADR-0029 rule 6).

A shape leaves out the batch axis and says what kind of tensor it is, because
the kind decides which layers may follow: a convolution needs an image, an
embedding needs integer tokens, the output head needs a vector.

M16 (ADR-0029) adds ``tensor`` for arbitrary-rank shapes produced by layers such
as ``Conv1d``, ``Stack``, ``Unflatten`` and ``Reshape`` while keeping the four
v1 kinds (``image``, ``vector``, ``sequence``, ``tokens``) and their JSON forms
byte-for-byte unchanged.
"""

import math
from dataclasses import dataclass
from typing import Any, Literal

Kind = Literal["image", "vector", "sequence", "tokens", "tensor"]
DType = Literal["float", "int"]

RANK: dict[Kind, int | None] = {
    "image": 3,
    "vector": 1,
    "sequence": 2,
    "tokens": 1,
    "tensor": None,
}
"""Axes per kind: image (C, H, W), vector (F,), sequence (L, D), tokens (L,), tensor (*dims)."""


@dataclass(frozen=True)
class Shape:
    kind: Kind
    dims: tuple[int, ...]
    vocab: int | None = None
    """The vocabulary size of integer tokens; ``None`` for every other kind."""
    dtype: DType = "float"
    """``int`` for integer token/index tensors, ``float`` otherwise."""

    def __post_init__(self) -> None:
        expected = RANK[self.kind]
        if expected is not None and len(self.dims) != expected:
            raise ValueError(f"a {self.kind} has {expected} axes, got {self.dims}")
        if len(self.dims) < 1:
            raise ValueError("a shape needs at least one axis")
        if any(d < 1 for d in self.dims):
            raise ValueError(f"every axis needs at least 1 element, got {self.dims}")
        if (self.kind == "tokens") != (self.vocab is not None):
            raise ValueError("tokens, and only tokens, carry a vocabulary size")
        if self.kind == "tokens" and self.dtype == "float":
            object.__setattr__(self, "dtype", "int")

    @property
    def elements(self) -> int:
        return math.prod(self.dims)

    @property
    def rank(self) -> int:
        return len(self.dims)

    def describe(self) -> str:
        """``image 3×32×32``, ``vector 128``, ``tokens 64 (vocabulary 20,000)``."""
        text = f"{self.kind} {'×'.join(str(d) for d in self.dims)}"
        return f"{text} (vocabulary {self.vocab:,})" if self.vocab is not None else text

    def as_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "dims": list(self.dims), "vocab": self.vocab}
        if self.kind == "tensor" and self.dtype != "float":
            out["dtype"] = self.dtype
        return out

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Shape":
        kind: Kind = data["kind"]
        dtype: DType = data.get("dtype", "int" if kind == "tokens" else "float")
        return cls(kind, tuple(int(d) for d in data["dims"]), data.get("vocab"), dtype=dtype)


def shape_for_dims(dims: tuple[int, ...], *, dtype: DType = "float") -> Shape:
    """Best-fit ``Shape`` kind for arbitrary float dimensions."""
    if len(dims) == 1:
        return Shape("vector", dims, dtype=dtype)
    if len(dims) == 2:
        return Shape("sequence", dims, dtype=dtype)
    if len(dims) == 3:
        return Shape("image", dims, dtype=dtype)
    return Shape("tensor", dims, dtype=dtype)


class SpecProblem(Exception):
    """A layer cannot take its input. ``code`` is stable (ADR-0017 rule 4, ADR-0029 rule 9)."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        port: str | None = None,
        field: str | None = None,
        fixes: tuple[dict[str, Any], ...] = (),
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.port = port
        self.field = field
        self.fixes = fixes
