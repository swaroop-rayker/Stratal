"""The arithmetic of an image LoRA run (ADR-0026 rules 12 and 13): where a chunk of steps
ends, and the learning rate of an update. Pure, so it is tested without PyTorch, and
self-contained (ADR-0027 rule 4), so a bundle's ``run.py`` plans its run the same way."""

import math


def lr_factor(update: int, *, total: int, warmup: int, schedule: str) -> float:
    """Linear warm-up over ``warmup`` updates, then constant, or linearly or along a cosine
    to zero."""
    warm = min(warmup, max(total - 1, 0))
    if warm and update < warm:
        return (update + 1) / warm
    if schedule == "constant":
        return 1.0
    span = max(total - warm, 1)
    done = min(update - warm, span) / span
    if schedule == "linear":  # ADR-0026 Addendum A1
        return 1.0 - done
    return 0.5 * (1 + math.cos(math.pi * done))


def next_boundary(step: int, total: int, accumulate: int, every: list[int]) -> int:
    """The next step after ``step`` that is a multiple of one of ``every`` (0s ignored),
    moved up to an accumulation boundary, at most ``total``."""
    candidates = [((step // n) + 1) * n for n in every if n > 0]
    end = min([total, *candidates])
    end = ((end + accumulate - 1) // accumulate) * accumulate
    return min(end, total)
