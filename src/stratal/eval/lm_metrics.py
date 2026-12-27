"""Language modeling metrics (NLL, PPL, BPB) and MoE router-health telemetry (M17).

Owner unit (ADR-0012), handed to the agent on 2026-12-26 ("you write it fully").
Covers ``RUN-1.16``, ``RUN-1.21``, and ``EVAL-1.7`` (ADR-0031 §§2, 4).
Pure Python with zero ML imports so metrics can be verified in ``dev`` as well
as used inside ``worker-gpu``.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

RouterStatus = Literal["healthy", "imbalanced", "collapsed"]


@dataclass(frozen=True, slots=True)
class LMMetrics:
    """Tokenizer-dependent (loss, PPL) and tokenizer-independent (BPB) LM metrics."""

    loss: float
    perplexity: float
    bpb: float
    token_count: int
    utf8_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "loss": self.loss,
            "perplexity": self.perplexity,
            "bpb": self.bpb,
            "token_count": self.token_count,
            "utf8_bytes": self.utf8_bytes,
        }


@dataclass(frozen=True, slots=True)
class RouterHealth:
    """Aggregated MoE load-balancing telemetry across all router layers."""

    num_experts: int
    expert_loads: tuple[float, ...]
    expert_entropy: float
    max_expert_load: float
    dead_experts: int
    status: RouterStatus

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_experts": self.num_experts,
            "expert_loads": list(self.expert_loads),
            "expert_entropy": self.expert_entropy,
            "max_expert_load": self.max_expert_load,
            "dead_experts": self.dead_experts,
            "status": self.status,
        }


def compute_lm_metrics(*, total_nll: float, token_count: int, utf8_bytes: int) -> LMMetrics:
    """Compute mean NLL, capped perplexity, and exact bits-per-byte (BPB)."""
    if total_nll < 0 or token_count < 0 or utf8_bytes < 0:
        raise ValueError("total_nll, token_count, and utf8_bytes must be non-negative")
    loss = (total_nll / token_count) if token_count > 0 else 0.0
    perplexity = math.exp(min(loss, 20.0)) if token_count > 0 else 1.0
    bpb = (total_nll / (utf8_bytes * math.log(2.0))) if utf8_bytes > 0 else 0.0
    return LMMetrics(
        loss=loss,
        perplexity=perplexity,
        bpb=bpb,
        token_count=token_count,
        utf8_bytes=utf8_bytes,
    )


def compute_router_health(
    expert_counts_per_layer: Sequence[Sequence[float]],
    *,
    dead_threshold_ratio: float = 0.01,
) -> RouterHealth:
    """Aggregate per-layer expert token counts into normalized router health metrics."""
    if not expert_counts_per_layer:
        raise ValueError("expert_counts_per_layer must not be empty")
    num_experts = len(expert_counts_per_layer[0])
    if num_experts < 1:
        raise ValueError("num_experts must be >= 1")

    totals = [0.0] * num_experts
    for layer_counts in expert_counts_per_layer:
        if len(layer_counts) != num_experts:
            raise ValueError(
                f"inconsistent expert count across layers: expected {num_experts}, "
                f"got {len(layer_counts)}"
            )
        for i, count in enumerate(layer_counts):
            if count < 0:
                raise ValueError("expert counts must be non-negative")
            totals[i] += float(count)

    grand_total = sum(totals)
    if grand_total <= 0.0:
        loads = tuple(1.0 / num_experts for _ in range(num_experts))
        return RouterHealth(
            num_experts=num_experts,
            expert_loads=loads,
            expert_entropy=1.0,
            max_expert_load=1.0 / num_experts,
            dead_experts=0,
            status="healthy",
        )

    loads = tuple(c / grand_total for c in totals)
    if num_experts == 1:
        entropy = 1.0
    else:
        raw_h = -sum(p * math.log(p) for p in loads if p > 0.0)
        entropy = max(0.0, min(1.0, raw_h / math.log(num_experts)))

    max_load = max(loads)
    dead_cutoff = dead_threshold_ratio / num_experts
    dead_experts = sum(1 for p in loads if p < dead_cutoff)

    collapsed_cap = min(0.85, 2.5 / num_experts) if num_experts >= 2 else 1.0
    if dead_experts > 0 or (num_experts >= 2 and max_load > collapsed_cap):
        status: RouterStatus = "collapsed"
    elif entropy < 0.85:
        status = "imbalanced"
    else:
        status = "healthy"

    return RouterHealth(
        num_experts=num_experts,
        expert_loads=loads,
        expert_entropy=entropy,
        max_expert_load=max_load,
        dead_experts=dead_experts,
        status=status,
    )
