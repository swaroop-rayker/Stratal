"""Language modeling metrics (NLL, PPL, BPB) and MoE router-health telemetry (M17).

Owner unit (ADR-0012), handed to the agent on 2026-12-26 ("you write it fully").
Covers ``RUN-1.16``, ``RUN-1.21``, and ``EVAL-1.7`` (ADR-0031 §§2, 4).
Pure Python with zero ML imports so metrics can be verified in ``dev`` as well
as used inside ``worker-gpu``.
"""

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
    """Compute mean NLL, capped perplexity, and exact bits-per-byte (BPB).

    Contract:
    - ``loss = total_nll / token_count`` (0.0 when ``token_count == 0``).
    - ``perplexity = exp(min(loss, 20.0))`` (1.0 when ``token_count == 0``).
    - ``bpb = total_nll / (utf8_bytes * ln(2))`` (0.0 when ``utf8_bytes == 0``).
    - Raises ``ValueError`` if any input is negative.
    """
    raise NotImplementedError("Owner unit compute_lm_metrics (RUN-1.16, EVAL-1.7)")


def compute_router_health(
    expert_counts_per_layer: Sequence[Sequence[float]],
    *,
    dead_threshold_ratio: float = 0.01,
) -> RouterHealth:
    """Aggregate per-layer expert token counts into normalized router health metrics.

    Contract:
    - ``expert_counts_per_layer`` is a non-empty sequence of per-layer count vectors,
      all having the same length ``E >= 1`` and non-negative entries.
    - Sums counts element-wise across layers to form ``expert_loads`` (normalized to sum
      to 1.0, or uniform ``1/E`` if total count is 0).
    - ``expert_entropy`` is normalized Shannon entropy ``-sum(p_i * ln(p_i)) / ln(E)``
      in ``[0.0, 1.0]`` (1.0 when ``E == 1``).
    - ``max_expert_load = max(expert_loads)``.
    - ``dead_experts`` is the number of experts with ``load < dead_threshold_ratio / E``
      (0 when total count is 0).
    - ``status`` is ``"collapsed"`` if ``dead_experts > 0`` or (``E >= 2`` and
      ``max_expert_load > min(0.85, 2.5 / E)``), ``"imbalanced"`` if
      ``expert_entropy < 0.85``, else ``"healthy"``.
    """
    raise NotImplementedError("Owner unit compute_router_health (RUN-1.21)")
