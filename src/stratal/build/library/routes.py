"""Routes and merges for the free-form builder (BUILD-2.8, ADR-0029 rules 7, 9 and 10).

Covers: ``branch``, ``add``, ``concat``, ``multiply``, ``stack``, ``gate``,
``switch``, ``weighted_sum``, ``stop_gradient``, ``skip``.
(``topk_router`` and ``moe_ffn`` arrive in Part 2 alongside the MoE owner units.)
"""

from collections.abc import Mapping
from typing import Any, ClassVar, Literal

from pydantic import Field

from stratal.build.library.base import (
    MERGE_PORTS,
    AppliedV2,
    BaseLayerV2,
    LayerOrigin,
    PortSpec,
    merge_inputs,
    normalise_axis,
    require_float,
    single_input,
)
from stratal.build.shapes import Shape, SpecProblem, shape_for_dims

GROUP = "Routes and merges"


class Branch(BaseLayerV2):
    """Explicit fan-out pass-through; feeds several downstream edges with one tensor."""

    type: Literal["branch"] = "branch"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Branch"
    origin: ClassVar[LayerOrigin] = "torch"

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        return AppliedV2({"out": shape}, 0)


class Skip(BaseLayerV2):
    """Explicit long-range skip pass-through (drawn around skipped blocks)."""

    type: Literal["skip"] = "skip"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Skip"
    origin: ClassVar[LayerOrigin] = "existing"

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        return AppliedV2({"out": shape}, 0)


class StopGradient(BaseLayerV2):
    """Passes tensor values forward while blocking gradients backward (``x.detach()``)."""

    type: Literal["stop_gradient"] = "stop_gradient"
    group: ClassVar[str] = "Transformations"
    title: ClassVar[str] = "Stop gradient"
    origin: ClassVar[LayerOrigin] = "torch"

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        return AppliedV2({"out": shape}, 0)


class AddV2(BaseLayerV2):
    """Element-wise sum of two or more identically shaped tensors (residual merge)."""

    type: Literal["add"] = "add"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Add"
    origin: ClassVar[LayerOrigin] = "existing"

    def input_ports(self) -> tuple[PortSpec, ...]:
        return MERGE_PORTS

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shapes = merge_inputs(inputs, "Add")
        for s in shapes:
            require_float(s, "Add")
        if len({s.dims for s in shapes}) > 1:
            desc = ", ".join(s.describe() for s in shapes)
            raise SpecProblem("shape_mismatch", f"Add needs equal shapes, got {desc}")
        return AppliedV2({"out": shapes[0]}, 0)


class Multiply(BaseLayerV2):
    """Element-wise product of two or more identically shaped tensors."""

    type: Literal["multiply"] = "multiply"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Multiply"
    origin: ClassVar[LayerOrigin] = "torch"

    def input_ports(self) -> tuple[PortSpec, ...]:
        return MERGE_PORTS

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shapes = merge_inputs(inputs, "Multiply")
        for s in shapes:
            require_float(s, "Multiply")
        if len({s.dims for s in shapes}) > 1:
            desc = ", ".join(s.describe() for s in shapes)
            raise SpecProblem("shape_mismatch", f"Multiply needs equal shapes, got {desc}")
        return AppliedV2({"out": shapes[0]}, 0)


class ConcatV2(BaseLayerV2):
    """Join two or more tensors along ``axis`` (sample-space axis, without batch)."""

    type: Literal["concat"] = "concat"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Concat"
    origin: ClassVar[LayerOrigin] = "existing"

    axis: int = Field(
        default=-1,
        ge=-4,
        le=4,
        description=(
            "Sample axis to join along (-1 is the last/feature axis; "
            "0 is channel or sequence length)."
        ),
    )

    def input_ports(self) -> tuple[PortSpec, ...]:
        return MERGE_PORTS

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shapes = merge_inputs(inputs, "Concat")
        for s in shapes:
            require_float(s, "Concat")
        ranks = {s.rank for s in shapes}
        if len(ranks) > 1:
            desc = ", ".join(s.describe() for s in shapes)
            raise SpecProblem("rank_mismatch", f"Concat needs inputs of equal rank, got {desc}")
        rank = shapes[0].rank
        ax = normalise_axis(self.axis, rank, "Concat")
        rest = {tuple(d for i, d in enumerate(s.dims) if i != ax) for s in shapes}
        if len(rest) > 1:
            fixes: list[dict[str, Any]] = []
            # Offer changing axis if another axis matches (frame E: 64×256 + 48×256)
            for alt in range(rank):
                if alt == ax:
                    continue
                alt_rest = {tuple(d for i, d in enumerate(s.dims) if i != alt) for s in shapes}
                if len(alt_rest) == 1:
                    fixes.append(
                        {
                            "kind": "change_axis",
                            "label": f"Concat on axis {alt}",
                            "params": {"axis": alt},
                        }
                    )
            # Offer pooling sequences to vectors when joining sequences along last axis
            if all(s.kind == "sequence" for s in shapes) and ax == 1:
                fixes.append(
                    {
                        "kind": "insert_pool",
                        "label": "Pool both first",
                        "params": {"mode": "mean"},
                    }
                )
            desc = " and ".join(s.describe() for s in shapes)
            raise SpecProblem(
                "shape_mismatch",
                f"Concat on axis {self.axis} needs equal sizes on every other axis: got {desc}",
                field="axis",
                fixes=tuple(fixes),
            )
        dims = list(shapes[0].dims)
        dims[ax] = sum(s.dims[ax] for s in shapes)
        out = (
            Shape(shapes[0].kind, tuple(dims))
            if len({s.kind for s in shapes}) == 1
            else shape_for_dims(tuple(dims))
        )
        return AppliedV2({"out": out}, 0)


class Stack(BaseLayerV2):
    """Stack two or more equal-shaped tensors along a new sample axis."""

    type: Literal["stack"] = "stack"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Stack"
    origin: ClassVar[LayerOrigin] = "torch"

    axis: int = Field(
        default=0,
        ge=-4,
        le=4,
        description="Position of the new stacked axis in sample space.",
    )

    def input_ports(self) -> tuple[PortSpec, ...]:
        return MERGE_PORTS

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shapes = merge_inputs(inputs, "Stack")
        for s in shapes:
            require_float(s, "Stack")
        if len({s.dims for s in shapes}) > 1:
            desc = ", ".join(s.describe() for s in shapes)
            raise SpecProblem("shape_mismatch", f"Stack needs equal shapes, got {desc}")
        base = shapes[0].dims
        out_rank = len(base) + 1
        ax = normalise_axis(self.axis, out_rank, "Stack")
        dims = (*base[:ax], len(shapes), *base[ax:])
        return AppliedV2({"out": Shape("tensor", dims)}, 0)


class Gate(BaseLayerV2):
    """Learned or fixed scalar/channel gate scaling a route (mockup frame A & D)."""

    type: Literal["gate"] = "gate"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Gate"
    origin: ClassVar[LayerOrigin] = "torch"

    mode: Literal["tanh_alpha", "sigmoid_input", "fixed"] = Field(
        default="tanh_alpha",
        description=(
            "'tanh_alpha': learned scalar tanh(α); 'sigmoid_input': learned linear gate; "
            "'fixed': constant multiplier."
        ),
    )
    init_value: float = Field(
        default=0.0,
        ge=-10.0,
        le=10.0,
        description="Initial value of α for tanh_alpha (0 starts the branch closed).",
    )
    fixed_weight: float = Field(
        default=1.0,
        ge=-10.0,
        le=10.0,
        description="Constant multiplier for 'fixed' mode.",
    )

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Gate")
        if self.mode == "tanh_alpha":
            params = 1
        elif self.mode == "sigmoid_input":
            width = shape.dims[-1]
            params = width * width + width
        else:
            params = 0
        return AppliedV2({"out": shape}, params)


class Switch(BaseLayerV2):
    """Selects one route among equally shaped inputs by task, modality or train/eval mode."""

    type: Literal["switch"] = "switch"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Switch"
    origin: ClassVar[LayerOrigin] = "torch"

    by: Literal["task", "modality", "train_eval"] = Field(
        default="task",
        description="What picks the active route.",
    )
    active_branch: int = Field(
        default=0,
        ge=0,
        le=15,
        description="Zero-based index of the branch active by default.",
    )

    def input_ports(self) -> tuple[PortSpec, ...]:
        return MERGE_PORTS

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shapes = merge_inputs(inputs, "Switch")
        for s in shapes:
            require_float(s, "Switch")
        if self.active_branch >= len(shapes):
            raise SpecProblem(
                "invalid_branch",
                f"active_branch {self.active_branch} is out of range for "
                f"{len(shapes)} connected branches",
                field="active_branch",
            )
        if len({s.dims for s in shapes}) > 1:
            desc = ", ".join(s.describe() for s in shapes)
            raise SpecProblem("shape_mismatch", f"Switch branches must share a shape, got {desc}")
        return AppliedV2({"out": shapes[self.active_branch]}, 0)


class WeightedSum(BaseLayerV2):
    """Weighted linear combination of two or more equal-shaped routes."""

    type: Literal["weighted_sum"] = "weighted_sum"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Weighted sum"
    origin: ClassVar[LayerOrigin] = "torch"

    learnable: bool = Field(
        default=True,
        description="Learn one scalar weight per incoming route (softmax-normalised).",
    )

    def input_ports(self) -> tuple[PortSpec, ...]:
        return MERGE_PORTS

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shapes = merge_inputs(inputs, "Weighted sum")
        for s in shapes:
            require_float(s, "Weighted sum")
        if len({s.dims for s in shapes}) > 1:
            desc = ", ".join(s.describe() for s in shapes)
            raise SpecProblem("shape_mismatch", f"Weighted sum needs equal shapes, got {desc}")
        params = len(shapes) if self.learnable else 0
        return AppliedV2({"out": shapes[0]}, params)


class TopKRouterLayer(BaseLayerV2):
    """Per-token top-k expert router with load-balancing auxiliary loss (owner unit)."""

    type: Literal["topk_router"] = "topk_router"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Top-k router"
    origin: ClassVar[LayerOrigin] = "scratch"

    num_experts: int = Field(default=8, ge=2, le=256, description="Number of experts to score.")
    top_k: int = Field(default=2, ge=1, le=16, description="Active experts per token.")
    aux_weight: float = Field(
        default=0.01, ge=0.0, le=1.0, description="Load-balancing loss weight."
    )

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Top-k router")
        if self.top_k > self.num_experts:
            raise SpecProblem(
                "invalid_topk",
                f"top_k ({self.top_k}) cannot exceed num_experts ({self.num_experts})",
                field="top_k",
            )
        width = shape.dims[-1]
        out_dims = (*shape.dims[:-1], self.top_k)
        return AppliedV2({"out": shape_for_dims(out_dims)}, width * self.num_experts)


class MoEFFNLayer(BaseLayerV2):
    """Sparse Mixture-of-Experts FFN with top-k routing and optional shared expert (owner unit)."""

    type: Literal["moe_ffn"] = "moe_ffn"
    group: ClassVar[str] = GROUP
    title: ClassVar[str] = "Mixture of experts"
    origin: ClassVar[LayerOrigin] = "scratch"

    hidden_dim: int = Field(default=512, ge=16, le=65_536, description="Hidden width per expert.")
    num_experts: int = Field(default=8, ge=2, le=256, description="Number of expert MLPs.")
    top_k: int = Field(default=2, ge=1, le=16, description="Active experts per token.")
    mlp_kind: Literal["swiglu", "gelu", "relu"] = Field(
        default="swiglu", description="Expert MLP structure."
    )
    bias: bool = Field(default=False, description="Biases on expert linear layers.")
    shared_expert: bool = Field(
        default=False, description="Add a shared expert run on every token."
    )
    shared_hidden_dim: int | None = Field(
        default=None, ge=16, le=65_536, description="Shared expert hidden width."
    )
    aux_weight: float = Field(
        default=0.01, ge=0.0, le=1.0, description="Load-balancing loss weight."
    )

    def apply_ports(self, inputs: Mapping[str, list[Shape]]) -> AppliedV2:
        shape = single_input(inputs)
        require_float(shape, "Mixture of experts")
        if self.top_k > self.num_experts:
            raise SpecProblem(
                "invalid_topk",
                f"top_k ({self.top_k}) cannot exceed num_experts ({self.num_experts})",
                field="top_k",
            )
        d = shape.dims[-1]

        def _mlp(h: int) -> int:
            if self.mlp_kind == "swiglu":
                return 3 * d * h + (2 * h + d if self.bias else 0)
            return 2 * d * h + (h + d if self.bias else 0)

        one = _mlp(self.hidden_dim)
        router_p = d * self.num_experts
        shared_p = _mlp(self.shared_hidden_dim or self.hidden_dim) if self.shared_expert else 0
        total = router_p + self.num_experts * one + shared_p
        inactive = (self.num_experts - self.top_k) * one
        return AppliedV2({"out": shape}, total, inactive_parameters=inactive)


ROUTE_LAYER_TYPES: tuple[type[BaseLayerV2], ...] = (
    Branch,
    Skip,
    StopGradient,
    AddV2,
    Multiply,
    ConcatV2,
    Stack,
    Gate,
    Switch,
    WeightedSum,
    TopKRouterLayer,
    MoEFFNLayer,
)
