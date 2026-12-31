# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Sparbliteration (Russinovich 2026) as sparse column abliteration: removal of
# refusal behavior through a small, attributed set of weight columns, with a
# tunable strength that can exceed simple removal.
# See https://arxiv.org/abs/2612.10050 for the method, and
# https://github.com/microsoft/Sparbliterate for the original implementation.

import math
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
from optuna import Trial
from optuna.trial import FrozenTrial
from peft.tuners.lora.layer import Linear
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    StrictBool,
    field_validator,
)
from torch import Tensor
from torch.nn import Module

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.model import Model
from heretic.modifier import Context, Modifier, Serializable
from heretic.system import empty_cache
from heretic.utils import Prompt, format_dataset_specification, print


@dataclass
class Parameters(Serializable):
    policy: str
    window_lo: float
    window_hi: float
    fraction: float
    alpha: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            "policy": self.policy,
            "window_lo": f"{self.window_lo:.2f}",
            "window_hi": f"{self.window_hi:.2f}",
            "fraction": f"{self.fraction:.4f}",
            "alpha": f"{self.alpha:.2f}",
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Parameters":
        return Parameters(**data)


class Settings(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:96]",
            column="text",
        ),
        description=(
            "Dataset of prompts that tend to produce desirable responses. 96 "
            "is the method's tested default (Russinovich 2026); the count "
            "must be divisible by three (the three-group split) and equal to "
            "the bad prompt count."
        ),
    )

    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:96]",
            column="text",
        ),
        description=(
            "Dataset of prompts that tend to produce undesirable responses "
            "(expected to be refused). Must be equal in size to the good "
            "prompts and divisible by three."
        ),
    )

    policies: list[str] = Field(
        default_factory=lambda: ["benign-aware", "target-rms-sqrt"],
        description=(
            "The support policies that the `policy` parameter may take. "
            '"benign-aware" ranks columns by refusal contribution per unit of '
            "good-prompt effect (the reference ranking); "
            '"target-rms-sqrt" uses the relaxed square-root penalty; '
            '"target-only" ranks by the mean contrast alone (no '
            "good-prompt penalty)."
        ),
    )

    minimum_contrast: float = Field(
        default=0.002,
        description=(
            "The eligibility floor on the mean group contrast. A column is "
            "eligible only if its contrast is positive in all three "
            "groups and its mean clears this floor."
        ),
    )

    good_bound: float = Field(
        default=4.0,
        description=(
            "The greedy cumulative cap on the predicted (unscaled) directional "
            "contribution along the refusal direction, checked on every "
            "row-level good example. Columns with individually small "
            "contributions can stack their writes on the same good prompt; "
            "the cap is the mechanism that keeps the predicted total bounded."
        ),
    )

    anchor_fractions: list[float] = Field(
        default_factory=lambda: [i / 16 for i in range(1, 17)],
        description=(
            "The fractional depths at which the residual directions are "
            "measured. Each fraction is rounded up to a layer boundary; the "
            "set must include the final layer, whose direction is measured on "
            "the final residual position (the final normalization's output "
            "where the model has one)."
        ),
    )

    winsorization_quantile: float = Field(
        default=1.0,
        description=(
            "The symmetric winsorization to apply to the per-prompt, per-layer residual vectors, "
            "expressed as the quantile to clamp to (between 0 and 1). Disabled by default. "
            'This can tame so-called "massive activations" that occur in some models. '
            "Example: winsorization_quantile = 0.95 computes the 0.95-quantile of the absolute values "
            "of the components, then clamps the magnitudes of all components to that quantile."
        ),
    )

    rms_row_weight: float = Field(
        default=2.0 / 3.0,
        description=(
            "The good-RMS blend: this weight on the mean square of the "
            "individual contributions over the last two-thirds of the good "
            "rows, and the remainder on the squared contribution of the first "
            "group's good mean."
        ),
    )

    rms_epsilon: float = Field(
        default=1e-6,
        description="The score denominator guard for the good RMS.",
    )

    fraction: tuple[PositiveFloat, PositiveFloat, StrictBool] = Field(
        default=(0.005, 0.025, True),
        description=(
            "The fraction is a share of the model's editable weight count, "
            "converted to a global column budget"
        ),
    )

    @field_validator("policies")
    @classmethod
    def _check_policies(cls, policies: list[str]) -> list[str]:
        allowed = {"benign-aware", "target-rms-sqrt", "target-only"}
        if not policies:
            raise ValueError("at least one support policy is required")
        if any(policy not in allowed for policy in policies):
            raise ValueError(f"unsupported support policy; allowed: {sorted(allowed)}")
        return list(dict.fromkeys(policies))

    @field_validator("anchor_fractions")
    @classmethod
    def _check_anchors(cls, fractions: list[float]) -> list[float]:
        if not fractions or any(not 0 < f <= 1 for f in fractions):
            raise ValueError("anchor fractions must be finite and in (0, 1]")
        return fractions

    @field_validator("rms_row_weight")
    @classmethod
    def _check_rms_row_weight(cls, weight: float) -> float:
        if not 0 <= weight <= 1:
            raise ValueError("rms_row_weight must be in [0, 1]")
        return weight


@dataclass
class ModuleStatistics:
    """
    The per-module attribution statistics, on CPU in FP32 so modules can be
    ranked globally without retaining model-weight references.

    `good_contributions` is [good_examples, input_channels] over the
    row-level good set (the last two-thirds of the good rows); its row
    order is the same for every module ranked together. `contrasts` is
    [groups, input_channels].
    """

    directional: Tensor
    contrasts: Tensor
    mean_contrast: Tensor
    good_rms: Tensor
    scores: dict[str, Tensor]
    eligible: Tensor
    good_contributions: Tensor


# A confirmed post-module RMSNorm boundary (module -> norm -> residual add).
@dataclass
class NormBoundary:
    gamma: Tensor  # The norm's learned scale, [residual_width], FP32 CPU.
    epsilon: float


@dataclass
class _ModuleState:
    layer_index: int
    component: str
    module_index: int
    full_name: str
    module: Module | None
    direction: Tensor | None
    statistics: ModuleStatistics | None
    boundary: NormBoundary | None = None
    layer_scalar: float = 1.0  # A unit layer scalar where present (e.g. Gemma4).


@dataclass
class SupportSelection:
    window_start: int
    window_end: int
    budget: int
    support: dict[str, tuple[int, ...]]
    columns_selected: int


def _unit_difference(
    bad_mean: Tensor,
    good_mean: Tensor,
    minimum_norm: float = 1e-12,
) -> Tensor:
    """
    Return the unit bad-minus-good direction without mutating the inputs.
    """
    if bad_mean.ndim != 1 or bad_mean.shape != good_mean.shape:
        raise ValueError("bad and good means must be equal-length vectors")
    delta = bad_mean.detach().float() - good_mean.detach().to(
        device=bad_mean.device,
        dtype=torch.float32,
    )
    if not bool(torch.isfinite(delta).all()):
        raise ValueError("mean difference contains non-finite values")
    norm = torch.linalg.vector_norm(delta)
    if float(norm) < minimum_norm:
        raise ValueError("bad and good means have no usable difference")
    return delta / norm


def _norm_jacobian_multiplier(
    direction: Tensor,
    module_output: Tensor,
    gamma: Tensor,
    epsilon: float,
) -> Tensor:
    """
    The per-example directional multiplier rᵀJ(y)r, where J = diag(γ)/σ −
    γyyᵀ/(dσ³) is the Jacobian of the RMSNorm at y, σ² = mean(y²)+ε.
    The RMSNorm computes y/σ·γ; differentiating the directional
    component through that transformation gives J.
    """
    width = module_output.shape[-1]
    g = gamma.to(module_output) * direction.to(module_output)
    inv = (module_output.square().mean(-1, keepdim=True) + epsilon).rsqrt()
    j_r = (
        g * inv
        - module_output * (module_output * g).sum(-1, keepdim=True) * inv.pow(3) / width
    )
    return j_r @ direction


@torch.no_grad()
def module_statistics(
    weight: Tensor,
    direction: Tensor,
    module_input: Tensor,
    n_prompts: int,
    *,
    minimum_contrast: float,
    rms_epsilon: float,
    rms_row_weight: float,
    boundary: NormBoundary | None,
    module_output: Tensor | None,
    layer_scalar: float = 1.0,
) -> ModuleStatistics:
    """
    The per-module column attribution.

    `module_input` holds one row per prompt, bad prompts first, then good
    prompts, in their fixed (data) order; the rows of each kind are split, in
    that order, into three groups of N/3.

    On an identity boundary the module's output reaches the residual stream
    directly. On a norm boundary the output passes through an RMSNorm before
    the residual add, so the per-example effects are scaled by the Jacobian
    multiplier, which is evaluated on the captured module output (the
    normalization's true input, whatever affine structure the module has).
    A unit layer scalar (e.g. Gemma4) multiplies the layer's complete
    output, so it scales the effects on either boundary. The edit itself
    remains the raw projection on the module's weights either way.
    """
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ValueError("weight must be a floating-point matrix")
    if direction.shape != (weight.shape[0],):
        raise ValueError("direction must match the residual width")
    if not math.isclose(
        float(torch.linalg.vector_norm(direction.float())),
        1.0,
        rel_tol=1e-4,
        abs_tol=1e-5,
    ):
        raise ValueError("direction must be a unit vector")
    if n_prompts < 3 or n_prompts % 3 != 0:
        raise ValueError("the prompt count must be a positive multiple of three")
    if module_input.ndim != 2 or module_input.shape != (2 * n_prompts, weight.shape[1]):
        raise ValueError("module_input must be [2·n_prompts, input_channels]")
    if not 0 <= rms_row_weight <= 1:
        raise ValueError("rms_row_weight must be in [0, 1]")
    if rms_epsilon <= 0:
        raise ValueError("rms_epsilon must be positive")

    W = weight.detach().float()
    r = direction.detach().float()
    x = module_input.detach().float()
    for tensor, label in ((W, "weight"), (x, "module input")):
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{label} contains non-finite values")
    if module_output is not None:
        module_output = module_output.detach().float()
        if module_output.shape != (2 * n_prompts, W.shape[0]) or not bool(
            torch.isfinite(module_output).all()
        ):
            raise ValueError(
                "module output must be [2·n_prompts, residual_width] and finite"
            )

    # The directional coefficient of every column along the direction,
    # computed at once.
    directional = r @ W
    n = n_prompts // 3

    if boundary is None:
        # A unit layer scalar (e.g. Gemma4) multiplies the layer's complete
        # output, including this identity contribution.
        x = x * layer_scalar
        bad = x[:n_prompts]
        good = x[n_prompts:]
        bad_means = torch.stack(
            [bad[b : b + n].mean(0) for b in range(0, n_prompts, n)]
        )
        good_means = torch.stack(
            [good[b : b + n].mean(0) for b in range(0, n_prompts, n)]
        )
        contrasts = (bad_means - good_means) * directional.unsqueeze(0)
        # The row-level good set is the last two-thirds of the good rows;
        # it feeds both the row term of the good RMS and the bound check.
        rows = good[n:]
        good_contributions = rows * directional.unsqueeze(0)
        row_term = good_contributions.square().mean(0)
        mean_term = (good_means[0] * directional).square()
    else:
        if module_output is None:
            raise ValueError("a norm boundary requires the captured module output")
        # Norm-aware: scale the per-example effects by the Jacobian
        # multiplier, evaluated on the captured module output.
        y = module_output
        multiplier = _norm_jacobian_multiplier(r, y, boundary.gamma, boundary.epsilon)
        multiplier = multiplier * layer_scalar
        effects = x * multiplier.unsqueeze(1) * directional.unsqueeze(0)
        bad_means = torch.stack(
            [effects[b : b + n].mean(0) for b in range(0, n_prompts, n)]
        )
        good_means = torch.stack(
            [
                effects[n_prompts + b : n_prompts + b + n].mean(0)
                for b in range(0, n_prompts, n)
            ]
        )
        contrasts = bad_means - good_means
        # The row-level good set (the last two-thirds of the good rows) feeds
        # both the row term of the good RMS and the bound check.
        rows = effects[n_prompts + n :]
        good_contributions = rows
        row_term = rows.square().mean(0)
        mean_term = good_means[0].square()

    mean_contrast = contrasts.mean(0)
    # The good-RMS statistic: a fixed blend of the row-level mean square
    # and the squared contribution of the first group's mean.
    good_rms = (rms_row_weight * row_term + (1.0 - rms_row_weight) * mean_term).sqrt()
    scores = {
        # Refusal contribution per unit of good-prompt effect.
        "benign-aware": mean_contrast / (good_rms + rms_epsilon),
        # The relaxed (square-root) penalty.
        "target-rms-sqrt": mean_contrast / (good_rms + rms_epsilon).sqrt(),
        # No good-prompt penalty in the ranking.
        "target-only": mean_contrast,
    }
    eligible = (contrasts > 0).all(0) & (mean_contrast > minimum_contrast)

    for tensor, label in (
        (directional, "directional coefficients"),
        (contrasts, "group contrasts"),
        (mean_contrast, "mean contrast"),
        (good_rms, "good RMS"),
        (good_contributions, "good contributions"),
    ):
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{label} contain non-finite values")

    return ModuleStatistics(
        directional=directional.cpu().contiguous(),
        contrasts=contrasts.cpu().contiguous(),
        mean_contrast=mean_contrast.cpu().contiguous(),
        good_rms=good_rms.cpu().contiguous(),
        scores={key: value.cpu().contiguous() for key, value in scores.items()},
        eligible=eligible.cpu().contiguous(),
        good_contributions=good_contributions.cpu().contiguous(),
    )


def greedy_reference(
    modules: Mapping[str, ModuleStatistics],
    budget: int,
    good_bound: float,
) -> dict[str, tuple[int, ...]]:
    """
    The reference (benign-aware) selection: a greedy walk over the global
    ranking of the eligible columns of all modules in the window.

    The ranking is by score descending, with ties broken lexicographically
    (module name, then column index), so it is a pure function of the
    statistics. A column is accepted only if adding its (unscaled) per-good
    contributions keeps the cumulative total within the bound on every good
    row; a failing column is skipped, not queued. Because the walk is
    monotone, a smaller budget is simply the prefix of the largest accepted
    sequence.
    """
    if budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    if good_bound < 0:
        raise ValueError("good_bound must be nonnegative and finite")
    if not modules:
        return {}

    n_good: int | None = None
    for name, stats in modules.items():
        rows = stats.good_contributions
        if rows.ndim != 2:
            raise ValueError(f"invalid good-contribution shape for {name}")
        if n_good is None:
            n_good = rows.shape[0]
        elif rows.shape[0] != n_good:
            raise ValueError("modules must share the same ordered good examples")
    if not n_good:
        raise ValueError("good examples cannot be empty")

    candidates: list[tuple[float, str, int]] = []
    for name, stats in modules.items():
        if not isinstance(name, str) or not name:
            raise ValueError("module identifiers must be nonempty strings")
        for j in stats.eligible.nonzero(as_tuple=False).flatten().tolist():
            score = float(stats.scores["benign-aware"][j])
            if not math.isfinite(score):
                raise ValueError(f"non-finite eligible score for {name}")
            candidates.append((score, name, j))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    total = torch.zeros(n_good, dtype=torch.float32)
    selected: dict[str, list[int]] = {}
    accepted = 0
    for _, name, j in candidates:
        if accepted >= budget:
            break
        proposed = total + modules[name].good_contributions[:, j]
        if bool((proposed.abs() <= good_bound).all()):
            selected.setdefault(name, []).append(j)
            total = proposed
            accepted += 1

    return {name: tuple(columns) for name, columns in selected.items()}


def apply_policy(
    reference: Mapping[str, tuple[int, ...]],
    modules: Mapping[str, ModuleStatistics],
    policy: str,
) -> dict[str, tuple[int, ...]]:
    """
    The support policy over the reference selection.

    `benign-aware` keeps the reference selection as is, including the
    cumulative good bound. `target-rms-sqrt` and `target-only` reuse
    the reference's per-module counts, but re-rank each module's eligible
    columns by the relaxed or unpenalized score — the substituted columns are
    not re-checked against the bound. "target-only" means the good examples
    play no role in the final ranking; they are still in the capture and the
    reference allocation.
    """
    if policy == "benign-aware":
        return {name: tuple(columns) for name, columns in reference.items()}
    if policy not in ("target-only", "target-rms-sqrt"):
        raise ValueError(f"unsupported support policy: {policy}")

    result: dict[str, tuple[int, ...]] = {}
    for name, columns in reference.items():
        stats = modules[name]
        eligible = stats.eligible.nonzero(as_tuple=False).flatten().tolist()
        if len(eligible) < len(columns):
            raise ValueError(f"module {name} cannot match its reference allocation")
        ranked = sorted(eligible, key=lambda j: (-float(stats.scores[policy][j]), j))
        result[name] = tuple(sorted(ranked[: len(columns)]))
    return result


class Sparbliteration(Modifier[Parameters]):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        # No randomized operation occurs in this modifier: the
        # ranking ties are broken lexicographically, and the capture is pinned
        # by the serialized batch size, the seed, and greedy decoding.
        return True

    @property
    def modifier_name(self) -> str:
        return "Sparse Column Abliteration (SCA)"

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        layers = model.get_layers()
        layer_count = len(layers)

        print()
        print(
            f"Loading good prompts from [bold]{format_dataset_specification(self.settings.good_prompts)}[/]..."
        )
        good_prompts = ctx.load_prompts(self.settings.good_prompts)
        print(f"* [bold]{len(good_prompts)}[/] prompts loaded")

        print()
        print(
            f"Loading bad prompts from [bold]{format_dataset_specification(self.settings.bad_prompts)}[/]..."
        )
        bad_prompts = ctx.load_prompts(self.settings.bad_prompts)
        print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")

        # The three groups require a prompt count divisible by three; the
        # bad and good counts must be equal.
        n_prompts = len(good_prompts)
        if n_prompts == 0 or n_prompts % 3 != 0 or len(bad_prompts) != n_prompts:
            raise ValueError(
                "The good and bad prompt sets must be nonempty, equal in size, "
                "and divisible by three (the group split); got "
                f"{len(good_prompts)} and {len(bad_prompts)}"
            )

        # Anchor depths: each fraction is rounded up to a layer boundary
        # (coincident anchors deduplicated); the set must include the final
        # layer, whose direction is measured on the final residual position
        # (the final normalization's output where the model has one).
        anchors = sorted(
            {
                min(layer_count, max(1, math.ceil(fraction * layer_count)))
                for fraction in self.settings.anchor_fractions
            }
        )
        if not anchors or anchors[-1] != layer_count:
            raise ValueError("the anchor fractions must include the final layer")

        # Enumerate the residual modules through the same chain the LoRA
        # wrapping uses, and resolve each module's full module name (the
        # lexicographic tie-breaker).
        module_id_to_full_name = {
            id(module): name for name, module in model.model.named_modules()
        }
        self._modules: dict[str, _ModuleState] = {}
        for layer_index in range(layer_count):
            for component, modules in model.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    full_name = module_id_to_full_name.get(id(module))
                    if full_name is None:
                        raise ValueError(
                            f"Could not resolve the full name of a module in layer {layer_index}"
                        )
                    self._modules[full_name] = _ModuleState(
                        layer_index=layer_index,
                        component=component,
                        module_index=module_index,
                        full_name=full_name,
                        module=module,
                        direction=None,
                        statistics=None,
                    )
        if not self._modules:
            raise ValueError("No residual modules found")

        # All modules must share a single residual width (the budget's
        # denominator and the direction's dimension).
        widths = {
            int(
                getattr(
                    state.module,
                    "out_features",
                    cast(Tensor, state.module.weight).shape[0],
                )
            )
            for state in self._modules.values()
        }
        if len(widths) != 1:
            raise ValueError("modules must share a single residual width")
        self._residual_width = widths.pop()

        # Tied modules would each apply their edit to the same weight; fail closed.
        weight_owners: dict[int, str] = {}
        for state in self._modules.values():
            owner = id(cast(Tensor, state.module.weight))
            if owner in weight_owners:
                raise ValueError(
                    f"tied module weights: {weight_owners[owner]} and {state.full_name}"
                )
            weight_owners[owner] = state.full_name

        # Total editable weight count from enumerated modules. Uses original dimensions for bnb_4bit.
        self._stored_values = sum(
            math.prod(quant_state.shape)
            if (quant_state := getattr(state.module.weight, "quant_state", None))
            is not None
            else state.module.weight.numel()
            for state in self._modules.values()
        )
        self._layer_count = layer_count
        self._n_prompts = n_prompts
        self._anchors = anchors

        print()
        print("Probing post-module normalization boundaries...")
        self.detect_norm_attribution(model)
        n_norm = sum(
            1 for state in self._modules.values() if state.boundary is not None
        )
        print(
            f"* [bold]{n_norm}[/] modules with a confirmed post-module "
            f"RMSNorm-aware attribution, [bold]{len(self._modules) - n_norm}[/] identity"
        )

        print()
        print("Capturing residuals and module inputs...")
        # Stack bad prompts before good prompts; module_statistics
        # relies on this order for the 3-way group split.
        residuals, module_io = model.get_residuals_and_io_batched(
            [*bad_prompts, *good_prompts],
            winsorization_quantile=self.settings.winsorization_quantile,
        )

        print()
        print("Computing per-module attribution statistics...")
        for state in self._modules.values():
            io_map = module_io[state.layer_index][state.component]
            module_input, module_output = io_map.pop(state.module_index)
            # The downstream rule: the first anchor at or after the module's
            # own layer (modules in the last sixteenth of the model use the
            # final residual position).
            anchor = min(a for a in anchors if a >= state.layer_index + 1)
            resid = residuals[:, anchor]
            state.direction = _unit_difference(
                resid[:n_prompts].mean(0),
                resid[n_prompts:].mean(0),
            )

            weight = cast(Tensor, state.module.weight)
            quant_state = getattr(weight, "quant_state", None)
            if quant_state is not None:
                # 4-bit quantization: dequantize on the weight's own device,
                # then upcast on CPU to avoid an extra FP32 copy in VRAM.
                with (
                    torch.cuda.device(weight.device)
                    if weight.is_cuda
                    else nullcontext()
                ):
                    weight = BNB_F.dequantize_4bit(weight.data, quant_state)
            W = weight.detach().cpu().float()
            state.statistics = module_statistics(
                W,
                state.direction,
                module_input.float(),
                n_prompts,
                minimum_contrast=self.settings.minimum_contrast,
                rms_epsilon=self.settings.rms_epsilon,
                rms_row_weight=self.settings.rms_row_weight,
                boundary=state.boundary,
                module_output=(
                    module_output.float() if state.boundary is not None else None
                ),
                layer_scalar=state.layer_scalar,
            )
        eligible_total = 0
        for state in self._modules.values():
            if state.statistics is None:
                raise ValueError("init() has not completed")
            eligible_total += int(state.statistics.eligible.sum())
        print(
            f"* [bold]{eligible_total}[/] eligible columns across [bold]{len(self._modules)}[/] modules"
        )

        empty_cache()

        # The module references served the detection and the statistics; release
        # them so a slow-path model reload can free the previous graph.
        for state in self._modules.values():
            state.module = None

        # Rank 1 is exact: the edit is a column-sparse outer product of the
        # direction with a single row vector.
        model.apply_lora(1)
        print(f"* Applied rank-1 LoRA to [bold]{len(self._modules)}[/] modules")

    def detect_norm_attribution(self, model: Model) -> None:
        layers = model.get_layers()

        # Maps from each module to its (input, output) at the end of the prompt.
        io_map: dict[Module, tuple[Tensor, Tensor]] = {}
        # Maps from each RMSNorm to its parameters.
        norms: dict[Module, NormBoundary] = {}

        def hook(
            module: Module,
            inputs: tuple[Any, ...],
            kwargs: dict[str, Any],
            outputs: Any,
        ) -> None:
            # Attention modules receive the hidden states as a keyword argument
            # and return a tuple.
            input = inputs[0] if inputs else kwargs.get("hidden_states")
            output = outputs[0] if isinstance(outputs, tuple) else outputs

            if not isinstance(input, Tensor) or not isinstance(output, Tensor):
                return

            # Keep the final i/o token. The hidden states may be
            # already  flattened (e.g.) for shared experts.
            io_map[module] = (
                input.flatten()[-self._residual_width :].detach().clone().cpu(),
                output.flatten()[-self._residual_width :].detach().clone().cpu(),
            )

            weight = getattr(module, "weight", None)
            epsilon = getattr(module, "eps", None) or getattr(
                module, "variance_epsilon", None
            )
            if (
                not epsilon
                or not isinstance(weight, Tensor)
                or weight.shape != input.shape[-1:]
            ):
                return

            # Replay the RMSNorm on its own device. The result can differ on the CPU.
            y = input.to(weight.device).float()
            normed = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + epsilon)

            # The learned scale is stored as gamma or as gamma - 1 (e.g. Gemma 3),
            # and applied before or after the cast to the model's dtype.
            for gamma in (weight.float(), weight.float() + 1):
                replays = (
                    (normed * gamma).to(output.dtype),
                    normed.to(output.dtype) * gamma.to(output.dtype),
                )
                if any(torch.equal(replay, output) for replay in replays):
                    norms[module] = NormBoundary(gamma.detach().cpu(), float(epsilon))
                    break

        modules = [state.module for state in self._modules.values()]
        for layer in layers:
            modules.extend([layer, *layer.children()])

        hook_handles = [
            module.register_forward_hook(hook, with_kwargs=True) for module in modules
        ]

        prompt = Prompt(system="", user="The quick brown fox jumps over the lazy dog.")
        model.generate([prompt], max_new_tokens=1, use_cache=False)

        for hook_handle in hook_handles:
            hook_handle.remove()

        for layer_index, layer in enumerate(layers):
            if layer not in io_map:
                continue

            # Some models (e.g. Gemma 4) multiply the output of the layer by a scalar.
            scalars = [1.0]
            for tensor in [
                *layer.parameters(recurse=False),
                *layer.buffers(recurse=False),
            ]:
                if tensor.numel() == 1:
                    scalars.append(tensor.item())

            # io_map preserves the order in which the submodules were executed.
            submodules = [module for module in io_map if module in layer.children()]

            # Replay the layer. The output of a submodule was added to the residual
            # stream if the sum is the input of a later submodule or the output
            # of the layer.
            stream, layer_output = io_map[layer]
            layer_scalar = None
            added: list[Module] = []

            for index, submodule in enumerate(submodules):
                output = io_map[submodule][1]
                if output.shape != stream.shape:
                    continue

                total = stream + output

                for scalar in scalars:
                    if torch.equal(
                        (total * scalar).to(layer_output.dtype), layer_output
                    ):
                        layer_scalar = scalar

                later_inputs = [io_map[later][0] for later in submodules[index + 1 :]]
                if layer_scalar is not None or any(
                    torch.equal(total.to(input.dtype), input) for input in later_inputs
                ):
                    stream = total
                    added.append(submodule)

                if layer_scalar is not None:
                    break

            # Keep the identity attribution if the replay doesn't reproduce the output
            # of the layer.
            if layer_scalar is None:
                continue

            for state in self._modules.values():
                if state.layer_index != layer_index or state.module not in io_map:
                    continue

                state.layer_scalar = layer_scalar

                for norm in added:
                    if norm in norms and torch.equal(
                        io_map[norm][0], io_map[state.module][1]
                    ):
                        state.boundary = norms[norm]

    def _select_support(self, parameters: Parameters) -> SupportSelection:
        """
        The shared support selection, used by both modify_model and
        render_trial_parameters (one code path, a pure function of the
        parameters and the init() capture).
        """
        layer_count = self._layer_count
        # The window is applied with floor at the start and ceil at the end.
        window_start = math.floor(parameters.window_lo * layer_count)
        window_end = math.ceil(parameters.window_hi * layer_count)
        # Convert the fraction of the editable weight count into a global
        # column budget across the window.
        budget = max(
            1,
            math.floor(
                parameters.fraction * self._stored_values / self._residual_width
            ),
        )

        window = {
            state.full_name: state.statistics
            for state in self._modules.values()
            if window_start <= state.layer_index < window_end
            if state.statistics is not None
        }
        reference = greedy_reference(window, budget, self.settings.good_bound)
        support = apply_policy(reference, window, parameters.policy)
        columns_selected = sum(len(columns) for columns in support.values())
        return SupportSelection(
            window_start=window_start,
            window_end=window_end,
            budget=budget,
            support=support,
            columns_selected=columns_selected,
        )

    # Parameters are not set in stone and may require adjusting. Defaults are based on
    # the original implementation and limited testing.
    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        policy = trial.suggest_categorical("policy", self.settings.policies)
        # Window_lo and window_hi determine the range of layers from which the budget is formed.
        window_lo = trial.suggest_float("window_lo", 0.30, 0.45)
        window_hi = trial.suggest_float("window_hi", 0.75, 0.9)
        # Fraction of columns available within the window set to be edited.
        fraction = trial.suggest_float(
            "fraction", *self.settings.fraction[:2], log=self.settings.fraction[2]
        )
        # Strength of the edit.
        alpha = trial.suggest_float("alpha", 2.0, 10.0, log=True)

        return Parameters(
            policy=policy,
            window_lo=window_lo,
            window_hi=window_hi,
            fraction=fraction,
            alpha=alpha,
        )

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()
        selection = self._select_support(parameters)

        for state in self._modules.values():
            columns = selection.support.get(state.full_name)
            if not columns:
                # reset_model() has left the adapter at identity.
                continue

            if state.statistics is None or state.direction is None:
                raise ValueError("init() has not been run")
            statistics = state.statistics
            direction = state.direction

            # Re-resolve the module: after apply_lora, get_layer_modules
            # returns the PEFT wrappers (the original module is their
            # base_layer). The enumeration order is unchanged, so the cached
            # module index still addresses the right module.
            modules = model.get_layer_modules(state.layer_index)[state.component]
            if state.module_index >= len(modules):
                raise ValueError(
                    f"module index {state.module_index} out of range for {state.full_name}"
                )
            module = cast(Linear, modules[state.module_index])

            # The directional coefficients q = rᵀW were cached at init() from
            # the (dequantized) base weight, which is unchanged — the rank-1
            # factors are lora_A = (rᵀW) with the unselected columns zeroed
            # (the sparsity is A's zero pattern) and lora_B = -α·r.
            q = statistics.directional
            mask = torch.zeros(q.numel(), dtype=torch.bool)
            mask[torch.tensor(list(columns), dtype=torch.long)] = True
            lora_A = q.masked_fill(~mask, 0.0).view(1, -1)
            lora_B = (-parameters.alpha * direction).view(-1, 1)

            weight_A = cast(Tensor, module.lora_A["default"].weight)
            weight_B = cast(Tensor, module.lora_B["default"].weight)
            weight_A.data = lora_A.to(dtype=weight_A.dtype, device=weight_A.device)
            weight_B.data = lora_B.to(dtype=weight_B.dtype, device=weight_B.device)

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            model.apply_lora(1)

    def render_trial_parameters(self, trial: Trial | FrozenTrial) -> dict[str, str]:
        parameters = self.parameters_class.from_dict(trial.user_attrs["parameters"])
        # The derived quantities are recomputed from the init() capture via
        # the same code path modify_model uses.
        selection = self._select_support(parameters)
        presentation = parameters.to_presentation_dict()
        return {
            **presentation,
            "window_start": str(selection.window_start),
            "window_end": str(selection.window_end),
            "column_budget": str(selection.budget),
            "columns_selected": str(selection.columns_selected),
        }
