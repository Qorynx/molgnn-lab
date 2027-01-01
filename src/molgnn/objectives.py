"""Method-owned optimization losses and their auditable reductions."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .models.base import ModelTrainingOutput
    from .tasks import TaskAdapter


class ObjectiveError(ValueError):
    """A method objective cannot be fitted or evaluated on this input."""


@dataclass(frozen=True)
class LossTerm:
    numerator: Tensor
    denominator: float
    coefficient: float = 1.0

    def __post_init__(self) -> None:
        if self.numerator.ndim != 0:
            raise ObjectiveError("Loss numerators must be scalar tensors")
        if not math.isfinite(self.denominator) or self.denominator <= 0:
            raise ObjectiveError("Loss denominators must be finite and positive")
        if not math.isfinite(self.coefficient):
            raise ObjectiveError("Loss coefficients must be finite")

    @property
    def loss(self) -> Tensor:
        return self.numerator / self.denominator * self.coefficient


@dataclass(frozen=True)
class ObjectiveResult:
    terms: Mapping[str, LossTerm]
    optimization_loss: Tensor | None = None

    def __post_init__(self) -> None:
        if self.optimization_loss is not None and self.optimization_loss.ndim != 0:
            raise ObjectiveError("The source optimization loss must be a scalar")

    @property
    def loss(self) -> Tensor:
        if not self.terms:
            raise ObjectiveError("An objective result must contain a loss term")
        if self.optimization_loss is not None:
            return self.optimization_loss
        return torch.stack([term.loss for term in self.terms.values()]).sum()


class TrainingObjective(Protocol):
    def metadata(self) -> dict[str, object]: ...

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None: ...


class MeanTaskObjective:
    """Preserve the shared legacy mean over supervised prediction heads."""

    def metadata(self) -> dict[str, object]:
        return {
            "id": "legacy_mean_task_loss_v1",
            "reduction": "mean_head_mean_observed_label",
            "fit_scope": "none",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        losses = [
            adapter.loss(prediction, targets, mask)
            for prediction in (output.prediction, *output.auxiliary_predictions)
        ]
        available = [loss for loss in losses if loss is not None]
        if not available:
            return None
        count = int(mask.sum())
        return ObjectiveResult(
            {
                f"head_{index}": LossTerm(loss * count, count, 1 / len(available))
                for index, loss in enumerate(available)
            }
        )


@dataclass(frozen=True)
class ObjectiveDefinition:
    name: str
    fit: Callable[[Mapping[str, object]], TrainingObjective]


def _legacy_objective(_support: Mapping[str, object]) -> TrainingObjective:
    return MeanTaskObjective()


LEGACY_OBJECTIVE = ObjectiveDefinition("legacy_mean_task_loss_v1", _legacy_objective)


@dataclass(frozen=True)
class MaskedBatchMean:
    """Zero-weight missing entries while retaining the full batch denominator."""

    name: str

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "reduction": "sum_observed_divide_by_all_entries",
            "fit_scope": "none",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        mean = adapter.loss(output.prediction, targets, mask)
        if mean is None:
            return None
        return ObjectiveResult(
            {"property": LossTerm(mean * mask.sum(), targets.numel())}
        )


def masked_batch_mean(name: str) -> ObjectiveDefinition:
    return ObjectiveDefinition(name, lambda _: MaskedBatchMean(name))


@dataclass
class ObjectiveAccumulator:
    """Aggregate each term by its own denominator across an epoch."""

    totals: dict[str, dict[str, float]] = field(default_factory=dict)

    def add(self, result: ObjectiveResult) -> None:
        for name, term in result.terms.items():
            entry = self.totals.setdefault(
                name,
                {"numerator": 0.0, "denominator": 0.0, "coefficient": term.coefficient},
            )
            if entry["coefficient"] != term.coefficient:
                raise ObjectiveError(
                    f"Objective coefficient changed within epoch: {name}"
                )
            entry["numerator"] += float(term.numerator.detach())
            entry["denominator"] += term.denominator

    @property
    def loss(self) -> float:
        if not self.totals:
            return math.nan
        return sum(
            entry["numerator"] / entry["denominator"] * entry["coefficient"]
            for entry in self.totals.values()
        )
