"""Per-target weighted cross entropy with class weights fitted on training labels only."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

import torch
from torch import Tensor
from torch.nn import functional as F

from ..objectives import LossTerm, ObjectiveError, ObjectiveResult
from ..tasks import validate_binary_targets
from .base import ModelTrainingOutput

if TYPE_CHECKING:
    from ..tasks import TaskAdapter


@dataclass(frozen=True)
class WeightedTaskCrossEntropy:
    objective_id = "weighted_task_ce_train_v1"
    target_names: tuple[str, ...]
    class_counts: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if not self.target_names or len(self.target_names) != len(self.class_counts):
            raise ObjectiveError("Weighted CE requires class counts for every target")
        for name, counts in zip(self.target_names, self.class_counts, strict=True):
            if any(count <= 0 for count in counts):
                raise ObjectiveError(
                    f"Weighted CE target {name!r} needs both classes in train"
                )

    @classmethod
    def fit(cls, support: Mapping[str, object]) -> Self:
        counts = []
        for name, values in support.items():
            if not isinstance(values, Mapping):
                raise ObjectiveError(f"Missing training support for target {name!r}")
            negative = values.get("negative_train_labels")
            positive = values.get("positive_train_labels")
            if not isinstance(negative, int) or not isinstance(positive, int):
                raise ObjectiveError(
                    "Weighted CE classification requires binary training counts"
                )
            counts.append((negative, positive))
        return cls(tuple(support), tuple(counts))

    @property
    def weights(self) -> Tensor:
        return torch.tensor(
            [
                [(negative + positive) / negative, (negative + positive) / positive]
                for negative, positive in self.class_counts
            ],
            dtype=torch.float32,
        )

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.objective_id,
            "reduction": "sum_task_weighted_mean_cross_entropy",
            "fit_scope": "train",
            "target_names": list(self.target_names),
            "class_counts": [list(counts) for counts in self.class_counts],
            "class_weights": self.weights.tolist(),
            "source_fit_scope": "full_filtered_dataset_before_split",
            "protocol_adaptations": [
                "fit_class_weights_on_train_only",
                "shared_masked_bce_evaluation_on_log_odds",
                "shared_validation_checkpoint_selection",
                "skip_batches_with_no_observed_labels",
            ],
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        _adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        logits = output.components.get("class_logits")
        if not isinstance(logits, Tensor) or logits.shape != (*targets.shape, 2):
            raise ObjectiveError("Weighted CE requires paired class logits [B, T, 2]")
        if targets.ndim != 2 or targets.shape[1] != len(self.target_names):
            raise ObjectiveError(
                "Weighted CE targets do not match fitted class weights"
            )
        valid_mask = validate_binary_targets(output.prediction, targets, mask)
        if not valid_mask.any():
            return None
        weights = self.weights.to(logits)
        terms = {}
        for index, name in enumerate(self.target_names):
            observed = valid_mask[:, index]
            if not observed.any():
                continue
            labels = targets[observed, index].long()
            numerator = F.cross_entropy(
                logits[observed, index], labels, weight=weights[index], reduction="sum"
            )
            denominator = float(weights[index, labels].sum())
            terms[name] = LossTerm(numerator, denominator)
        return ObjectiveResult(terms)
