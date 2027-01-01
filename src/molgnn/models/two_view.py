"""Source supervision of both views and masked disagreement regularization."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from ..objectives import LossTerm, ObjectiveError, ObjectiveResult
from ..tasks import (
    BinaryClassificationTaskAdapter,
    RegressionTaskAdapter,
    TaskAdapter,
    transform_targets,
    validate_binary_targets,
    validate_task_batch,
)
from .base import ModelTrainingOutput


class TwoViewObjective:
    def __init__(self, identifier: str):
        self.identifier = identifier

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.identifier,
            "reduction": "sum_two_mean_observed_label_losses_plus_masked_logit_mse",
            "fit_scope": "none",
            "dist_coff": 0.1,
            "regression_loss": "mse_in_shared_train_scaled_target_space",
            "classification_loss": "bce_with_logits_per_head",
            "classification_prediction": "mean_head_probability_as_log_odds",
            "optimization_reduction": "sum_label_losses_then_mask_sum_divide_count",
            "protocol_adaptations": [
                "shared_validation_checkpoint_selection",
                "shared_evaluation_loss_on_ensemble_prediction",
                "skip_batches_with_no_observed_labels",
            ],
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        heads = tuple(output.components.get(name) for name in ("view_0", "view_1"))
        if any(
            not isinstance(head, Tensor) or head.shape != targets.shape
            for head in heads
        ):
            raise ObjectiveError(
                "Two-view supervision requires both prediction heads [B, T]"
            )
        mask = validate_task_batch(heads[0], targets, mask)
        if not mask.any():
            return None
        targets = torch.where(mask, targets, 0.0)
        if isinstance(adapter, RegressionTaskAdapter):
            if adapter.scaler is not None:
                targets = transform_targets(targets, adapter.scaler, mask)
            loss_function = F.mse_loss
        elif isinstance(adapter, BinaryClassificationTaskAdapter):
            validate_binary_targets(heads[0], targets, mask)
            loss_function = F.binary_cross_entropy_with_logits
        else:
            raise ObjectiveError(
                "Two-view supervision requires regression or binary classification"
            )
        losses = [loss_function(head, targets, reduction="none") for head in heads]
        disagreement = F.mse_loss(heads[0], heads[1], reduction="none")
        count = int(mask.sum())
        terms = {
            f"view_{index}": LossTerm((loss * mask).sum(), count)
            for index, loss in enumerate(losses)
        }
        terms["disagreement"] = LossTerm((disagreement * mask).sum(), count, 0.1)
        joint_loss = ((losses[0] + losses[1] + 0.1 * disagreement) * mask).sum() / count
        return ObjectiveResult(terms, optimization_loss=joint_loss)


def mean_prediction(heads: tuple[Tensor, Tensor], *, classification: bool) -> Tensor:
    stacked = torch.stack(heads)
    if classification:
        return torch.logsumexp(F.logsigmoid(stacked), dim=0) - torch.logsumexp(
            F.logsigmoid(-stacked), dim=0
        )
    return stacked.mean(0)
