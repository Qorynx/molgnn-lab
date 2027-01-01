"""The three Hu-style GIN finetuners use the same observed-label objective."""

from collections.abc import Mapping

from torch import Tensor
from torch.nn import functional as F

from ..objectives import LossTerm, ObjectiveDefinition, ObjectiveResult
from ..tasks import TaskAdapter, validate_binary_targets
from .base import ModelTrainingOutput


class ObservedBinaryLoss:
    name = "gin_observed_double_bce_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "fit_scope": "none",
            "reduction": "mean_over_observed_labels",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        valid = validate_binary_targets(output.prediction, targets, mask)
        if not valid.any():
            return None
        loss = F.binary_cross_entropy_with_logits(
            output.prediction[valid].double(), targets[valid].double(), reduction="sum"
        )
        return ObjectiveResult({"bce": LossTerm(loss, int(valid.sum()))})


def _objective(_support: Mapping[str, object]) -> ObservedBinaryLoss:
    return ObservedBinaryLoss()


OBSERVED_BCE = ObjectiveDefinition(ObservedBinaryLoss.name, _objective)
BINARY_TASK = {
    "binary_classification": {"loss": "bce_with_logits", "target_scaling": False}
}


def adam_finetuning(batch_size: int) -> dict[str, object]:
    return {
        "optimizer": "adam",
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "batch_size": batch_size,
        "epochs": 100,
        "patience": None,
        "scheduler": "none",
    }
