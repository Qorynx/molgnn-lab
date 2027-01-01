"""Source two-class cross entropy with the shared missing-label firewall."""

from collections.abc import Mapping

from torch import Tensor
from torch.nn import functional as F

from ...objectives import LossTerm, ObjectiveDefinition, ObjectiveError, ObjectiveResult
from ...tasks import RegressionTaskAdapter, TaskAdapter, validate_binary_targets
from ..base import ModelTrainingOutput


class MolCLRClassificationObjective:
    def metadata(self) -> dict[str, object]:
        return {
            "id": "molclr_single_target_ce_v1",
            "reduction": "mean_observed_single_target_cross_entropy",
            "fit_scope": "none",
            "protocol_adaptations": [
                "filter_unlabeled_training_rows_within_shared_partitions",
                "shared_bce_evaluation_on_log_odds",
                "shared_validation_checkpoint_selection",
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
        if targets.ndim != 2 or targets.shape[1] != 1:
            raise ObjectiveError("MolCLR source cross entropy requires one target")
        if not isinstance(logits, Tensor) or logits.shape != (*targets.shape, 2):
            raise ObjectiveError(
                "MolCLR source cross entropy requires paired class logits [B, 1, 2]"
            )
        valid = validate_binary_targets(output.prediction, targets, mask)
        if not valid.any():
            return None
        numerator = F.cross_entropy(
            logits[valid], targets[valid].long(), reduction="sum"
        )
        return ObjectiveResult({"cross_entropy": LossTerm(numerator, int(valid.sum()))})


def _classification_objective(
    support: Mapping[str, object],
) -> MolCLRClassificationObjective:
    if len(support) != 1:
        raise ObjectiveError("MolCLR source requires one independently trained target")
    return MolCLRClassificationObjective()


MOLCLR_CLASSIFICATION_OBJECTIVE = ObjectiveDefinition(
    "molclr_single_target_ce_v1", _classification_objective
)


class MolCLRRegressionObjective:
    def __init__(self, loss_name: str) -> None:
        self.loss_name = loss_name

    def metadata(self) -> dict[str, object]:
        return {
            "id": f"molclr_single_target_{self.loss_name}_v1",
            "reduction": "mean_observed_single_target",
            "loss": self.loss_name,
            "fit_scope": "none",
            "evaluation_loss": "shared_task_configuration",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        if not isinstance(adapter, RegressionTaskAdapter) or targets.shape[1] != 1:
            raise ObjectiveError(
                "MolCLR regression requires one target and a regression adapter"
            )
        source_adapter = RegressionTaskAdapter(
            scaler=adapter.scaler, loss_name=self.loss_name
        )
        loss = source_adapter.loss(output.prediction, targets, mask)
        if loss is None:
            return None
        count = int(mask.sum())
        return ObjectiveResult({self.loss_name: LossTerm(loss * count, count)})


def regression_objective(
    support: Mapping[str, object], *, loss_name: str
) -> MolCLRRegressionObjective:
    if len(support) != 1:
        raise ObjectiveError(
            "MolCLR source regression requires one independently trained target"
        )
    return MolCLRRegressionObjective(loss_name)
