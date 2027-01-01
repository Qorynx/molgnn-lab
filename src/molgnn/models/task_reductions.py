"""Task reductions used by source finetuning objectives."""

from torch import Tensor

from ..objectives import LossTerm, ObjectiveResult
from ..tasks import (
    RegressionTaskAdapter,
    TaskAdapter,
    transform_targets,
    validate_task_batch,
)
from .base import ModelTrainingOutput


class SumPerMolecule:
    name = "himol_sum_per_molecule_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "fit_scope": "none",
            "reduction": "sum_over_tasks_mean_over_batch",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        if not isinstance(adapter, RegressionTaskAdapter):
            raise ValueError(
                "Sum-per-molecule regression requires a regression adapter"
            )
        prediction = output.prediction
        valid = validate_task_batch(prediction, targets, mask)
        if not valid.any():
            return None
        if adapter.scaler is not None:
            targets = transform_targets(targets, adapter.scaler, valid)
        residual = prediction[valid].double() - targets[valid].double()
        errors = residual.abs() if adapter.loss_name == "mae" else residual.square()
        return ObjectiveResult(
            {adapter.loss_name: LossTerm(errors.sum(), len(targets))}
        )
