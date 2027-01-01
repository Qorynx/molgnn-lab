"""Supervised HiGNN with BRICS, feature attention and the source prediction heads."""

from collections.abc import Mapping

from torch import Tensor
from torch_geometric.data import Batch

from ...method_profiles import MethodProfile
from ...objectives import LossTerm, ObjectiveDefinition, ObjectiveResult
from ...tasks import (
    RegressionTaskAdapter,
    TaskAdapter,
    transform_targets,
    validate_task_batch,
)
from ..base import ModelTrainingOutput
from ..weighted_task_ce import WeightedTaskCrossEntropy
from .model import HiGNN

_FILES = {
    "source/model.py": "1262a4987a6c22996491efd893609e03840e6232895c2507ed7d101321af6fe6",
    "source/config.py": "3e4de75761236c00fc5a78e7d83cbd539095c86a9969fe03fc93a2f9d0ac1bc8",
    "source/dataset.py": "a3cd3087446d272f84ed663f4b4347e2b664e9eddfef9f834532bc6cc40d8bb5",
    "source/loss.py": "65783c4985ab4510c24c8fd5c972d49eac42eefa1b8e589a60991faa02e18d1b",
    "source/utils.py": "773ec1a3a4932ac741eb94eee32c0df9d1c55b4e0148d1b771abe06d3ad66b56",
    "source/train.py": "b1c70f8dd15c5e880607630e6003f3313892fdf84b849e38d5a33a2fc7b7b9a7",
}


class SourceHiGNN(HiGNN):
    required_batch_fields = (
        "hignn_x",
        "hignn_edge_index",
        "hignn_edge_attr",
        "brics_edge_index",
        "brics_edge_attr",
        "atom_to_fragment",
        "batch",
    )

    def __init__(
        self,
        num_targets: int,
        hidden_dim: int,
        num_layers: int,
        num_slices: int,
        dropout: float,
        feature_reduction: int,
        classification: bool,
    ) -> None:
        super().__init__(
            46,
            10,
            hidden_dim,
            num_layers,
            num_slices,
            dropout,
            feature_reduction,
            num_targets * (2 if classification else 1),
        )
        self.classification = classification

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        output = super().forward(batch)
        if not self.classification:
            return ModelTrainingOutput(output)
        logits = output.reshape(output.size(0), -1, 2)
        return ModelTrainingOutput(
            logits[:, :, 1] - logits[:, :, 0], components={"class_logits": logits}
        )

    def forward(self, batch: Batch) -> Tensor:
        return self.forward_training(batch).prediction


class HiGNNClassification(WeightedTaskCrossEntropy):
    objective_id = "hignn_weighted_task_ce_train_v1"


class HiGNNRegression:
    objective_id = "hignn_sum_task_mse_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.objective_id,
            "fit_scope": "none",
            "reduction": "sum_task_masked_mse",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        if not isinstance(adapter, RegressionTaskAdapter):
            raise ValueError("HiGNN regression requires a regression adapter")
        mask = validate_task_batch(output.prediction, targets, mask)
        if not mask.any():
            return None
        if adapter.scaler is not None:
            targets = transform_targets(targets, adapter.scaler, mask)
        terms = {}
        for index in range(targets.size(1)):
            valid = mask[:, index]
            if valid.any():
                error = output.prediction[valid, index] - targets[valid, index]
                terms[str(index)] = LossTerm(error.square().sum(), int(valid.sum()))
        return ObjectiveResult(terms)


def _regression(_support: Mapping[str, object]) -> HiGNNRegression:
    return HiGNNRegression()


def _profile(classification: bool) -> MethodProfile:
    task = "binary_classification" if classification else "regression"
    objective = (
        ObjectiveDefinition(HiGNNClassification.objective_id, HiGNNClassification.fit)
        if classification
        else ObjectiveDefinition(HiGNNRegression.objective_id, _regression)
    )
    return MethodProfile(
        name=f"hignn_brics_{task}_v1",
        factory=SourceHiGNN,
        parameters={
            "hidden_dim": 64,
            "num_layers": 3,
            "num_slices": 2,
            "dropout": 0.2,
            "feature_reduction": 4,
            "classification": classification,
        },
        fixed_parameters=("classification",),
        training={
            "optimizer": "adam",
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "epochs": 100,
            "batch_size": 64,
            "patience": None,
            "scheduler": "plateau",
            "scheduler_parameters": {"factor": 0.7, "patience": 10, "min_lr": 1.0e-5},
        },
        tasks={
            task: {
                "loss": "bce_with_logits" if classification else "mse",
                "target_scaling": False,
            }
        },
        objective=objective,
        graph_transform="hignn_46_10",
        required_fields=SourceHiGNN.required_batch_fields,
        representation="hignn_46_10_brics",
        source="hignn-main/source/config.py defaults, BRICS=True F_ATT=True CL_LOSS=False",
        source_files=_FILES,
        protocol_adaptations=(
            "plateau_uses_shared_validation_loss",
            "shared_validation_selection",
            "train_only_class_weights_and_log_odds_evaluation"
            if classification
            else "mask_missing_targets",
        ),
    )


HIGNN_PROFILES = (_profile(False), _profile(True))
