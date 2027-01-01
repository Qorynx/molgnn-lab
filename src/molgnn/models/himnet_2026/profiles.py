"""Batch-coupled source profiles, for evaluation with a fixed companion order."""

from collections.abc import Mapping
from itertools import combinations

import torch
from torch import Tensor
from torch.nn import functional as F

from ...method_profiles import MethodProfile
from ...objectives import LossTerm, ObjectiveDefinition, ObjectiveResult
from ...tasks import RegressionTaskAdapter, TaskAdapter
from ..base import ModelTrainingOutput
from ..gin_finetuning import BINARY_TASK, ObservedBinaryLoss
from ..task_reductions import SumPerMolecule
from .source import SourceHimNet

_FILES = {
    "model/HimNet.py": "d6cf2ebf9198825b2f8b46fba9ac8c6eef5d71cc2d45fef7f7b2f4099e5b7773",
    "model/module/ExplainableCrossAttention.py": "2e9786a01bf26f8cfdf7d5eb394bc93c8f3e9b17c9850139b65a102f1e6d3070",
    "model/module/HGNNEncoder.py": "eb512d2d2ee6500155de1325688d4ec68b1e49bc31ef1624e0f7f10e75c14e76",
    "model/module/EnhancedFusionModule.py": "d9fd89b8d9300aca42eaf5e7079d9df6f5fcc467a0ab329c26e0c0cab29defaf",
    "dataset/featurization.py": "175d45d2b65c687eb61a6e69199f200d146c09aa284f310bdc87dcc3b1570695",
    "dataset/loader.py": "d2891f75122894cd9c34ef8bca501e37ae3eac147fef2c128b52ed8456ab064c",
    "train.py": "9db05596e035dedc4fb8af45628886a9338b363ac20dbfabe111092e859bc4b7",
    "main.py": "313325d7173f99bc65f1dcf45600819b6a05cf6e96767a73a2c7f5315d712923",
    "model/module/ExplainableCrossAttentionEncoder.py": "8bcb7e0ba82d4f57c951fbb2c8a1cf43c67e691a0a59806150ec0c211a1c2699",
    "model/module/CommonFeatureExtractor.py": "7a870ef1a3ed9ed13965595bebb13b413964b55d035af19806b9ebba9f56167f",
    "model/module/MultiHeadAttentionFusion.py": "19a8a11f9ddf17a403972b22057cacf704010f539a2484712a0190f91ee51334",
}


def _symmetric_loss(first: Tensor, second: Tensor, temperature: float = 0.1) -> Tensor:
    similarity = (first @ second.t()) / temperature
    labels = torch.arange(len(first), device=first.device)
    return (
        F.cross_entropy(similarity, labels) + F.cross_entropy(similarity.t(), labels)
    ) / 2


def contrastive_loss(components: Mapping[str, Tensor]) -> Tensor:
    joint = _symmetric_loss(components["graph"], components["fingerprint"])
    pairs = combinations(components["views"].unbind(dim=1), 2)
    between_views = torch.stack(
        [_symmetric_loss(left, right) for left, right in pairs]
    ).mean()
    return joint + 0.5 * between_views


class HimNetObjective:
    name = "himnet_contrastive_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "fit_scope": "none",
            "temperature": 0.1,
            "view_weight": 0.5,
            "contrastive_weight": 0.2,
            "reduction": "task_plus_mean_symmetric_view_ce",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        task = (
            SumPerMolecule()
            if isinstance(adapter, RegressionTaskAdapter)
            else ObservedBinaryLoss()
        )
        result = task(output, targets, mask, adapter)
        if result is None:
            return None
        auxiliary = contrastive_loss(output.components)
        return ObjectiveResult(
            {
                **result.terms,
                "contrastive": LossTerm(
                    auxiliary * len(targets), len(targets), coefficient=0.2
                ),
            }
        )


def _objective(_support: Mapping[str, object]) -> HimNetObjective:
    return HimNetObjective()


def _profile(classification: bool) -> MethodProfile:
    task = "classification" if classification else "regression"
    return MethodProfile(
        name=f"himnet_coupled_{task}_v1",
        factory=SourceHimNet,
        parameters={"hidden_dim": 512, "depth": 7},
        training={
            "optimizer": "adam",
            "learning_rate": 0.0001,
            "weight_decay": 0.0,
            "batch_size": 64,
            "epochs": 100,
            "scheduler": "none",
            "patience": None,
            "max_grad_norm": 1.0 if classification else None,
        },
        source="HimNet/main.py, train.py and dataset/loader.py HiMolGraph",
        source_files=_FILES,
        representation="himnet_89_98_padded",
        graph_transform="himnet_native",
        required_fields=SourceHimNet.required_batch_fields,
        tasks=BINARY_TASK
        if classification
        else {"regression": {"loss": "mse", "target_scaling": False}},
        objective=ObjectiveDefinition(HimNetObjective.name, _objective),
        batch_dependent=True,
        protocol_adaptations=(
            "shared_split_and_order_including_final_batch",
            "singleton_prediction_batchnorm_uses_running_statistics",
            "masked_missing_labels",
        ),
    )


HIMNET_PROFILES = (_profile(True), _profile(False))
