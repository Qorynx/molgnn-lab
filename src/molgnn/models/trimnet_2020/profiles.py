from torch import Tensor, nn
from torch_geometric.data import Batch

from ...method_profiles import MethodProfile
from ...objectives import ObjectiveDefinition
from ..base import ModelTrainingOutput
from ..weighted_task_ce import WeightedTaskCrossEntropy
from .model import TrimNet2020

_FILES = {
    "README.md": "4c09fbb5096e3de98723da58254237ab750fd9ef91050642fff76737eb5b5b14",
    "trimnet_drug/source/model.py": "f825f4a036830963065b81c2eeac630dfd67f1040b350868c2298a0e8a19a456",
    "trimnet_drug/source/run.py": "6a25b66464277352c792e71244fa667cc792c362f7540135b3aded009112ed55",
    "trimnet_drug/source/utils.py": "63359bd943e98cacf6a696fb94815816bdac8d0d616b595826e8e9e11f1e6dd6",
    "trimnet_drug/source/dataset.py": "4e30c9b79ee59a2d3fa651b9742b46cd858a4c2eceae6b4842f44d24542d0b77",
    "trimnet_drug/source/trainer.py": "85a65835042c18145046671fc60aa31bbc813b05265547d6f27b89452062f679",
    "trimnet_quantum/src/model.py": "bd4b6cb14530346dfbd894d1552b1c037eddf1533d620d04a9255b2f0e1a466a",
    "trimnet_quantum/src/run.py": "81c33c4e438300ff2c1dbfba28ff3dfaed756e5c5dae492b70022d5fd1f3f851",
    "trimnet_quantum/src/utils.py": "508cedd50f25a8ee2cf946be32944b1fa716dbfd3da53b4a18ed7f9e80e7e13c",
    "trimnet_quantum/src/dataset.py": "daf87ad945c8703d2e80ccaecf4bd1b09cbfd2f849911a6321474f0b4506019e",
    "trimnet_quantum/src/trainer.py": "80cfbfe35c2786363a08b531ae01bd4e96abadc668bd824fb172c2b8347b9ed9",
}

_FIELDS = (
    "trimnet_x",
    "trimnet_edge_index",
    "trimnet_edge_attr",
    "trimnet_batch",
    "batch",
)


def _graph(batch: Batch) -> Batch:
    return Batch(
        x=batch.trimnet_x,
        edge_index=batch.trimnet_edge_index,
        edge_attr=batch.trimnet_edge_attr,
        batch=batch.trimnet_batch,
    )


class DrugTrimNet(TrimNet2020):
    required_batch_fields = _FIELDS

    def __init__(
        self,
        num_targets: int,
        *,
        hidden_dim: int = 32,
        depth: int = 3,
        heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__(39, 10, hidden_dim, depth, heads, 3, 2 * num_targets, dropout)

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        output = super().forward(_graph(batch))
        logits = output.reshape(output.size(0), -1, 2)
        return ModelTrainingOutput(
            logits[:, :, 1] - logits[:, :, 0], components={"class_logits": logits}
        )

    def forward(self, batch: Batch) -> Tensor:
        return self.forward_training(batch).prediction


class QuantumTrimNet(TrimNet2020):
    required_batch_fields = _FIELDS
    geometry_role = "hybrid"

    @staticmethod
    def uses_geometry(_parameters) -> bool:
        return True

    def __init__(
        self, num_targets: int, *, hidden_dim: int = 32, depth: int = 3
    ) -> None:
        if num_targets != 1:
            raise ValueError("TrimNet quantum requires one model per target")
        # Quantum Block instantiates MultiHeadTripletAttention without forwarding heads.
        super().__init__(
            20,
            16,
            hidden_dim,
            depth,
            heads=3,
            num_timesteps=3,
            num_targets=1,
            dropout=0.0,
        )

    def _predictor(self, hidden_dim: int, num_targets: int) -> nn.Module:
        return nn.Linear(2 * hidden_dim, num_targets)

    def forward(self, batch: Batch) -> Tensor:
        return super().forward(_graph(batch))


class DrugCrossEntropy(WeightedTaskCrossEntropy):
    objective_id = "trimnet_drug_train_weighted_ce_v1"

    def metadata(self) -> dict[str, object]:
        return {
            **super().metadata(),
            "source_fit_scope": "train_for_nan_split_full_dataset_otherwise",
        }


_TRAINING = {
    "optimizer": "adam",
    "learning_rate": 0.001,
    "epochs": 200,
    "patience": None,
    "scheduler": "plateau",
}
TRIMNET_PROFILES = (
    MethodProfile(
        name="trimnet_drug_v1",
        factory=DrugTrimNet,
        parameters={"hidden_dim": 32, "depth": 3, "heads": 4, "dropout": 0.2},
        training={
            **_TRAINING,
            "weight_decay": 1e-5,
            "batch_size": 128,
            "scheduler_parameters": {"factor": 0.7, "patience": 10, "min_lr": 1e-6},
        },
        tasks={
            "binary_classification": {
                "loss": "bce_with_logits",
                "target_scaling": False,
            }
        },
        objective=ObjectiveDefinition(
            DrugCrossEntropy.objective_id, DrugCrossEntropy.fit
        ),
        source="TrimNet-master/trimnet_drug/source/run.py defaults, focalloss=False",
        source_files=_FILES,
        representation="trimnet_drug_39_10_paired_logits",
        required_fields=_FIELDS,
        graph_transform="trimnet_drug",
        protocol_adaptations=(
            "train_only_class_weights",
            "validation_plateau_on_shared_loss",
            "support_bondless_inputs",
        ),
    ),
    MethodProfile(
        name="trimnet_qm9_v1",
        factory=QuantumTrimNet,
        parameters={"hidden_dim": 32, "depth": 3},
        training={
            **_TRAINING,
            "weight_decay": 0.0,
            "batch_size": 64,
            "scheduler_parameters": {"factor": 0.7, "patience": 5, "min_lr": 1e-6},
        },
        tasks={"regression": {"loss": "mae", "target_scaling": False}},
        source="TrimNet-master/trimnet_quantum/src/run.py defaults, three effective attention heads",
        source_files=_FILES,
        representation="trimnet_quantum_20_16_explicit_h",
        required_fields=_FIELDS,
        graph_transform="trimnet_quantum",
        target_execution="independent",
        observed_training_only=True,
        protocol_adaptations=(
            "shared_aligned_coordinates",
            "clamped_cosines",
            "validation_plateau_on_shared_loss",
            "explicit_singleton_empty_edges",
        ),
    ),
)
