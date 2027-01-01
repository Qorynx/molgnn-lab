"""DGL-LifeSci complex regression, separate from the ligand-only adaptation."""

from collections.abc import Iterable, Mapping, Sequence

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch, Data

from ...method_profiles import MethodProfile
from ...objectives import LossTerm, ObjectiveDefinition, ObjectiveResult
from ...tasks import RegressionTaskAdapter, TaskAdapter, transform_targets
from ..base import ModelTrainingOutput
from .layers import TypedMessageMLP, TypedRecurrentStage
from .model import PotentialNet

_FILES = {
    "python/dgllife/model/model_zoo/potentialnet.py": "3e8007ad91cdaa97e03e4300ed5e6ac0d652be715db8b0320edd3496781826e6",
    "python/dgllife/utils/complex_to_graph.py": "ba2c070d610f01a2cde3704b6124372f6b168bada234eadcc7265ed040eb580a",
    "python/dgllife/utils/featurizers.py": "2fe589111939002d017de4fd6a38c45ec58b79cbcb9fc58385781a86c170a774",
    "python/dgllife/utils/mol_to_graph.py": "3e8906ed443116de0cdd8d4c54c80ddd61f7e928e8d0cf8706fb746979222da4",
    "examples/binding_affinity_prediction/configure.py": "577995c7fb45398552bfcc51cc693f2c6e275745776e4ba866e65b28bd5be7aa",
    "examples/binding_affinity_prediction/utils.py": "935dc2afa78147a6ef6be0247f4b5fc4828b8c0d7679fdf499c28b3759bf25f6",
    "examples/binding_affinity_prediction/main.py": "3406c8d1812efa29795fd96f53700608cb884528ff917190f84b3b0f6049dd48",
}


class LinearMessages(TypedMessageMLP):
    @staticmethod
    def _network(state_dim: int, hidden_dim: int) -> nn.Linear:
        return nn.Linear(state_dim, state_dim)

    @staticmethod
    def _active(edge_type: Tensor, type_index: int) -> Tensor:
        # DGL overwrites each row on subsequent writes. Earlier channels still get zero gradients.
        return edge_type[:, type_index]

    def reset_parameters(self) -> None:
        for layer in self.networks:
            nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain("relu"))
            nn.init.zeros_(layer.bias)


class ReferenceStage(TypedRecurrentStage):
    message_type = LinearMessages

    def __init__(self, **settings: object) -> None:
        super().__init__(**settings)
        self.gru.reset_parameters()
        self.message_network.reset_parameters()


class ComplexPotentialNet(PotentialNet):
    stage_type = ReferenceStage

    @staticmethod
    def uses_geometry(parameters: Mapping[str, object]) -> bool:
        return True

    def __init__(
        self,
        atom_dim: int,
        bond_dim: int,
        num_targets: int,
        *,
        bond_hidden_dim: int = 48,
        spatial_hidden_dim: int = 48,
        gather_dim: int = 48,
        num_bond_steps: int = 2,
        num_spatial_steps: int = 1,
        readout_hidden_dims: Sequence[int] = (48, 24),
        dropout: float = 0.25,
    ) -> None:
        if (atom_dim, bond_dim, num_targets) != (44, 5, 1):
            raise ValueError(
                "DGL PotentialNet requires ligand-pocket features (44/5) and one affinity"
            )
        super().__init__(
            atom_dim=atom_dim,
            num_targets=num_targets,
            bond_hidden_dim=bond_hidden_dim,
            spatial_hidden_dim=spatial_hidden_dim,
            gather_dim=gather_dim,
            num_bond_steps=num_bond_steps,
            num_spatial_steps=num_spatial_steps,
            readout_hidden_dims=readout_hidden_dims,
            dropout=dropout,
            spatial_mode="required",
        )
        self.register_buffer("mean", torch.zeros(1))
        self.register_buffer("std", torch.ones(1))

    @staticmethod
    def _validate_edge_tensors(
        edge_index: Tensor,
        edge_type: Tensor,
        *,
        num_edge_types: int,
        **settings: object,
    ) -> int:
        if (
            edge_type.ndim != 2
            or edge_type.size(1) != num_edge_types
            or edge_type.dtype != torch.long
        ):
            raise ValueError(
                "DGL PotentialNet requires a multi-hot channel matrix per edge"
            )
        if (
            not ((edge_type == 0) | (edge_type == 1)).all()
            or not edge_type.any(dim=1).all()
        ):
            raise ValueError("Invalid DGL PotentialNet relation channels")
        return PotentialNet._validate_edge_tensors(
            edge_index,
            edge_type.argmax(dim=1),
            num_edge_types=num_edge_types,
            **settings,
        )

    @torch.no_grad()
    def fit_training_statistics(self, training: Iterable[tuple[Data, Tensor]]) -> None:
        labels = torch.cat([values[data.y_mask] for data, values in training])
        if labels.numel() < 2 or not torch.isfinite(labels).all() or labels.std() <= 0:
            raise ValueError(
                "DGL PotentialNet requires two distinct finite training affinities"
            )
        self.mean.copy_(labels.mean())
        self.std.copy_(labels.std())

    def forward(self, batch: Batch) -> Tensor:
        return super().forward(batch) * self.std + self.mean

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        predicted = super().forward(batch)
        return ModelTrainingOutput(
            predicted * self.std + self.mean,
            components={
                "normalized": predicted,
                "mean": self.mean,
                "scale": self.std,
            },
        )


class AffinityMSE:
    name = "potentialnet_sample_standardized_mse_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "fit_scope": "observed_training_labels",
            "std_correction": 1,
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        if not isinstance(adapter, RegressionTaskAdapter):
            raise ValueError("DGL PotentialNet requires affinity regression")
        if not mask.any():
            return None
        if adapter.scaler is not None:
            targets = transform_targets(targets, adapter.scaler, mask)
        parts = output.components
        normalized = (targets[mask] - parts["mean"]) / parts["scale"]
        error = parts["normalized"][mask] - normalized
        return ObjectiveResult(
            {"normalized_mse": LossTerm(error.square().sum(), error.numel())}
        )


POTENTIALNET_DGL = MethodProfile(
    name="reference_dgl_pdbbind_core_pocket_v1",
    parameters={
        "bond_hidden_dim": 48,
        "spatial_hidden_dim": 48,
        "gather_dim": 48,
        "num_bond_steps": 2,
        "num_spatial_steps": 1,
        "readout_hidden_dims": [48, 24],
        "dropout": 0.25,
    },
    training={
        "optimizer": "adamw",
        "learning_rate": 0.01,
        "weight_decay": 1e-5,
        "epochs": 100,
        "patience": None,
        "batch_size": 200,
        "shuffle": False,
        "scheduler": "none",
        "scheduler_parameters": {},
    },
    tasks={"regression": {"loss": "mse", "target_scaling": False}},
    objective=ObjectiveDefinition(AffinityMSE.name, lambda support: AffinityMSE()),
    factory=ComplexPotentialNet,
    dataset_sources=("pdbbind_complex",),
    target_width=1,
    graph_transform="potentialnet_dgl_complex",
    required_fields=PotentialNet.required_batch_fields
    + (
        "potentialnet_stage2_edge_index",
        "potentialnet_stage2_edge_type",
        "potentialnet_use_spatial",
    ),
    representation="dgl_44_5_complex_covalent_radius4.5_cap4",
    source="DGL-LifeSci reference PotentialNet_PDBBind_core_pocket_random, original author code UNKNOWN",
    source_files=_FILES,
    evidence="PINNED_COMPONENTS",
    observed_training_only=True,
    protocol_adaptations=(
        "shared_partition_and_validation_selection",
        "provided_complex_geometry_float32",
    ),
)
