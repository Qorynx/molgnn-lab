"""Fixed-coordinate EGNN from the QM9 entry point, including the training MAD."""

from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch, Data
from torch_geometric.nn import global_add_pool

from ...method_profiles import MethodProfile
from ...objectives import LossTerm, ObjectiveDefinition, ObjectiveResult
from ...tasks import RegressionTaskAdapter, TaskAdapter, transform_targets
from ..base import BaseMolecularModel, ModelTrainingOutput
from ..contracts import validate_batched_molecular_graph
from .layers import EGCL

_FILES = {
    "main_qm9.py": "ca9bcbf782ce1b5b0f90b456ced30ad8dacc1f0947629f77886b118d8c6b4463",
    "models/gcl.py": "05c956dab2c8d4a7e3d7297aa0325629f1077cb8d1d2b1074206f98497a97575",
    "qm9/models.py": "c61832b5e0ea3ac478db6697aeec819a0734f8e6271ac5ccd6956ba8ec0b03d0",
    "qm9/utils.py": "4706c437c83607c933db8e57c3e641530d260d07e4318c5ba4431bb0e0941f02",
    "qm9/dataset.py": "7d207182a05090c66cc4195215f3228a3c2e8bd856f3098d2bec25097c69a6dc",
    "README.md": "2ba794362c1f9d895f5d6a8175a86e6b9439e959201e854a8d1b7f238b2b9746",
}


class PropertyEGNN(BaseMolecularModel):
    required_batch_fields = ("egnn_features", "egnn_edge_index", "pos", "batch")

    def __init__(
        self,
        num_targets: int,
        *,
        hidden_dim: int = 128,
        n_layers: int = 7,
        attention: bool = True,
        node_attr: bool = False,
    ) -> None:
        super().__init__()
        if num_targets != 1 or type(n_layers) is not int or n_layers < 1:
            raise ValueError(
                "EGNN QM9 needs a single property and a positive number of layers"
            )
        self.node_attr = node_attr
        self.n_layers = n_layers
        self.embedding = nn.Linear(15, hidden_dim)
        for layer in range(n_layers):
            self.add_module(
                f"gcl_{layer}",
                EGCL(
                    hidden_dim=hidden_dim,
                    attention=attention,
                    fixed_coordinates=True,
                    node_attr_dim=15 if node_attr else 0,
                ),
            )
        self.node_dec = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.graph_dec = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1)
        )
        self.register_buffer("mean", torch.zeros(1))
        self.register_buffer("mad", torch.ones(1))

    @torch.no_grad()
    def fit_training_statistics(self, training: Iterable[tuple[Data, Tensor]]) -> None:
        values = [labels[sample.y_mask] for sample, labels in training]
        if not values or not any(value.numel() for value in values):
            raise ValueError("EGNN requires observed training labels")
        labels = torch.cat(values)
        mean = labels.mean()
        mad = (labels - mean).abs().mean()
        if not torch.isfinite(mad) or mad <= 0:
            raise ValueError(
                "EGNN requires a positive training mean absolute deviation"
            )
        self.mean.copy_(mean)
        self.mad.copy_(mad)

    def _normalized_prediction(self, batch: Batch) -> Tensor:
        attributes = batch.egnn_features
        pairs = batch.egnn_edge_index
        count = validate_batched_molecular_graph(
            pairs,
            batch.batch,
            num_nodes=attributes.size(0),
            device=attributes.device,
            edge_field="egnn_edge_index",
            forbid_self_loops=True,
        )
        sizes = torch.bincount(batch.batch)
        if pairs.size(1) != int((sizes * (sizes - 1)).sum()) or torch.unique(
            pairs, dim=1
        ).size(1) != pairs.size(1):
            raise ValueError("EGNN QM9 needs every ordered pair of distinct atoms")
        hidden = self.embedding(attributes)
        for index in range(self.n_layers):
            layer = self.get_submodule(f"gcl_{index}")
            hidden, _, _ = layer(
                hidden,
                pairs,
                batch.pos,
                node_attr=attributes if self.node_attr else None,
            )
        return self.graph_dec(
            global_add_pool(self.node_dec(hidden), batch.batch, size=count)
        )

    def forward(self, batch: Batch) -> Tensor:
        return self._normalized_prediction(batch) * self.mad + self.mean

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        result = self._normalized_prediction(batch)
        return ModelTrainingOutput(
            result * self.mad + self.mean,
            components={
                "normalized": result,
                "mean": self.mean,
                "mad": self.mad,
            },
        )


class MeanDeviationObjective:
    name = "egnn_absolute_error_training_mad_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "fit_scope": "observed_training_labels",
            "normalization": "mean_absolute_deviation",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        if not isinstance(adapter, RegressionTaskAdapter):
            raise ValueError("EGNN QM9 requires a regression adapter")
        if not mask.any():
            return None
        if adapter.scaler is not None:
            targets = transform_targets(targets, adapter.scaler, mask)
        terms = output.components
        normalized = (targets[mask] - terms["mean"]) / terms["mad"]
        error = (terms["normalized"][mask] - normalized).abs()
        return ObjectiveResult({"normalized_mae": LossTerm(error.sum(), error.numel())})


def _profile(frontier: bool) -> MethodProfile:
    return MethodProfile(
        name="egnn_qm9_frontier_v1" if frontier else "egnn_qm9_other_v1",
        parameters={
            "hidden_dim": 128,
            "n_layers": 7,
            "attention": True,
            "node_attr": False,
        },
        training={
            "optimizer": "adam",
            "learning_rate": 1e-3 if frontier else 5e-4,
            "weight_decay": 1e-16,
            "batch_size": 96,
            "epochs": 1000,
            "patience": None,
            "scheduler": "epoch_cosine",
            "scheduler_parameters": {"calls_per_epoch": 3, "initial_step": 1},
        },
        tasks={"regression": {"loss": "mae", "target_scaling": False}},
        objective=ObjectiveDefinition(
            MeanDeviationObjective.name, lambda support: MeanDeviationObjective()
        ),
        representation="egnn_five_elements_charge_power2_all_pairs",
        graph_transform="egnn_qm9_inputs",
        required_fields=PropertyEGNN.required_batch_fields,
        factory=PropertyEGNN,
        source=(
            "vgsatorras/egnn@e9ca6c0c3e1d30a7598efbd66034121b4af8dccc main_qm9.py README "
            + ("gap,homo,lumo" if frontier else "alpha,mu,Cv,G,H,r2,U,U0,zpve")
        ),
        source_files=_FILES,
        target_execution="independent",
        observed_training_only=True,
        protocol_adaptations=(
            "shared_geometry_and_supplied_target_units_without_automatic_thermochemical_correction",
            "omit_padded_and_masked_edges",
            "preserve_three_source_scheduler_ticks_per_epoch_without_test_access",
        ),
    )


EGNN_PROFILES = (_profile(True), _profile(False))
