"""SchNet 0.1.1 energy CLI with the nonperiodic ASE graph from load_qm9.py."""

import math
from collections.abc import Iterable

import numpy as np
import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from ...data import MolecularData
from ...method_profiles import MethodProfile
from ...objectives import LossTerm, ObjectiveDefinition, ObjectiveResult
from ...tasks import TaskAdapter
from ...transforms.base import with_shared_geometry
from ..base import ModelTrainingOutput
from ..qm9_offsets import QM9_ATOMREF_SHA256, per_atom_statistics, u0_reference
from .layers import GaussianRBF, ShiftedSoftplus
from .model import SchNet

_FILES = {
    "README.md": "f3b523e544b0f0b8d51df357ee46020966f64b32169d1cc32d66b6b23f128e94",
    "scripts/train_energy_force.py": "80e297889c64db1e311d36cf6144173d19d41bf32d03a48cc9fb39e3ddeca2c3",
    "scripts/load_qm9.py": "5d56d186503923b75d68d0e9b3783977bf1c33a4631a467e2b8b5aa22a5312cf",
    "src/schnet/models/schnet.py": "3de3b85002bab601c46a7e0869a5f26599178d34eecb193bf2ce4f4477217519",
    "src/schnet/atoms.py": "a5e62ec6006ba0d3277bb0e8435750a9248fe41352d5d3b225a525965df5528e",
    "src/schnet/data.py": "2a4a7355aff050b1489f3784a1dfcae8ae7c3d63c328e775ae46f66d6d329285",
    "src/schnet/forces.py": "3d98d64dd7705b76419292e17ab9e4847fe7d8a1c75d75b2ecc04204b361d205",
    "src/schnet/nn/train.py": "f73274fba3a7711bc5d7747c52988f51c6c6e334b739abae3fa6df46d1acee56",
    "src/schnet/nn/initializers.py": "972120bed7932056efa588985657343e02f3b4a1dcecf13625ae3a7f98c188e7",
    "src/schnet/nn/activation.py": "57432864c69a336abae5803ac87ba9bb0daabb8b7e3c9b53667b2ef96a529941",
    "src/schnet/nn/layers/dense.py": "08ac6cc709332a6c767992fb92ee44c44caf02baec140ad8a53c7199bc0d7e18",
    "src/schnet/nn/layers/embedding.py": "f07247f0ec3bfc3877e86b006fad5a4676ba92868dbc83ad76c5f343b0dab3ac",
    "src/schnet/nn/layers/pooling.py": "21cd7a6a5c87926c4e75673c116738800756771add259263f12898ac276c6872",
    "src/schnet/nn/layers/rbf.py": "053c099e75611aa7cc30d7f0ef93c028d42235de5b7be414c00849774c543060",
    "src/schnet/nn/layers/convolution.py": "5d07edb447cefe8471091e8d48a158ca7ba6f278a296033fe0a4da459822de0a",
    "src/schnet/nn/layers/distances.py": "e56fe553389bb9b3badbc23fc1a2aafa9da8c2820e946152edafbc2575993a79",
}

_CUTOFF = 20.0
# ASE NeighborList adds its default skin to each atom's radius.
_NEIGHBOR_CUTOFF = _CUTOFF + 2 * 0.3


def add_schnet_tf(data: MolecularData) -> MolecularData:
    if getattr(data, "batch", None) is not None:
        raise ValueError("SchNet neighborhoods must be built before batching")
    if getattr(data, "pos", None) is None:
        data = with_shared_geometry(data)
    positions = data.pos.double()
    distance = torch.cdist(
        positions, positions, compute_mode="donot_use_mm_for_euclid_dist"
    )
    target, source = torch.where((distance < _NEIGHBOR_CUTOFF).fill_diagonal_(False))
    result = data.clone()
    result.schnet_edge_index = torch.stack([source, target])
    return result


class _ReleaseRadial(GaussianRBF):
    def __init__(self, cutoff: float, gap: float, gamma: float):
        super().__init__(cutoff, gap, gamma)
        centers = np.linspace(0.0, cutoff, math.ceil(cutoff / gap), dtype=np.float32)
        self.centers = torch.from_numpy(centers)
        self.gap = gap

    def forward(self, distances: Tensor) -> Tensor:
        return torch.exp(-(distances.unsqueeze(-1) - self.centers).square() / self.gap)


class EnergySchNet(SchNet):
    rbf_cutoff = _CUTOFF
    neighbor_cutoff = _NEIGHBOR_CUTOFF
    rbf_class = _ReleaseRadial

    def __init__(
        self,
        num_targets: int,
        *,
        qm9_atomref: bool,
        hidden_dim: int = 64,
        num_interactions: int = 6,
        num_filters: int = 64,
        readout: str = "sum",
        max_atomic_number: int = 99,
    ) -> None:
        if num_targets != 1:
            raise ValueError("SchNet energy trains one target at a time")
        super().__init__(
            num_targets,
            hidden_dim,
            num_interactions,
            num_filters,
            readout,
            max_atomic_number,
        )
        nn.init.normal_(self.atom_embedding.weight, std=hidden_dim ** (-0.25))
        for layer in self.modules():
            if isinstance(layer, ShiftedSoftplus):
                layer.threshold = 14.0
            if isinstance(layer, nn.Linear) and layer is not self.output_network[-1]:
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        reference = (
            u0_reference() if qm9_atomref else torch.zeros(100, 1, dtype=torch.float64)
        )
        self.register_buffer("initial_reference", reference, persistent=False)
        self.atomref = nn.Embedding.from_pretrained(reference.float(), freeze=False)
        self.register_buffer("mean_per_atom", torch.zeros(1))
        self.register_buffer("std_per_atom", torch.ones(1))

    @torch.no_grad()
    def fit_training_statistics(self, training: Iterable[tuple[Data, Tensor]]) -> None:
        mean, std = per_atom_statistics(training, self.initial_reference)
        self.mean_per_atom.copy_(mean)
        self.std_per_atom.copy_(std)

    def _atom_outputs(self, features: Tensor, atomic_number: Tensor) -> Tensor:
        output = self.output_network(features) * self.std_per_atom + self.mean_per_atom
        return output + self.atomref(atomic_number)


class EnergyLoss:
    name = "schnet_half_sum_squared_error_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "fit_scope": "train_only_per_atom",
            "reduction": "half_sum",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        mean = adapter.loss(output.prediction, targets, mask)
        if mean is None:
            return None
        return ObjectiveResult({"energy": LossTerm(mean * mask.sum(), 2.0)})


def _profile(qm9: bool) -> MethodProfile:
    pins = dict(_FILES)
    if qm9:
        pins["figshare/3195395"] = QM9_ATOMREF_SHA256
    return MethodProfile(
        name="schnet_tf_qm9_u0_v1" if qm9 else "schnet_tf_energy_v1",
        source="SchNet 0.1.1 train_energy_force.py --fit_energy"
        + (" --atomref atomref.npz" if qm9 else ""),
        source_files=pins,
        factory=EnergySchNet,
        parameters={
            "qm9_atomref": qm9,
            "hidden_dim": 64,
            "num_interactions": 6,
            "num_filters": 64,
            "readout": "sum",
            "max_atomic_number": 99,
        },
        fixed_parameters=("qm9_atomref", "max_atomic_number", "readout"),
        representation="schnet_ase_nonperiodic_20_skin_0.3",
        required_fields=SchNet.required_batch_fields,
        graph_transform="schnet_tf",
        physical_target="u0" if qm9 else None,
        target_width=1 if qm9 else None,
        target_execution="independent",
        observed_training_only=True,
        training={
            "optimizer": "adamw_raw_eps",
            "weight_decay": 0.0,
            "learning_rate": 0.001,
            "batch_size": 32,
            "max_steps": 5_000_000,
            "epochs": 5_000_000,
            "patience": None,
            "scheduler": "exponential",
            "scheduler_parameters": {
                "decay_steps": 100_000,
                "decay_rate": 0.96,
                "warmup_steps": 0,
            },
        },
        tasks={"regression": {"loss": "mse", "target_scaling": False}},
        objective=ObjectiveDefinition(EnergyLoss.name, lambda _: EnergyLoss()),
        protocol_adaptations=(
            "nonperiodic_ase_3.22.1_skin_original_version_UNKNOWN",
            "shared_geometry_and_atom_order",
            "isolated_atoms_receive_empty_sum",
            "shared_validation_per_epoch",
            "stop_after_declared_max_steps",
            "omit_unused_tf_shadow_weights_validation_uses_online",
        ),
    )


SCHNET_PROFILES = (_profile(True), _profile(False))
