"""QM9 experiments from SchNetPack 2.2.0, composed with model/representation=painn."""

from collections.abc import Iterable

import torch
from torch import Tensor
from torch_geometric.data import Batch, Data
from torch_geometric.utils import scatter

from ...method_profiles import MethodProfile
from ...objectives import (
    LEGACY_OBJECTIVE,
    LossTerm,
    ObjectiveDefinition,
    ObjectiveResult,
)
from ...tasks import TaskAdapter
from ..base import ModelTrainingOutput
from ..qm9_offsets import (
    QM9_ATOMREF_SHA256,
    per_atom_statistics,
    qm9_masses,
    u0_reference,
)
from .layers import GaussianRBF
from .model import PaiNN

_FILES = {
    "src/schnetpack/__init__.py": "ef805160ca089b14924f0d5b7835c077141a8cfa73be425dccbcee6d4c62ef7f",
    "src/schnetpack/representation/painn.py": "d12edfb1d92b62ecca44357418049c9c9dca38d776bc3af2b361b986417f9d19",
    "src/schnetpack/nn/base.py": "afe505bfa3001abcac758146ba21737f7d6967fd258b79bad6841929e2889dda",
    "src/schnetpack/nn/blocks.py": "120c638b49fa66874ec562cd480bffaa3baa82edd0502e430a2e41a8feed07c6",
    "src/schnetpack/nn/utils.py": "74e1362177d295936cbc65020a15c6d914a801fd4ebe81af75620256a14ec6e6",
    "src/schnetpack/nn/radial.py": "019eab67175c2f7f929c1ea9beda71f3b787297365eae4de13c69a6ce2110968",
    "src/schnetpack/nn/cutoff.py": "04893113b50dd7b3d48bba678a667dc952525896726b332efcf53d145192bb02",
    "src/schnetpack/nn/scatter.py": "b5a961de0d7b0b73c8475f4a4d75cf3da7bdfa93f36360cc8500a2c1dab6618a",
    "src/schnetpack/atomistic/atomwise.py": "7fb7071662cfc6e41e3851a92d076f5cad1fdefa409ddbc050a15df9e2b216ae",
    "src/schnetpack/atomistic/distances.py": "aa5c60633577f7a1a527559c44ffafc793a11ab30d883d74df02b8e5a999f0cb",
    "src/schnetpack/datasets/qm9.py": "bfff8d0ce8588cec3b45d5d18468c852e9b40ead9b2acac1ab646ed6d14d0059",
    "src/schnetpack/transform/atomistic.py": "3425a03c74b632efd8a387397601b29c113a309e0238203446bfea8498771621",
    "src/schnetpack/transform/neighborlist.py": "43f3411b79b72a5f9be45415977ecfc7c5281a00b957e392bda5f1e1afd8bbb2",
    "src/schnetpack/data/stats.py": "d1bba88626ad7722d6f756e5116d17531b95a484dd654b61504987f1ed548830",
    "src/schnetpack/train/callbacks.py": "ba099d2f42f9084c4eafb8a945db85e3322cdfa94b26ce6c309b84f3fb7e7acc",
    "src/schnetpack/train/lr_scheduler.py": "fa6946e3b28618e03628522c817a24e221fca6b0fb1e5e6bf8440e4f546d61c3",
    "src/schnetpack/configs/train.yaml": "0121fe0e2b2166a0e983ef8b7fc542ac9611374b60b2ac997ab95bbcf5b2624e",
    "src/schnetpack/configs/experiment/qm9_atomwise.yaml": "2456d355e53679d443aa5dfd5a650203b7d304bae62d96c8398ca731ffeb175f",
    "src/schnetpack/configs/experiment/qm9_dipole.yaml": "430e430ed23d21eded1136b48239502ff234e3dfdf347f545c923084a1a3e537",
    "src/schnetpack/configs/data/qm9.yaml": "d60a2484add27226dc7b7133b56234c459003127248b070e89c08e9e4592d62b",
    "src/schnetpack/configs/model/representation/painn.yaml": "7010875372f4ddd7045cfeb5ca884ac410c1be240f7d576197f4d207b6213978",
    "src/schnetpack/configs/model/representation/radial_basis/gaussian.yaml": "42a338db133fd10f890b613c12baf453d778aba6f70d1a49063510962dfc7f1c",
    "src/schnetpack/configs/trainer/default_trainer.yaml": "931da1751d0f6583267a7134ed1ba88040b8e79780d6e1768872c46983498b19",
    "src/schnetpack/configs/task/default_task.yaml": "ff6846e34c177a8b0be33df640ba505eb281c0656b60b2acfab2da846988bf93",
    "src/schnetpack/configs/task/optimizer/adam.yaml": "1af590682f5137563e087e9121403ab9a46f1b0930730f5bb0fa7bad9e97b0d9",
    "src/schnetpack/configs/task/scheduler/reduce_on_plateau.yaml": "8156e843a711ae6c8172f7f6db577a61dbbd720fd61d1dc4e5d4cf240ee1882c",
    "src/schnetpack/configs/callbacks/earlystopping.yaml": "1b6b261c084279b6cd9872e0e481450b657c4b4e9004f444c65f9c2afe436aff",
    "src/schnetpack/configs/callbacks/ema.yaml": "850bad82a1dc0cb77ad3967e48a0459f3d068a411a201ab911147263628dcf6d",
}


class _SchNetPackRadial(GaussianRBF):
    def forward(self, distances: Tensor) -> Tensor:
        coefficient = -0.5 / self.widths.square()
        return torch.exp(
            coefficient * (distances.unsqueeze(-1) - self.offsets).square()
        )


class PackPaiNN(PaiNN):
    context_first = True

    def __init__(
        self,
        num_targets: int,
        *,
        head: str,
        hidden_dim: int = 128,
        num_interactions: int = 3,
        num_rbf: int = 20,
        cutoff: float = 5.0,
        max_atomic_number: int = 99,
        epsilon: float = 1e-8,
    ):
        if num_targets != 1 or head not in {"u0", "mu", "scalar"}:
            raise ValueError(
                "SchNetPack requires one output per energy, dipole magnitude or scalar task"
            )
        super().__init__(
            num_targets,
            hidden_dim,
            num_interactions,
            num_rbf,
            cutoff,
            "gaussian",
            "sum",
            max_atomic_number,
            epsilon,
        )
        self.radial_basis = _SchNetPackRadial(cutoff, num_rbf)
        self.head = head
        if head == "u0":
            self.register_buffer("reference", u0_reference())
            self.register_buffer("mean_per_atom", torch.zeros(1, dtype=torch.double))
        if head != "scalar":
            self.register_buffer("mass", qm9_masses(torch.float64))

    @torch.no_grad()
    def fit_training_statistics(self, training: Iterable[tuple[Data, Tensor]]) -> None:
        if self.head == "u0":
            mean, _ = per_atom_statistics(training, self.reference)
            self.mean_per_atom.copy_(mean)

    def _positions(
        self, pos: Tensor, numbers: Tensor, graph: Tensor, count: int
    ) -> Tensor:
        if self.head == "scalar":
            return pos
        masses = self.mass[numbers, None]
        if torch.any(masses <= 0):
            raise ValueError("QM9 supports H, C, N, O and F")
        total = scatter(masses, graph, dim_size=count, reduce="sum")
        center = scatter(pos * masses, graph, dim_size=count, reduce="sum") / total
        return (pos.double() - center[graph]).float()

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        numbers, pos, edges, graph, count = self._validate_batch(batch)
        pos = self._positions(pos, numbers, graph, count)
        scalar, _ = self._encode(numbers, pos, edges)
        values = self.output_network(scalar)
        pooled = scatter(values, graph, dim_size=count, reduce="sum")
        sizes = torch.bincount(graph, minlength=count).unsqueeze(-1)
        if self.head == "mu":
            charges = values - (pooled / sizes)[graph]
            moment = scatter(pos * charges, graph, dim_size=count, reduce="sum")
            return ModelTrainingOutput(
                torch.linalg.vector_norm(moment, dim=1, keepdim=True)
            )
        if self.head == "u0":
            offset = (
                scatter(self.reference[numbers], graph, dim_size=count, reduce="sum")
                + self.mean_per_atom * sizes
            )
            return ModelTrainingOutput(
                (pooled.double() + offset).float(),
                components={"residual": pooled, "offset": offset},
            )
        return ModelTrainingOutput(pooled)

    def forward(self, batch: Batch) -> Tensor:
        return self.forward_training(batch).prediction


class _EnergyResidual:
    name = "painn_train_centered_u0_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "fit_scope": "training_mean_after_atomrefs_per_atom",
            "unit": "eV",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        residual = output.components["residual"]
        labels = (targets.double() - output.components["offset"]).float()
        loss = adapter.loss(residual, labels, mask)
        if loss is None:
            return None
        count = int(mask.sum())
        return ObjectiveResult({"energy": LossTerm(loss * count, count)})


def _profile(target: str) -> MethodProfile:
    experiment = "qm9_dipole" if target == "mu" else "qm9_atomwise"
    changes = [
        "shared_geometry_and_atom_order",
        "nonperiodic_mat_scipy_radius_sorted_by_atom",
        "float32_positions_and_labels",
        "torch_ema_0.3",
        "shared_validation_loss_for_scheduler",
    ]
    pins = dict(_FILES)
    if target == "u0":
        pins["figshare/3195395"] = QM9_ATOMREF_SHA256
    if target == "scalar":
        changes.append("sum_readout_without_energy_offsets")
    return MethodProfile(
        name=f"painn_spk_{target}_v1",
        source=f"SchNetPack 2.2.0 spktrain experiment={experiment} model/representation=painn",
        source_files=pins,
        factory=PackPaiNN,
        required_fields=PaiNN.required_batch_fields,
        graph_transform="painn_inputs",
        representation="schnetpack_unshared_gaussian20_cosine5",
        parameters={
            "head": target,
            "hidden_dim": 128,
            "num_interactions": 3,
            "num_rbf": 20,
            "cutoff": 5.0,
            "max_atomic_number": 99,
            "epsilon": 1e-8,
        },
        fixed_parameters=("head", "cutoff", "max_atomic_number", "epsilon"),
        target_execution="independent",
        observed_training_only=True,
        physical_target=None if target == "scalar" else target,
        target_width=None if target == "scalar" else 1,
        training={
            "optimizer": "adamw",
            "learning_rate": 0.0005,
            "weight_decay": 0.0,
            "epochs": 100_000,
            "batch_size": 100,
            "patience": 200,
            "ema_decay": 0.995,
            "ema_warmup": True,
            "scheduler": "plateau",
            "scheduler_parameters": {
                "factor": 0.5,
                "patience": 75,
                "threshold": 0.0,
                "cooldown": 10,
                "min_lr": 0.0,
            },
        },
        tasks={"regression": {"loss": "mse", "target_scaling": False}},
        objective=ObjectiveDefinition(_EnergyResidual.name, lambda _: _EnergyResidual())
        if target == "u0"
        else LEGACY_OBJECTIVE,
        protocol_adaptations=tuple(changes),
        evidence="PINNED_COMPONENTS" if target == "scalar" else "PINNED_SOURCE_PRESET",
    )


PAINN_PROFILES = tuple(_profile(name) for name in ("u0", "mu", "scalar"))
