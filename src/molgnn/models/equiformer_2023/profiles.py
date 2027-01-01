"""Target-specific nonlinear SO(3) Equiformer models from scripts/train/qm9/equiformer."""

from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch, Data
from torch_geometric.utils import scatter

from ...method_profiles import MethodProfile
from ...objectives import LossTerm, ObjectiveDefinition, ObjectiveResult
from ...tasks import RegressionTaskAdapter, TaskAdapter, transform_targets
from ..base import ModelTrainingOutput
from ..qm9_offsets import PYG_ATOMREF
from .constants import EQUIFORMER_AVG_DEGREE, EQUIFORMER_AVG_NUM_NODES
from .model import Equiformer

_SOURCE = {
    "env/env_equiformer.yml": "eea287d3c0b0d9c4164ccc5356a89e483e3006ab67cde32798e5c4dc740a6b78",
    "docs/env_setup.md": "0464439352b9e20a3a5e47731bbd7ec12135d3e7aa7a2528cd9494ad11f110fb",
    "main_qm9.py": "94588e1d4ebd85bf187525df9bcd9febafb2cc57ebb3c0a2fa65cb21f63bf026",
    "engine.py": "a559a9077529350151a6086eeb906611454df6ccc909522c546607178e45dfad",
    "optim_factory.py": "4fda2b7f0c3e3b745c0563026fcb589b118a5d7df4f1e2ecaa9eaee466e1bf4d",
    "datasets/pyg/qm9.py": "5af736cca777f3b9f0b4ead75627a95da85a1b24cc816f631a497ed7f95fa8a0",
    "nets/graph_attention_transformer.py": "996c53b888404379aac41e38131b81595791281801283b8329dcdedd19a4c16c",
    "nets/gaussian_rbf.py": "32819042bcaea9e8d4a10e3ad8d0ab3872b3786964c7d222f7198731cbf407ce",
    "nets/radial_func.py": "5ca3e0c1d4c873defb11c019a517ba3b1f43b09353f9b4489f155fb6258f5a11",
    "nets/fast_activation.py": "17616b9ecc44f1bfdd433e5afd1d094f96c25e1c6a0720d8ed6aa231d1562ddc",
    "nets/layer_norm.py": "52688b10a62c954f2ff2187faf69c3a84009c62238049986d146ebadeb94030b",
    "nets/tensor_product_rescale.py": "8874dd0cf18c564983430917048b8bf0efe788bf6ef224c77a817af7747553b8",
    "scripts/train/qm9/equiformer/target@0.sh": "be0987b6fc5e88740bce758624d2e83a3189777cd1008d96166d1c52b043f1a2",
    "scripts/train/qm9/equiformer/target@1.sh": "f35a2a0a62eeddd019d5ee7508f4ec23f20e6047749bf40ef3ada94df6bb5490",
    "scripts/train/qm9/equiformer/target@2.sh": "3772db1c8ab3bc646af76eb4df13e2d7de528fae4461c8ad1ae05904253bdd98",
    "scripts/train/qm9/equiformer/target@3.sh": "ffe20a22044271cb34407144f447200a8cb4ee2c1d795ffa38669b1f2544daf5",
    "scripts/train/qm9/equiformer/target@4.sh": "4eeebcadac994cbfcd840996472762f0913a5be784a60389933e03d6b9d2c639",
    "scripts/train/qm9/equiformer/target@5.sh": "28907016de11771d8c81ecb223f7d11910609012faef08a7fd1b393ac250dd10",
    "scripts/train/qm9/equiformer/target@6.sh": "370168266bb39dbf33cb06bcb71b0031af71839ab9a9ddbb7d3064148def9b13",
    "scripts/train/qm9/equiformer/target@7_dist.sh": "e69dd33fa7ea59ab40032f8690e6f7d49656174d5790e6f45f55c811dd0f3e26",
    "scripts/train/qm9/equiformer/target@8_dist.sh": "10ed48f0c465db7e4e1a89edfdd45bb17a29c751dae0ba65db981959bce58c06",
    "scripts/train/qm9/equiformer/target@9_dist.sh": "f1037006cb03696da56740acf4263410b71edf33b3946aee5fe92c8db80aaade",
    "scripts/train/qm9/equiformer/target@10_dist.sh": "d1923dd9c8b703d8f39a0b8d2ffa52862270fabd287585a9fa510930c358ae10",
    "scripts/train/qm9/equiformer/target@11.sh": "7998d315717ece0ed964399e5284196fa847012e264e5371d8e158e42405ec9b",
    "ocpmodels/models/gemnet/layers/radial_basis.py": "c543bf4be731757d0897e0eef134ae192b96ffa9b3c2af3a838bb0438db746da",
    "timm/scheduler/cosine_lr.py": "c4832f3345a15f28fa85e61a73887450a58aabaa8b3589ea80ebdc2b81b8521e",
    "timm/scheduler/scheduler_factory.py": "ccb1d1ae562d45621d3c4d05df81969c9c32fc7355d54a2d8cd97d1c103470d2",
}


class QM9Equiformer(Equiformer):
    def __init__(
        self,
        num_targets: int,
        *,
        basis: str,
        energy: str | None,
        scalar_channels: int,
        vector_channels: int,
        tensor_channels: int,
        num_layers: int,
        num_radial: int,
        radial_hidden_dim: int,
        head_scalar_channels: int,
        head_vector_channels: int,
        head_tensor_channels: int,
        num_heads: int,
        ffn_multiplier: int,
        feature_scalar_channels: int,
        attention_dropout: float,
        average_degree: float,
        average_num_nodes: float,
    ):
        if (
            num_targets != 1
            or basis not in {"gaussian", "bessel"}
            or (energy and energy not in PYG_ATOMREF)
        ):
            raise ValueError(
                "Equiformer QM9 needs a supported radial basis and a single target"
            )
        self.qm9_basis = basis
        super().__init__(
            num_targets=num_targets,
            scalar_channels=scalar_channels,
            vector_channels=vector_channels,
            tensor_channels=tensor_channels,
            num_layers=num_layers,
            num_radial=num_radial,
            radial_hidden_dim=radial_hidden_dim,
            head_scalar_channels=head_scalar_channels,
            head_vector_channels=head_vector_channels,
            head_tensor_channels=head_tensor_channels,
            num_heads=num_heads,
            ffn_multiplier=ffn_multiplier,
            feature_scalar_channels=feature_scalar_channels,
            attention_dropout=attention_dropout,
            max_atomic_number=9,
            average_degree=average_degree,
            average_num_nodes=average_num_nodes,
        )
        self.register_buffer("mean", torch.zeros(1))
        self.register_buffer("std", torch.ones(1))
        self.register_buffer(
            "atomref", torch.tensor(PYG_ATOMREF[energy]) if energy else None
        )

    @torch.no_grad()
    def fit_training_statistics(self, training: Iterable[tuple[Data, Tensor]]) -> None:
        if self.atomref is not None:
            return
        labels = torch.cat([target[data.y_mask] for data, target in training])
        if labels.numel() < 2 or not torch.isfinite(labels).all() or labels.std() <= 0:
            raise ValueError(
                "Equiformer requires at least two distinct finite training labels"
            )
        self.mean.copy_(labels.mean())
        self.std.copy_(labels.std())

    def no_weight_decay(self) -> set[str]:
        from .layers import EquivariantLayerNorm

        excluded = set()
        for name, module in self.named_modules():
            if module is self.core.rbf or isinstance(
                module, (nn.LayerNorm, EquivariantLayerNorm)
            ):
                excluded.update(f"{name}.{key}" for key, _ in module.named_parameters())
        excluded.update(
            name
            for name, _ in self.named_parameters()
            if name.endswith(".bias") or "bias." in name
        )
        return excluded

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        raw = self.core(batch)
        offset = self.mean
        if self.atomref is not None:
            ids = self.core.element_types[batch.atomic_number]
            offset = scatter(
                self.atomref[ids, None], batch.batch, dim_size=raw.size(0), reduce="sum"
            )
        return ModelTrainingOutput(
            raw * self.std + offset,
            components={"raw": raw, "offset": offset, "scale": self.std},
        )

    def forward(self, batch: Batch) -> Tensor:
        return self.forward_training(batch).prediction


class _QM9Loss:
    name = "equiformer_qm9_normalized_mae_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "non_energy_std_correction": 1,
            "energy": "atom_reference_residual",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        if not mask.any():
            return None
        if isinstance(adapter, RegressionTaskAdapter) and adapter.scaler is not None:
            targets = transform_targets(targets, adapter.scaler, mask)
        parts = output.components
        labels = (targets - parts["offset"]) / parts["scale"]
        error = (parts["raw"][mask] - labels[mask]).abs()
        return ObjectiveResult({"mae": LossTerm(error.sum(), error.numel())})


def _profile(task: str, basis: str, dropout: float) -> MethodProfile:
    energy = task if task in PYG_ATOMREF else None
    return MethodProfile(
        name=f"equiformer_l2_{task}_v1",
        source="Equiformer nonlinear_l2 QM9 + fairchem@d2aaaeb6 + timm 0.4.12",
        source_files=_SOURCE,
        parameters={
            "scalar_channels": 128,
            "vector_channels": 64,
            "tensor_channels": 32,
            "num_layers": 6,
            "num_radial": 128 if basis == "gaussian" else 8,
            "radial_hidden_dim": 64,
            "head_scalar_channels": 32,
            "head_vector_channels": 16,
            "head_tensor_channels": 8,
            "num_heads": 4,
            "ffn_multiplier": 3,
            "feature_scalar_channels": 512,
            "attention_dropout": dropout,
            "average_degree": EQUIFORMER_AVG_DEGREE,
            "average_num_nodes": EQUIFORMER_AVG_NUM_NODES,
            "basis": basis,
            "energy": energy,
        },
        fixed_parameters=("basis", "energy", "average_degree", "average_num_nodes"),
        representation=f"qm9_5_so3_nonlinear_l2_{basis}",
        graph_transform="equiformer_qm9",
        factory=QM9Equiformer,
        required_fields=Equiformer.required_batch_fields,
        physical_target=energy,
        target_width=1 if energy else None,
        target_execution="independent",
        observed_training_only=True,
        training={
            "optimizer": "adamw",
            "weight_decay": 0.0 if energy else 0.005,
            "learning_rate": 0.00015 if energy else 0.0005,
            "epochs": 600 if energy else 300,
            "patience": None,
            "batch_size": 32 if energy else 128,
            "drop_last": True,
            "scheduler": "epoch_cosine",
            "scheduler_parameters": {
                "warmup_lr": 1e-6,
                "min_lr": 1e-6,
                "warmup_epochs": 5,
            },
        },
        tasks={"regression": {"loss": "mae", "target_scaling": False}},
        objective=ObjectiveDefinition(_QM9Loss.name, lambda _: _QM9Loss()),
        protocol_adaptations=(
            "shared_coordinates_and_split",
            "single_process_adamw",
            "modern_e3nn",
            "atom_sorted_neighbors",
            "shared_selection",
        ),
    )


EQUIFORMER_PROFILES = (
    _profile("gaussian", "gaussian", 0.2),
    _profile("r2", "bessel", 0.1),
    _profile("zpve", "bessel", 0.2),
    *(_profile(name, "bessel", 0.0) for name in PYG_ATOMREF),
)
