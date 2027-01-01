"""Microsoft ViSNet-v1.0. Graph-property heads use the public QM9 example."""

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from ...method_profiles import MethodProfile
from ..qm9_offsets import PYG_ATOMREF, qm9_masses
from .geometry import VecLayerNorm
from .model import ViSNet

_FILES = {
    "examples/ViSNet-QM9.yml": "6f0ba2c3d8252741db963e8e989dbe85425ee27da3e336fc17031315b1d06f4a",
    "train.py": "6a3668556cbeeba84d26405a6f677a55102bcbe1f0cde85d00bff315ed8d60f3",
    "visnet/data.py": "3f2b699b232d2cef0468d52ca9a301a0c4ecd7ec116e12098f6569c2d8e97caf",
    "visnet/datasets/qm9.py": "0bb53f1a653cdb304064f301fa375010b3851926b665fa157b58aadf7ca50a75",
    "visnet/models/model.py": "57a9c756e3362efb26e1a5c9cc0b03c81e406ab975aaf0c14057efabf877494f",
    "visnet/models/output_modules.py": "3c38bcf2b486df5c63af07b0b9c8a4f0198eaed07d1cda16b71cbf90eca88a94",
    "visnet/models/utils.py": "590eebb53061564940aad89b195f31ba78283aa301fed8cde2bc803b08fe3a1e",
    "visnet/models/visnet_block.py": "67ed05a2fcb746460e0783e7f0abb74fd79adb8b0b6ad3977fa8a27270c30eba",
    "visnet/module.py": "02542790877d298e7497fdf679d95b476f4bec24b3305ecfb10e31a551f37223",
    "visnet/priors.py": "aaeb4c313a788676c9c3572c696cfb3eae32b82ae49b24b1ee22a50bc787b8a0",
    "visnet/utils.py": "937a3de4b8765cbbc1738fe0e75fae3e0f0f8120258d415990558da9d833e7c4",
}


class QM9ViSNet(ViSNet):
    def __init__(
        self,
        num_targets: int,
        *,
        property_name: str,
        hidden_dim: int = 512,
        num_layers: int = 9,
        num_heads: int = 8,
        num_rbf: int = 64,
        lmax: int = 2,
        trainable_rbf: bool = False,
        vecnorm_type: str = "max_min",
        trainable_vecnorm: bool = False,
        activation: str = "silu",
        attn_activation: str = "silu",
        rbf_type: str = "expnorm",
        max_atomic_number: int = 99,
    ):
        if num_targets != 1 or property_name not in {
            "mu",
            "r2",
            "scalar",
            *PYG_ATOMREF,
        }:
            raise ValueError(
                "ViSNet QM9 expects one scalar, energy, dipole or spatial-extent task"
            )
        super().__init__(
            num_targets,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            num_rbf=num_rbf,
            lmax=lmax,
            rbf_type=rbf_type,
            trainable_rbf=trainable_rbf,
            activation=activation,
            attn_activation=attn_activation,
            vecnorm_type=vecnorm_type,
            trainable_vecnorm=trainable_vecnorm,
            max_atomic_number=max_atomic_number,
            output_head="scalar" if property_name == "r2" else "equivariant",
        )
        self.property_name = property_name
        for module in self.modules():
            if isinstance(module, VecLayerNorm):
                module.eps = 1e-12
                module.release_norm = True
        self.register_buffer("mean", torch.scalar_tensor(0.0))
        self.register_buffer("std", torch.scalar_tensor(1.0))
        self.prior = None
        if property_name in {"mu", "r2"}:
            self.register_buffer("mass", qm9_masses())
        else:
            initial = torch.zeros(100, 1)
            if property_name in PYG_ATOMREF:
                initial[[1, 6, 7, 8, 9], 0] = torch.tensor(PYG_ATOMREF[property_name])
            self.prior = nn.Embedding.from_pretrained(initial, freeze=False)

    def _readout(
        self,
        scalar: Tensor,
        vector: Tensor,
        numbers: Tensor,
        pos: Tensor,
        graph: Tensor,
        count: int,
    ) -> Tensor:
        if self.property_name == "mu":
            vector = vector[:, :3]
        if self.scalar_output is not None:
            scalar = self.scalar_output(scalar)
        else:
            for block in self.output_blocks:
                scalar, vector = block(scalar, vector)
        if self.prior is not None:
            return (scalar + vector.sum() * 0.0) * self.std + self.prior(numbers)
        masses = self.mass[numbers, None]
        total = scatter(masses, graph, dim_size=count, reduce="sum")
        center = scatter(masses * pos, graph, dim_size=count, reduce="sum") / total
        relative = pos - center[graph]
        if self.property_name == "r2":
            return relative.norm(dim=1, keepdim=True).square() * scalar * self.std
        return (relative * scalar + vector.squeeze(-1)) * self.std

    def forward(self, batch: Batch) -> Tensor:
        numbers, pos, edges, graph, count = self._validate_batch(batch)
        scalar, vector = self._encode(numbers, pos, edges)
        values = self._readout(scalar, vector, numbers, pos, graph, count)
        pooled = scatter(values, graph, dim_size=count, reduce="sum")
        if self.property_name == "mu":
            pooled = pooled.norm(dim=-1, keepdim=True)
        return pooled + self.mean


def _profile(target: str) -> MethodProfile:
    special = target in {"mu", "r2"}
    changes = [
        "shared_coordinates_and_selection",
        "single_process",
        "no_test_during_training",
        "reject_more_than_32_including_self",
        "shared_evaluation_loader",
        "different_reset_order",
    ]
    if special:
        changes.append("paper_head_via_output_model_switch")
    return MethodProfile(
        name=f"visnet_qm9_{target}_v1",
        source="microsoft/AI2BMD ViSNet-v1.0 b2d83be688cfbe3189aa9b0e53f020c63d6a701d examples/ViSNet-QM9.yml",
        source_files=_FILES,
        factory=QM9ViSNet,
        graph_transform="visnet_qm9",
        required_fields=ViSNet.required_batch_fields,
        representation=f"visnet_v1_l2_max_min_vertex_none_{target}",
        parameters={
            "property_name": target,
            "hidden_dim": 512,
            "num_layers": 9,
            "num_heads": 8,
            "num_rbf": 64,
            "lmax": 2,
            "rbf_type": "expnorm",
            "trainable_rbf": False,
            "activation": "silu",
            "attn_activation": "silu",
            "vecnorm_type": "max_min",
            "trainable_vecnorm": False,
            "max_atomic_number": 99,
        },
        fixed_parameters=("property_name", "max_atomic_number"),
        physical_target=None if target == "scalar" else target,
        target_width=None if target == "scalar" else 1,
        target_execution="independent",
        observed_training_only=True,
        training={
            "optimizer": "adamw",
            "learning_rate": 0.0001,
            "weight_decay": 0.0,
            "batch_size": 32,
            "epochs": 1000,
            "patience": 150,
            "scheduler": "plateau",
            "scheduler_parameters": {
                "warmup_steps": 10_000,
                "factor": 0.8,
                "patience": 15,
                "min_lr": 1e-7,
            },
        },
        tasks={"regression": {"loss": "mse", "target_scaling": False}},
        protocol_adaptations=tuple(changes),
        evidence="PINNED_COMPONENTS" if special else "PINNED_SOURCE_PRESET",
    )


VISNET_PROFILES = tuple(_profile(name) for name in (*PYG_ATOMREF, "scalar", "mu", "r2"))
