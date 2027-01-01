"""EXP1s GAT2 pretraining heads, targets and the executable source objective."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch

from .model import FragNet


def geometry_targets(batch: Batch) -> tuple[Tensor, Tensor, Tensor]:
    source, target = batch.edge_index
    vectors = batch.pos[source] - batch.pos[target]
    lengths = vectors.square().sum(-1, keepdim=True)
    if (lengths <= 0).any():
        raise ValueError("EXP1s geometry targets require nonzero bond lengths")
    unit = vectors / vectors.norm(dim=-1, keepdim=True)
    # get_bond_angle_dhangle broadcasts one scalar sum to all three axes.
    totals = torch.stack(
        [unit[source == index].sum() for index in range(batch.num_nodes)]
    )
    direction = totals.unsqueeze(1).expand(-1, 3)
    angle = direction.norm(dim=1, keepdim=True).square()
    projection = (direction[source] * unit).sum(dim=1, keepdim=True) * unit
    # Both projections use the source direction in the released code.
    dihedral = (
        (direction[source] - projection) * (direction[target] - projection)
    ).sum(dim=1, keepdim=True)
    return lengths, angle, dihedral


def _layers(width: int) -> nn.ModuleList:
    return nn.ModuleList(
        [
            nn.Linear(width, width // 2),
            nn.Linear(width // 2, width // 4),
            nn.Linear(width // 4, 1),
        ]
    )


def _predict(layers: nn.ModuleList, features: Tensor) -> Tensor:
    for layer in layers[:-1]:
        features = F.relu(layer(features))
    return layers[-1](features)


class PretrainingHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bl_reduce_layer = nn.Linear(384, 128)
        self.bl_layers = _layers(128)
        self.ba_layers = _layers(128)
        self.da_layers = _layers(128)
        self.FC_layers = _layers(256)

    def forward(
        self, atoms: Tensor, bonds: Tensor, graph: Tensor, edge_index: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        source, target = edge_index
        joint = self.bl_reduce_layer(
            torch.cat((atoms[source], atoms[target], bonds), dim=1)
        )
        return (
            _predict(self.bl_layers, F.relu(joint)),
            _predict(self.ba_layers, atoms),
            _predict(self.da_layers, bonds),
            _predict(self.FC_layers, graph),
        )


class ExpPretraining(FragNet):
    directed_connections = True

    def __init__(self) -> None:
        super().__init__(167, 17, 1, drop_ratio=0.2)

    def _init_head(self) -> None:
        self.head = PretrainingHead()

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        atoms, _, bonds, _, graph = self.encode(batch)
        return self.head(atoms, bonds, graph, batch.edge_index)

    def source_loss(self, batch: Batch, energy: Tensor) -> Tensor:
        if energy.shape != (batch.num_graphs,) or not torch.isfinite(energy).all():
            raise ValueError(
                "EXP1s pretraining requires one finite conformer energy per graph"
            )
        _, angles, dihedrals = geometry_targets(batch)
        _, angle, dihedral, predicted = self(batch)
        # Trainer.train overwrites loss_lngth with the dihedral MSE, then uses it twice.
        torsion = F.mse_loss(dihedral, dihedrals)
        return (
            torsion
            + F.mse_loss(angle, angles)
            + torsion
            + F.mse_loss(predicted.flatten(), energy)
        )
