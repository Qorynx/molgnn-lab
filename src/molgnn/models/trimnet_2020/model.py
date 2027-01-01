"""Architecture-only TrimNet 2020 molecular property model."""

from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import Set2Set

from ..base import BaseMolecularModel
from ..contracts import molecular_batch, positive_int
from .layers import TripletMessageBlock


class TrimNet2020(BaseMolecularModel):
    """Source-aligned TrimNet adapted to the canonical PyG batch contract."""

    required_batch_fields = ("x", "edge_index", "edge_attr", "batch")

    def __init__(
        self,
        atom_dim: int,
        bond_dim: int,
        hidden_dim: int = 32,
        depth: int = 3,
        heads: int = 4,
        num_timesteps: int = 3,
        num_targets: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        for value, field in (
            (atom_dim, "atom_dim"),
            (bond_dim, "bond_dim"),
            (hidden_dim, "hidden_dim"),
            (depth, "depth"),
            (heads, "heads"),
            (num_timesteps, "num_timesteps"),
            (num_targets, "num_targets"),
        ):
            positive_int(value, field)
        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (float, int))
            or not 0 <= dropout < 1
        ):
            raise ValueError("dropout must be in [0, 1)")

        self.atom_dim = atom_dim
        self.bond_dim = bond_dim
        self.dropout = float(dropout)
        self.input_projection = nn.Linear(atom_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                TripletMessageBlock(hidden_dim, bond_dim, heads, num_timesteps)
                for _ in range(depth)
            ]
        )
        self.readout = Set2Set(hidden_dim, processing_steps=3)
        self.predictor = self._predictor(hidden_dim, num_targets)

    def _predictor(self, hidden_dim: int, num_targets: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(2 * hidden_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(512, num_targets),
        )

    def forward(self, batch: Batch) -> Tensor:
        """Return raw regression predictions or classification logits."""

        x, edge_index, edge_attr, graph_batch, _ = molecular_batch(
            batch,
            self.atom_dim,
            self.bond_dim,
            fields=self.required_batch_fields[:4],
            finite_float32=False,
        )
        x = F.celu(self.input_projection(x))
        for block in self.blocks:
            x = x + F.dropout(
                block(x, edge_index, edge_attr),
                p=self.dropout,
                training=self.training,
            )
        graph_embedding = self.readout(x, graph_batch)
        graph_embedding = F.dropout(
            graph_embedding, p=self.dropout, training=self.training
        )
        return self.predictor(graph_embedding)


__all__ = ["TrimNet2020"]
