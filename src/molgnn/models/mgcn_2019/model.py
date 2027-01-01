"""MGCN multilevel encoder and atomwise graph readout (Lu et al., AAAI 2019)."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from ..base import BaseMolecularModel
from ..contracts import positive_int, spatial_batch
from .layers import (
    MGCN_ETA,
    MGCN_HIDDEN_DIM,
    MGCN_MAX_ATOMIC_NUMBER,
    MGCN_NUM_LAYERS,
    MGCN_NUM_RBF,
    MGCN_RBF_BETA,
    MGCN_RBF_HIGH,
    MGCN_RBF_LOW,
    GaussianRBF,
    InteractionLayer,
    PairEmbedding,
)


class MGCN(BaseMolecularModel):
    """Distance-conditioned atom and bond updates on the complete directed graph."""

    required_batch_fields = (
        "atomic_number",
        "pos",
        "mgcn_edge_index",
        "batch",
    )

    def __init__(
        self,
        num_targets: int,
        hidden_dim: int = MGCN_HIDDEN_DIM,
        num_layers: int = MGCN_NUM_LAYERS,
        num_rbf: int = MGCN_NUM_RBF,
        rbf_low: float = MGCN_RBF_LOW,
        rbf_high: float = MGCN_RBF_HIGH,
        rbf_beta: float = MGCN_RBF_BETA,
        eta: float = MGCN_ETA,
        max_atomic_number: int = MGCN_MAX_ATOMIC_NUMBER,
        readout_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        for value, name in (
            (num_targets, "num_targets"),
            (hidden_dim, "hidden_dim"),
            (num_layers, "num_layers"),
            (num_rbf, "num_rbf"),
            (max_atomic_number, "max_atomic_number"),
        ):
            positive_int(value, name)
        if eta < 0 or eta > 1:
            raise ValueError("eta must be in [0, 1]")
        if rbf_high <= rbf_low:
            raise ValueError("rbf_high must be greater than rbf_low")
        if rbf_beta <= 0:
            raise ValueError("rbf_beta must be positive")
        if readout_hidden_dim is not None and (
            isinstance(readout_hidden_dim, bool)
            or not isinstance(readout_hidden_dim, int)
            or readout_hidden_dim < 1
        ):
            raise ValueError("readout_hidden_dim must be a positive integer or None")

        self.num_targets = num_targets
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_rbf = num_rbf
        self.rbf_low = float(rbf_low)
        self.rbf_high = float(rbf_high)
        self.rbf_beta = float(rbf_beta)
        self.eta = float(eta)
        self.max_atomic_number = max_atomic_number
        self.readout_hidden_dim = (
            hidden_dim if readout_hidden_dim is None else readout_hidden_dim
        )

        self.atom_embedding = nn.Embedding(max_atomic_number + 1, hidden_dim)
        self.pair_embedding = self._build_pairs()
        self.radial_basis = GaussianRBF(
            num_rbf, low=rbf_low, high=rbf_high, beta=rbf_beta
        )
        self.interactions = nn.ModuleList(
            self._build_interaction() for _ in range(num_layers)
        )
        self.readout = nn.Sequential(
            nn.Linear((num_layers + 1) * hidden_dim, self.readout_hidden_dim),
            nn.Softplus(beta=1.0, threshold=20),
            nn.Linear(self.readout_hidden_dim, num_targets),
        )

    def _build_pairs(self) -> nn.Module:
        return PairEmbedding(self.hidden_dim, self.max_atomic_number)

    def _build_interaction(self) -> nn.Module:
        return InteractionLayer(self.hidden_dim, self.num_rbf, eta=self.eta)

    def forward(self, batch: Batch) -> Tensor:
        """Return raw graph-level predictions with shape ``[B, T]``."""

        atomic_number, pos, edge_index, graph_batch, num_graphs = spatial_batch(
            batch, "mgcn_edge_index", self.max_atomic_number
        )
        # Unique, loop-free edges within each molecule reach this bound only for a complete graph.
        counts = torch.bincount(graph_batch, minlength=num_graphs)
        if edge_index.shape[1] != (counts * (counts - 1)).sum():
            raise ValueError("batch.mgcn_edge_index must be a complete directed graph")

        source, target = edge_index
        distances = torch.linalg.vector_norm(pos[source] - pos[target], dim=-1)
        rbf = self.radial_basis(distances)

        atom = self.atom_embedding(atomic_number)
        edge = self.pair_embedding(atomic_number[source], atomic_number[target])

        levels = [atom]
        for layer in self.interactions:
            atom, edge = layer(atom, edge, rbf, edge_index)
            levels.append(atom)
        atom_multilevel = torch.cat(levels, dim=-1)

        atom_outputs = self.readout(atom_multilevel)
        return scatter(
            atom_outputs, graph_batch, dim=0, dim_size=num_graphs, reduce="sum"
        )


__all__ = ["MGCN"]
