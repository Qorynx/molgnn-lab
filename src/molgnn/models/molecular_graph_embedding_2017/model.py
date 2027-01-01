"""Coley et al. 2017 graph convolution and learned fingerprint model."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from ..base import BaseMolecularModel
from ..contracts import molecular_batch, positive_int


class ColeyGraphConv(nn.Module):
    """One self-inclusive atom/bond update from the 2017 architecture."""

    def __init__(self, input_dim: int, output_dim: int, bond_dim: int = 8) -> None:
        super().__init__()
        positive_int(input_dim, "input_dim")
        positive_int(output_dim, "output_dim")
        positive_int(bond_dim, "bond_dim")
        self.atom_linear = nn.Linear(input_dim, output_dim)
        self.bond_linear = nn.Linear(bond_dim, output_dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.atom_linear.weight)
        nn.init.zeros_(self.atom_linear.bias)
        nn.init.xavier_uniform_(self.bond_linear.weight)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        source, target = edge_index
        atom_values = self.atom_linear(x)
        atom_aggregate = atom_values + scatter(
            atom_values[source], target, dim=0, dim_size=x.shape[0], reduce="sum"
        )
        bond_aggregate = scatter(
            self.bond_linear(edge_attr),
            target,
            dim=0,
            dim_size=x.shape[0],
            reduce="sum",
        )
        return torch.tanh(atom_aggregate + bond_aggregate)


class MolecularGraphEmbedding(BaseMolecularModel):
    """Radius-wise learned molecular fingerprint followed by a tanh predictor."""

    required_batch_fields = ("mge_x", "edge_index", "mge_edge_attr", "batch")

    def __init__(
        self,
        depth: int = 5,
        message_dim: int = 32,
        fingerprint_dim: int = 512,
        predictor_hidden_dim: int = 50,
        dropout: float = 0.0,
        num_targets: int = 1,
        input_atom_dim: int = 32,
        input_bond_dim: int = 8,
        predictor_second_dim: int | None = None,
    ) -> None:
        super().__init__()
        for value, name in (
            (depth, "depth"),
            (message_dim, "message_dim"),
            (fingerprint_dim, "fingerprint_dim"),
            (predictor_hidden_dim, "predictor_hidden_dim"),
            (num_targets, "num_targets"),
            (input_atom_dim, "input_atom_dim"),
            (input_bond_dim, "input_bond_dim"),
        ):
            positive_int(value, name)
        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (float, int))
            or not 0 <= dropout < 1
        ):
            raise ValueError("dropout must be in [0, 1)")

        self.depth = depth
        self.dropout = float(dropout)
        self.fingerprint_dim = fingerprint_dim
        self.input_atom_dim = input_atom_dim
        self.input_bond_dim = input_bond_dim
        state_dims = [input_atom_dim] + [message_dim] * depth
        self.convolutions = nn.ModuleList(
            [
                ColeyGraphConv(state_dims[layer], message_dim, input_bond_dim)
                for layer in range(depth)
            ]
        )
        self.fingerprint_projections = nn.ModuleList(
            [nn.Linear(state_dim, fingerprint_dim) for state_dim in state_dims]
        )
        self.hidden = nn.Linear(fingerprint_dim, predictor_hidden_dim)
        self.second_hidden = None
        if predictor_second_dim is not None:
            positive_int(predictor_second_dim, "predictor_second_dim")
            self.second_hidden = nn.Linear(predictor_hidden_dim, predictor_second_dim)
        self.predictor = nn.Linear(
            predictor_second_dim or predictor_hidden_dim, num_targets
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for convolution in self.convolutions:
            convolution.reset_parameters()
        for projection in self.fingerprint_projections:
            _reset_linear(projection)
        _reset_linear(self.hidden)
        if self.second_hidden is not None:
            _reset_linear(self.second_hidden)
        _reset_linear(self.predictor)

    def forward(self, batch: Batch) -> Tensor:
        """Return raw regression predictions or classification logits."""

        fingerprint = self.fingerprint(batch)
        hidden = torch.tanh(self.hidden(fingerprint))
        if self.second_hidden is not None:
            hidden = torch.tanh(self.second_hidden(hidden))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.predictor(hidden)

    def fingerprint(self, batch: Batch) -> Tensor:
        """Return the atom- and depth-summed learned molecular fingerprint."""

        x, edge_index, edge_attr, graph_batch, num_graphs = molecular_batch(
            batch,
            self.input_atom_dim,
            self.input_bond_dim,
            fields=self.required_batch_fields,
        )
        fingerprint = x.new_zeros((num_graphs, self.fingerprint_dim))
        for depth, projection in enumerate(self.fingerprint_projections):
            atom_fingerprints = torch.softmax(projection(x), dim=-1)
            fingerprint = fingerprint + scatter(
                atom_fingerprints,
                graph_batch,
                dim=0,
                dim_size=num_graphs,
                reduce="sum",
            )
            if depth < self.depth:
                convolution = self.convolutions[depth]
                x = convolution(x, edge_index, edge_attr)
        return fingerprint


def _reset_linear(layer: nn.Linear) -> None:
    nn.init.xavier_uniform_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


__all__ = ["ColeyGraphConv", "MolecularGraphEmbedding"]
