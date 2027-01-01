"""Cross-dependent DualMPNNPlus from CD-MVGNN commit b48f4cd."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch

from ..base import BaseMolecularModel, ModelTrainingOutput
from ..chemprop_layers import SourceReadout
from ..chemprop_layers import initialize_weights as _initialize
from ..two_view import mean_prediction
from .features import ATOM_DIM, BOND_DIM, PaddedGraph, padded_graph


class CrossEncoder(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        depth: int,
        dropout: float,
        attach_features: bool,
        bias: bool,
    ):
        super().__init__()
        self.depth = depth
        self.attach_features = attach_features
        self.dropout = nn.Dropout(dropout)
        self.W_nin = nn.Linear(ATOM_DIM, hidden_dim, bias=bias)
        self.W_ein = nn.Linear(BOND_DIM, hidden_dim, bias=bias)
        self.W_node = nn.Linear(
            2 * hidden_dim + (BOND_DIM if attach_features else 0), hidden_dim, bias=bias
        )
        self.W_edge = nn.Linear(
            2 * hidden_dim + (ATOM_DIM if attach_features else 0), hidden_dim, bias=bias
        )
        self.W_nout = nn.Linear(ATOM_DIM + hidden_dim, hidden_dim)
        self.W_eout = nn.Linear(ATOM_DIM + hidden_dim, hidden_dim)

    def forward(self, graph: PaddedGraph) -> tuple[Tensor, Tensor]:
        atom_input, bond_input = self.W_nin(graph.atoms), self.W_ein(graph.bonds)
        atoms, bonds = F.relu(atom_input), F.relu(bond_input)
        for _ in range(self.depth - 1):
            atom_neighbors = [atoms[graph.a2a].sum(1), bonds[graph.a2b].sum(1)]
            if self.attach_features:
                atom_neighbors.append(graph.bonds[graph.a2b].sum(1))
            atoms = self.dropout(
                F.relu(atom_input + self.W_node(torch.cat(atom_neighbors, dim=1)))
            )
            # The bond update consumes the newly updated atom state.
            bond_neighbors = [bonds[graph.a2b].sum(1), atoms[graph.a2a].sum(1)]
            reverse = [bonds[graph.b2revb], atoms[graph.b2a[graph.b2revb]]]
            if self.attach_features:
                bond_neighbors.append(graph.atoms[graph.a2a].sum(1))
                reverse.append(graph.atoms[graph.b2a[graph.b2revb]])
            message = torch.cat(bond_neighbors, dim=1)[graph.b2a] - torch.cat(
                reverse, dim=1
            )
            bonds = self.dropout(F.relu(bond_input + self.W_edge(message)))
        atoms = self.dropout(
            F.relu(
                self.W_nout(torch.cat((graph.atoms, atoms[graph.a2a].sum(1)), dim=1))
            )
        )
        bonds = self.dropout(
            F.relu(
                self.W_eout(torch.cat((graph.atoms, bonds[graph.a2b].sum(1)), dim=1))
            )
        )
        return atoms, bonds


class SourceEncoders(nn.Module):
    def __init__(self, encoder: CrossEncoder, readout: SourceReadout):
        super().__init__()
        self.encoder = encoder
        self.readout = readout

    def forward(
        self, graph: PaddedGraph, descriptors: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        atoms, bonds = self.encoder(graph)
        edge_vector = self.readout(bonds, graph.scope)
        atom_vector = self.readout(atoms, graph.scope)
        if descriptors is not None:
            edge_vector = torch.cat((edge_vector, descriptors), dim=1)
            atom_vector = torch.cat((atom_vector, descriptors), dim=1)
        return edge_vector, atom_vector


def _head(
    input_dim: int, hidden_dim: int, layers: int, num_targets: int, dropout: float
) -> nn.Sequential:
    modules: list[nn.Module] = [nn.Dropout(dropout)]
    if layers == 1:
        modules.append(nn.Linear(input_dim, num_targets))
    else:
        modules.append(nn.Linear(input_dim, hidden_dim))
        for _ in range(layers - 2):
            modules.extend(
                (nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
            )
        modules.extend(
            (nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, num_targets))
        )
    return nn.Sequential(*modules)


class SourceMVGNNcross(BaseMolecularModel):
    @staticmethod
    def depends_on_batch(parameters) -> bool:
        # Encoder bias makes the zero padding row contribute once per missing neighbor.
        return bool(parameters.get("bias", False))

    required_batch_fields = (
        "mvgnn_x",
        "mvgnn_edge_attr",
        "edge_index",
        "reverse_edge_index",
        "batch",
    )

    def __init__(
        self,
        num_targets: int,
        hidden_dim: int = 200,
        depth: int = 3,
        dropout: float = 0.0,
        bias: bool = False,
        attach_features: bool = True,
        self_attention: bool = False,
        attn_hidden: int = 4,
        attn_out: int = 128,
        ffn_hidden_dim: int = 200,
        ffn_num_layers: int = 2,
        descriptor_dim: int = 0,
        classification: bool = False,
    ) -> None:
        super().__init__()
        dimensions = (
            num_targets,
            hidden_dim,
            depth,
            attn_hidden,
            attn_out,
            ffn_hidden_dim,
            ffn_num_layers,
        )
        if any(type(value) is not int or value < 1 for value in dimensions):
            raise ValueError(
                "CD-MVGNN layer dimensions and depth must be positive integers"
            )
        if not 0 <= dropout < 1 or descriptor_dim not in (0, 200):
            raise ValueError(
                "CD-MVGNN requires dropout in [0,1) and descriptor_dim 0 or 200"
            )
        self.classification = classification
        self.descriptor_dim = descriptor_dim
        self.encoders = SourceEncoders(
            CrossEncoder(hidden_dim, depth, dropout, attach_features, bias),
            SourceReadout(hidden_dim, self_attention, attn_hidden, attn_out),
        )
        input_dim = hidden_dim * (attn_out if self_attention else 1) + descriptor_dim
        self.mol_atom_ffn = _head(
            input_dim, ffn_hidden_dim, ffn_num_layers, num_targets, dropout
        )
        self.mol_bond_ffn = _head(
            input_dim, ffn_hidden_dim, ffn_num_layers, num_targets, dropout
        )
        _initialize(self)
        # run_training.py reinitializes the two heads after build_model().
        _initialize(self.mol_atom_ffn)
        _initialize(self.mol_bond_ffn)

    def head_predictions(self, batch: Batch) -> tuple[Tensor, Tensor]:
        graph = padded_graph(batch)
        descriptors = None
        if self.descriptor_dim:
            descriptors = getattr(batch, "mvgnn_descriptors", None)
            if not isinstance(descriptors, Tensor) or descriptors.shape != (
                len(graph.scope),
                self.descriptor_dim,
            ):
                raise ValueError(
                    "CD-MVGNN requires 200 normalized RDKit descriptors per molecule"
                )
            if not torch.isfinite(descriptors).all():
                raise ValueError("CD-MVGNN descriptors must be finite")
        edge_vector, atom_vector = self.encoders(graph, descriptors)
        return self.mol_atom_ffn(edge_vector), self.mol_bond_ffn(atom_vector)

    def _prediction(self, heads: tuple[Tensor, Tensor]) -> Tensor:
        return mean_prediction(heads, classification=self.classification)

    def forward(self, batch: Batch) -> Tensor:
        return self._prediction(self.head_predictions(batch))

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        heads = self.head_predictions(batch)
        return ModelTrainingOutput(
            self._prediction(heads), components={"view_0": heads[0], "view_1": heads[1]}
        )
