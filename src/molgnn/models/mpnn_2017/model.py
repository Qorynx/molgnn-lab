"""Typed-bond MPNN over the project's sparse molecular graph contract."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from ..base import BaseMolecularModel
from ..contracts import (
    nonnegative_int,
    positive_int,
    typed_edge_batch,
)


class TypedEdgeMessage(nn.Module):
    """Aggregate independently parameterized incoming and outgoing messages."""

    def __init__(self, num_edge_types: int, hidden_dim: int) -> None:
        super().__init__()
        positive_int(num_edge_types, "num_edge_types")
        positive_int(hidden_dim, "hidden_dim")
        self.incoming_weights = nn.Parameter(
            torch.empty(num_edge_types, hidden_dim, hidden_dim)
        )
        self.outgoing_weights = nn.Parameter(
            torch.empty(num_edge_types, hidden_dim, hidden_dim)
        )
        self.message_bias = nn.Parameter(torch.empty(2 * hidden_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.incoming_weights)
        nn.init.xavier_uniform_(self.outgoing_weights)
        nn.init.zeros_(self.message_bias)

    def forward(
        self,
        hidden_states: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
    ) -> Tensor:
        """Return one concatenated incoming/outgoing message per node.

        For each sparse edge ``source -> target``, the incoming channel sends
        ``A_in[type] h_source`` to ``target``.  The outgoing channel mirrors
        the legacy directed-adjacency convention by sending
        ``A_out[type] h_target`` to ``source``.
        """

        source, target = edge_index
        incoming_edge_messages = torch.bmm(
            self.incoming_weights[edge_type], hidden_states[source].unsqueeze(-1)
        ).squeeze(-1)
        outgoing_edge_messages = torch.bmm(
            self.outgoing_weights[edge_type], hidden_states[target].unsqueeze(-1)
        ).squeeze(-1)
        incoming = scatter(
            incoming_edge_messages,
            target,
            dim=0,
            dim_size=hidden_states.shape[0],
            reduce="sum",
        )
        outgoing = scatter(
            outgoing_edge_messages,
            source,
            dim=0,
            dim_size=hidden_states.shape[0],
            reduce="sum",
        )
        return torch.cat((incoming, outgoing), dim=-1) + self.message_bias


class GRUUpdate(nn.Module):
    """Bias-free gated update with the source MPNN gate convention."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        positive_int(hidden_dim, "hidden_dim")
        message_dim = 2 * hidden_dim
        self.message_update = nn.Linear(message_dim, hidden_dim, bias=False)
        self.state_update = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.message_reset = nn.Linear(message_dim, hidden_dim, bias=False)
        self.state_reset = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.message_candidate = nn.Linear(message_dim, hidden_dim, bias=False)
        self.state_candidate = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, hidden_states: Tensor, messages: Tensor) -> Tensor:
        """Apply the source update ``(1-z) h + z h_tilde``."""

        update = torch.sigmoid(
            self.message_update(messages) + self.state_update(hidden_states)
        )
        reset = torch.sigmoid(
            self.message_reset(messages) + self.state_reset(hidden_states)
        )
        candidate = torch.tanh(
            self.message_candidate(messages)
            + self.state_candidate(reset * hidden_states)
        )
        return (1 - update) * hidden_states + update * candidate


class GatedGraphReadout(nn.Module):
    """Permutation-invariant gated sum over final node representations."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_hidden_layers: int,
        num_targets: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.gate_network = _FeedForwardNetwork(
            input_dim,
            hidden_dim,
            num_hidden_layers,
            num_targets,
            dropout,
        )
        self.value_network = _FeedForwardNetwork(
            input_dim,
            hidden_dim,
            num_hidden_layers,
            num_targets,
            dropout,
        )

    def forward(
        self, node_states: Tensor, graph_batch: Tensor, num_graphs: int
    ) -> Tensor:
        gate = torch.sigmoid(self.gate_network(node_states))
        values = self.value_network(node_states)
        return scatter(
            gate * values,
            graph_batch,
            dim=0,
            dim_size=num_graphs,
            reduce="sum",
        )


class _FeedForwardNetwork(nn.Module):
    """Source-style ReLU multilayer perceptron with a linear final layer."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_hidden_layers: int,
        output_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.hidden_layers = nn.ModuleList()
        previous_dim = input_dim
        for _ in range(num_hidden_layers):
            self.hidden_layers.append(nn.Linear(previous_dim, hidden_dim))
            previous_dim = hidden_dim
        self.output_layer = nn.Linear(previous_dim, output_dim)
        self.dropout = float(dropout)

    def forward(self, values: Tensor) -> Tensor:
        for layer in self.hidden_layers:
            values = F.relu(layer(values))
            values = F.dropout(values, p=self.dropout, training=self.training)
        return self.output_layer(values)


class MPNN(BaseMolecularModel):
    """A tied typed-bond MPNN with a gated graph-level readout.

    The model consumes sparse directed bonds and their discrete bond-type
    labels.  The bundled transform derives those labels from canonical bond
    features; callers using another featurizer may provide compatible labels
    directly.
    """

    required_batch_fields = ("x", "edge_index", "mpnn_edge_type", "batch")
    edge_index_field, edge_type_field = required_batch_fields[1:3]

    def __init__(
        self,
        atom_dim: int,
        hidden_dim: int = 200,
        num_edge_types: int = 4,
        num_message_passing_steps: int = 6,
        readout_hidden_dim: int = 200,
        readout_num_hidden_layers: int = 1,
        num_targets: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        for value, name in (
            (atom_dim, "atom_dim"),
            (hidden_dim, "hidden_dim"),
            (num_edge_types, "num_edge_types"),
            (num_message_passing_steps, "num_message_passing_steps"),
            (readout_hidden_dim, "readout_hidden_dim"),
            (num_targets, "num_targets"),
        ):
            positive_int(value, name)
        nonnegative_int(readout_num_hidden_layers, "readout_num_hidden_layers")
        if hidden_dim < atom_dim:
            raise ValueError("hidden_dim must be at least atom_dim for zero-padded h0")
        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (float, int))
            or not 0 <= dropout < 1
        ):
            raise ValueError("dropout must be in [0, 1)")

        self.atom_dim = atom_dim
        self.hidden_dim = hidden_dim
        self.num_edge_types = num_edge_types
        self.num_message_passing_steps = num_message_passing_steps
        self.message_function = TypedEdgeMessage(num_edge_types, hidden_dim)
        self.update_function = GRUUpdate(hidden_dim)
        self.graph_readout = GatedGraphReadout(
            hidden_dim + atom_dim,
            readout_hidden_dim,
            readout_num_hidden_layers,
            num_targets,
            float(dropout),
        )

    def forward(self, batch: Batch) -> Tensor:
        """Return raw regression predictions or classification logits."""

        x, edge_index, edge_type, graph_batch, num_graphs = typed_edge_batch(
            batch, self.required_batch_fields, self.atom_dim, self.num_edge_types
        )
        hidden = F.pad(x, (0, self.hidden_dim - self.atom_dim))
        for _ in range(self.num_message_passing_steps):
            messages = self.message_function(hidden, edge_index, edge_type)
            hidden = self.update_function(hidden, messages)
        return self.graph_readout(
            torch.cat((hidden, x), dim=-1), graph_batch, num_graphs
        )


class MPNNDistanceBins3D(MPNN):
    """Typed MPNN over the explicit 3D distance-bin graph contract.

    This preserves the tied GGNN-style message/update/readout topology of
    :class:`MPNN`, but consumes the all-pairs graph derived from supplied
    molecular coordinates. The four covalent relation types and ten
    non-covalent distance bins form a fixed 14-class edge vocabulary.
    """

    required_batch_fields = (
        "x",
        "mpnn_3d_edge_index",
        "mpnn_3d_edge_type",
        "batch",
    )
    edge_index_field, edge_type_field = required_batch_fields[1:3]
    num_distance_bin_edge_types = 14

    def __init__(
        self,
        atom_dim: int,
        hidden_dim: int = 200,
        num_message_passing_steps: int = 6,
        readout_hidden_dim: int = 200,
        readout_num_hidden_layers: int = 1,
        num_targets: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(
            atom_dim=atom_dim,
            hidden_dim=hidden_dim,
            num_edge_types=self.num_distance_bin_edge_types,
            num_message_passing_steps=num_message_passing_steps,
            readout_hidden_dim=readout_hidden_dim,
            readout_num_hidden_layers=readout_num_hidden_layers,
            num_targets=num_targets,
            dropout=dropout,
        )


__all__ = [
    "MPNN",
    "GRUUpdate",
    "GatedGraphReadout",
    "MPNNDistanceBins3D",
    "TypedEdgeMessage",
]
