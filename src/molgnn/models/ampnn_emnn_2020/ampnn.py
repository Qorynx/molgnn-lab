"""Sparse source-faithful Attention GGNN (AMPNN) architecture."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch

from ..base import BaseMolecularModel
from ..contracts import positive_int, typed_edge_batch, validate_dropout
from .layers import GatedGraphGather, SELUFeedForward, vector_attention_aggregate


class AMPNN(BaseMolecularModel):
    """Relation-specific vector attention followed by a tied, bias-free GGNN update."""

    required_batch_fields = ("x", "edge_index", "ampnn_edge_type", "batch")
    native_fields = ("drug_atom_features", "edge_index", "ampnn_edge_type", "batch")

    def __init__(
        self,
        atom_dim: int,
        message_dim: int = 25,
        num_message_passing_steps: int = 3,
        message_hidden_dims: Sequence[int] = (200, 200, 200, 200),
        attention_hidden_dims: Sequence[int] = (200, 200, 200),
        gather_dim: int = 100,
        gather_gate_hidden_dims: Sequence[int] = (100, 100, 100),
        gather_value_hidden_dims: Sequence[int] = (100, 100, 100),
        predictor_hidden_dims: Sequence[int] = (100, 100),
        dropout: float = 0.0,
        num_targets: int = 1,
        num_edge_types: int = 4,
        feature_profile: str = "canonical",
        output_dropout: float | None = None,
    ) -> None:
        super().__init__()
        if feature_profile not in {"canonical", "drug_discovery"}:
            raise ValueError("Unknown AMPNN input profile")
        self.native = feature_profile == "drug_discovery"
        if self.native:
            self.required_batch_fields = self.native_fields
            atom_dim = 75
        for value, name in (
            (atom_dim, "atom_dim"),
            (message_dim, "message_dim"),
            (num_message_passing_steps, "num_message_passing_steps"),
            (gather_dim, "gather_dim"),
            (num_targets, "num_targets"),
            (num_edge_types, "num_edge_types"),
        ):
            positive_int(value, name)
        validate_dropout(dropout)

        self.atom_dim = atom_dim
        self.message_dim = message_dim
        self.num_message_passing_steps = num_message_passing_steps
        self.gather_dim = gather_dim
        self.num_targets = num_targets
        self.num_edge_types = num_edge_types
        self.dropout = float(dropout)

        self.message_networks = nn.ModuleList(
            [
                SELUFeedForward(
                    atom_dim,
                    message_hidden_dims,
                    message_dim,
                    dropout=dropout,
                    bias=False,
                )
                for _ in range(num_edge_types)
            ]
        )
        self.attention_networks = nn.ModuleList(
            [
                SELUFeedForward(
                    atom_dim,
                    attention_hidden_dims,
                    message_dim,
                    dropout=dropout,
                    bias=False,
                )
                for _ in range(num_edge_types)
            ]
        )
        self.gru = nn.GRUCell(message_dim, atom_dim, bias=False)
        self.graph_gather = GatedGraphGather(
            atom_dim,
            atom_dim,
            gather_dim,
            gate_hidden_dims=gather_gate_hidden_dims,
            value_hidden_dims=gather_value_hidden_dims,
            gate_dropout=dropout,
            value_dropout=dropout,
        )
        self.predictor = SELUFeedForward(
            gather_dim,
            predictor_hidden_dims,
            num_targets,
            dropout=dropout if output_dropout is None else output_dropout,
            bias=False,
        )

    def forward(self, batch: Batch) -> Tensor:
        """Return one raw prediction/logit vector for every graph in ``batch``."""

        x, edge_index, edge_type, graph_batch, num_graphs = typed_edge_batch(
            batch, self.required_batch_fields, self.atom_dim, self.num_edge_types
        )
        if not torch.isfinite(x).all():
            raise ValueError("batch.x must contain finite torch.float32 values")
        hidden = x
        for _ in range(self.num_message_passing_steps):
            messages = self._aggregate_messages(hidden, edge_index, edge_type)
            hidden = self.gru(messages, hidden)
        if self.native:
            # The dense source masks padded and degree-zero rows in GraphGather.
            active = torch.bincount(edge_index[0], minlength=x.shape[0]) > 0
            hidden, x, graph_batch = hidden[active], x[active], graph_batch[active]
        graph_embeddings = self.graph_gather(hidden, x, graph_batch, num_graphs)
        return self.predictor(graph_embeddings)

    def _aggregate_messages(
        self, hidden: Tensor, edge_index: Tensor, edge_type: Tensor
    ) -> Tensor:
        """Return target-indexed AMPNN vector-attention messages.

        All relation FFNNs process every source state before the relation
        label selects one result.  This matches the dense reference's masked
        relation branches while keeping the PyG graph sparse.
        """

        source, target = edge_index
        if source.numel() == 0:
            return hidden.new_zeros((hidden.shape[0], self.message_dim))

        source_states = hidden[source]
        embeddings = _select_relation_outputs(
            self.message_networks, source_states, edge_type
        )
        energies = _select_relation_outputs(
            self.attention_networks, source_states, edge_type
        )
        return vector_attention_aggregate(
            embeddings,
            energies,
            target,
            hidden.shape[0],
        )


def _select_relation_outputs(
    networks: nn.ModuleList, source_states: Tensor, edge_type: Tensor
) -> Tensor:
    """Evaluate all source-style relation FFNNs, then select per edge."""

    relation_outputs = torch.stack(
        tuple(network(source_states) for network in networks), dim=1
    )
    edge_positions = torch.arange(edge_type.shape[0], device=edge_type.device)
    return relation_outputs[edge_positions, edge_type]


__all__ = ["AMPNN"]
