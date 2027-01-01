"""Chemprop 2024 directed bond message passing over sparse PyG batches."""

from __future__ import annotations

import math
from itertools import pairwise

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import global_add_pool, global_mean_pool
from torch_geometric.utils import scatter

from ..base import BaseMolecularModel
from ..contracts import molecular_batch, positive_int, reverse_edges


class DMPNN(BaseMolecularModel):
    """Bond-centric D-MPNN with reverse-edge exclusion and a raw-output FFN.

    ``mean`` is the aggregation default stated in the 2024 Chemprop paper.
    Chemprop 2.2.3's CLI instead defaults to ``norm`` with
    ``aggregation_norm=100``; that executable preset remains available here
    without changing the directed-bond encoder.
    """

    required_batch_fields = (
        "x",
        "edge_index",
        "edge_attr",
        "reverse_edge_index",
        "batch",
    )

    def __init__(
        self,
        atom_dim: int,
        bond_dim: int,
        hidden_dim: int = 300,
        depth: int = 3,
        dropout: float = 0.0,
        bias: bool = False,
        aggregation: str = "mean",
        aggregation_norm: float = 100.0,
        ffn_hidden_dim: int = 300,
        ffn_num_hidden_layers: int = 1,
        batch_norm: bool = False,
        num_targets: int = 1,
        feature_profile: str = "canonical",
    ) -> None:
        super().__init__()
        if feature_profile != "canonical":
            from .features import FEATURE_DIMS

            if feature_profile not in FEATURE_DIMS:
                raise ValueError("feature_profile must be canonical, v1, or v2")
            atom_dim, bond_dim = FEATURE_DIMS[feature_profile], 14
        self.feature_profile = feature_profile
        for value, name in (
            (atom_dim, "atom_dim"),
            (bond_dim, "bond_dim"),
            (hidden_dim, "hidden_dim"),
            (depth, "depth"),
            (ffn_hidden_dim, "ffn_hidden_dim"),
            (ffn_num_hidden_layers, "ffn_num_hidden_layers"),
            (num_targets, "num_targets"),
        ):
            positive_int(value, name)
        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (float, int))
            or not 0 <= dropout < 1
        ):
            raise ValueError("dropout must be in [0, 1)")
        if not isinstance(bias, bool):
            raise ValueError("bias must be a boolean")
        if not isinstance(batch_norm, bool):
            raise ValueError("batch_norm must be a boolean")
        if aggregation not in {"mean", "sum", "norm"}:
            raise ValueError("aggregation must be one of: mean, sum, norm")
        if (
            isinstance(aggregation_norm, bool)
            or not isinstance(aggregation_norm, (float, int))
            or not math.isfinite(float(aggregation_norm))
            or aggregation_norm <= 0
        ):
            raise ValueError("aggregation_norm must be a positive finite number")

        self.atom_dim = atom_dim
        self.bond_dim = bond_dim
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.dropout = float(dropout)
        self.aggregation = aggregation
        self.aggregation_norm = float(aggregation_norm)

        self.W_i = nn.Linear(atom_dim + bond_dim, hidden_dim, bias=bias)
        self.W_h = nn.Linear(hidden_dim, hidden_dim, bias=bias)
        self.W_o = nn.Linear(atom_dim + hidden_dim, hidden_dim)
        self.batch_norm = nn.BatchNorm1d(hidden_dim) if batch_norm else nn.Identity()

        dimensions = (
            [hidden_dim] + [ffn_hidden_dim] * ffn_num_hidden_layers + [num_targets]
        )
        self.ffn_layers = nn.ModuleList(
            [
                nn.Linear(input_dim, output_dim)
                for input_dim, output_dim in pairwise(dimensions)
            ]
        )

    def forward(self, batch: Batch) -> Tensor:
        """Return raw regression predictions or classification logits."""

        hidden = self.fingerprint(batch)
        for layer in self.ffn_layers[:-1]:
            hidden = F.dropout(
                F.relu(layer(hidden)), p=self.dropout, training=self.training
            )
        return self.ffn_layers[-1](hidden)

    def fingerprint(self, batch: Batch) -> Tensor:
        """Return graph embeddings before the feed-forward predictor."""

        fields = (
            ("x", "edge_index", "edge_attr", "batch")
            if self.feature_profile == "canonical"
            else ("dmpnn_x", "edge_index", "dmpnn_edge_attr", "batch")
        )
        x, edge_index, edge_attr, graph_batch, num_graphs = molecular_batch(
            batch, self.atom_dim, self.bond_dim, fields=fields, finite_float32=False
        )
        if x.dtype != torch.float32 or edge_attr.dtype != torch.float32:
            raise ValueError(
                "batch.x and batch.edge_attr must have dtype torch.float32"
            )
        reverse_edge_index = reverse_edges(batch, edge_index)

        source, target = edge_index
        edge_initial = self.W_i(torch.cat((x[source], edge_attr), dim=-1))
        edge_hidden = F.relu(edge_initial)

        for _ in range(1, self.depth):
            incoming = scatter(
                edge_hidden,
                target,
                dim=0,
                dim_size=x.shape[0],
                reduce="sum",
            )
            message = incoming[source] - edge_hidden[reverse_edge_index]
            edge_hidden = F.dropout(
                F.relu(edge_initial + self.W_h(message)),
                p=self.dropout,
                training=self.training,
            )

        incoming = scatter(
            edge_hidden,
            target,
            dim=0,
            dim_size=x.shape[0],
            reduce="sum",
        )
        atom_hidden = F.dropout(
            F.relu(self.W_o(torch.cat((x, incoming), dim=-1))),
            p=self.dropout,
            training=self.training,
        )
        if self.aggregation == "mean":
            graph_hidden = global_mean_pool(atom_hidden, graph_batch, size=num_graphs)
        else:
            graph_hidden = global_add_pool(atom_hidden, graph_batch, size=num_graphs)
            if self.aggregation == "norm":
                graph_hidden = graph_hidden / self.aggregation_norm
        return self._apply_batch_norm(graph_hidden)

    def _apply_batch_norm(self, hidden: Tensor) -> Tensor:
        if not isinstance(self.batch_norm, nn.BatchNorm1d):
            return hidden
        if self.feature_profile != "canonical":
            return self.batch_norm(hidden)
        if self.training and hidden.shape[0] == 1:
            return F.batch_norm(
                hidden,
                self.batch_norm.running_mean,
                self.batch_norm.running_var,
                self.batch_norm.weight,
                self.batch_norm.bias,
                training=False,
                eps=self.batch_norm.eps,
            )
        return self.batch_norm(hidden)


__all__ = ["DMPNN"]
