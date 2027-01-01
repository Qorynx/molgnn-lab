"""Legacy supervised MolCLR adaptations using canonical continuous features.

This profile keeps its historical linear feature projections, normalized GCN,
256-wide readout and shared multitarget head. These differ from the executed
MolCLR source. The categorical encoder, original head and checkpoint transfer
are implemented separately in ``native.py`` and selected by source profiles.
"""

from __future__ import annotations

import math
from abc import ABC
from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import (
    MessagePassing,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)
from torch_geometric.utils import add_self_loops, degree

from ..base import BaseMolecularModel
from ..contracts import molecular_batch, positive_int


class GINEConv(MessagePassing):
    """MolCLR GIN with additive edge features and zero bond features for self-loops."""

    def __init__(self, emb_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.edge_dim = edge_dim
        self.edge_embedding = nn.Linear(edge_dim, emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim),
            nn.ReLU(inplace=True),
            nn.Linear(2 * emb_dim, emb_dim),
        )

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        edge_index = add_self_loops(edge_index, num_nodes=x.size(0))[0]
        self_loop_attr = torch.zeros(
            x.size(0), self.edge_dim, dtype=edge_attr.dtype, device=edge_attr.device
        )
        edge_attr = torch.cat([edge_attr, self_loop_attr], dim=0)
        edge_embeddings = self.edge_embedding(edge_attr)
        return self.propagate(edge_index, x=x, edge_attr=edge_embeddings)

    def message(self, x_j: Tensor, edge_attr: Tensor) -> Tensor:
        return x_j + edge_attr

    def update(self, aggr_out: Tensor) -> Tensor:
        return self.mlp(aggr_out)


class GCNConv(MessagePassing):
    """Normalize MolCLR messages by degree and incorporate bond features."""

    def __init__(self, emb_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.edge_dim = edge_dim
        self.weight = nn.Parameter(torch.empty(emb_dim, emb_dim))
        self.bias = nn.Parameter(torch.empty(emb_dim))
        self.edge_embedding = nn.Linear(edge_dim, emb_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        stdv = math.sqrt(6.0 / (self.emb_dim + self.emb_dim))
        self.weight.data.uniform_(-stdv, stdv)
        self.bias.data.fill_(0)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        edge_index = add_self_loops(edge_index, num_nodes=x.size(0))[0]
        self_loop_attr = torch.zeros(
            x.size(0), self.edge_dim, dtype=edge_attr.dtype, device=edge_attr.device
        )
        edge_attr = torch.cat([edge_attr, self_loop_attr], dim=0)
        edge_embeddings = self.edge_embedding(edge_attr)
        edge_index, edge_weight = self.gcn_norm(edge_index, x.size(0))
        x = x @ self.weight
        out = self.propagate(
            edge_index, x=x, edge_attr=edge_embeddings, edge_weight=edge_weight
        )
        return out + self.bias

    def gcn_norm(self, edge_index: Tensor, num_nodes: int) -> tuple[Tensor, Tensor]:
        """Return ``(edge_index, norm)`` with symmetric degree normalization."""
        row, col = edge_index
        deg = degree(col, num_nodes=num_nodes)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0
        edge_weight = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        return edge_index, edge_weight

    def message(self, x_j: Tensor, edge_attr: Tensor, edge_weight: Tensor) -> Tensor:
        return edge_weight.view(-1, 1) * (x_j + edge_attr)


_POOL_FUNCTIONS: dict[str, Callable[..., Tensor]] = {
    "mean": global_mean_pool,
    "add": global_add_pool,
    "max": global_max_pool,
}
_POOLS = ("mean", "add", "max")


class _MolCLRBase(BaseMolecularModel, ABC):
    """Shared wrapper around the MolCLR encoder + prediction head.

    The two public variants (``MolCLRGIN``, ``MolCLRGCN``) differ only in the
    message-passing layer they stack; everything else — atom projection, five
    conv blocks, inner-loop dropout schedule, pooling, and prediction head —
    is identical and lives here.
    """

    required_batch_fields = ("x", "edge_index", "edge_attr", "batch")

    def __init__(
        self,
        atom_dim: int,
        bond_dim: int,
        num_targets: int,
        emb_dim: int = 300,
        feat_dim: int = 256,
        num_layer: int = 5,
        drop_ratio: float = 0.0,
        pool: str = "mean",
    ) -> None:
        super().__init__()

        for value, name in (
            (atom_dim, "atom_dim"),
            (bond_dim, "bond_dim"),
            (num_targets, "num_targets"),
            (emb_dim, "emb_dim"),
            (feat_dim, "feat_dim"),
            (num_layer, "num_layer"),
        ):
            positive_int(value, name)
        if pool not in _POOLS:
            raise ValueError(f"pool must be one of {'|'.join(_POOLS)}; got {pool!r}")
        if (
            isinstance(drop_ratio, bool)
            or not isinstance(drop_ratio, (float, int))
            or not 0 <= drop_ratio < 1
        ):
            raise ValueError("drop_ratio must be in [0, 1)")

        self.atom_dim = atom_dim
        self.bond_dim = bond_dim
        self.num_targets = num_targets
        self.emb_dim = emb_dim
        self.feat_dim = feat_dim
        self.num_layer = num_layer
        self.drop_ratio = float(drop_ratio)

        # Canonical continuous features use projections in place of categorical embedding tables.
        self.atom_proj = nn.Linear(atom_dim, emb_dim)
        self.convs = nn.ModuleList(
            [self._conv_class(emb_dim, self.bond_dim) for _ in range(num_layer)]
        )
        self.batch_norms = nn.ModuleList(
            [nn.BatchNorm1d(emb_dim) for _ in range(num_layer)]
        )
        self.pool = _POOL_FUNCTIONS[pool]
        self.feat_lin = nn.Linear(emb_dim, feat_dim)
        self.pred_head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(self.drop_ratio),
            nn.Linear(feat_dim, num_targets),
        )

    def forward(self, batch: Batch) -> Tensor:
        """Return raw regression values or binary classification logits."""

        x, edge_index, edge_attr, graph_batch, _num_graphs = molecular_batch(
            batch, self.atom_dim, self.bond_dim, allow_self_loops=True
        )

        h = self.atom_proj(x)
        h = self._apply_message_passing(h, edge_index, edge_attr)
        h = self.pool(h, graph_batch)
        h = self.feat_lin(h)
        return self.pred_head(h)

    def _apply_message_passing(
        self, x: Tensor, edge_index: Tensor, edge_attr: Tensor
    ) -> Tensor:
        """Run the shared conv -> batch-norm -> dropout loop.

        Mirrors the upstream fine-tuning schedule: the last layer skips ReLU
        (dropout only), every earlier layer applies ReLU before dropout.
        """
        h = x
        for layer in range(self.num_layer):
            h = self.convs[layer](h, edge_index, edge_attr)
            h = self.batch_norms[layer](h)
            if layer == self.num_layer - 1:
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)
        return h


class MolCLRGIN(_MolCLRBase):
    """MolCLR's GIN backbone (Hu et al. GINEConv) for supervised fine-tuning."""

    _conv_class = GINEConv


class MolCLRGCN(_MolCLRBase):
    """MolCLR's GCN backbone (custom normalized GCNConv) for supervised fine-tuning."""

    _conv_class = GCNConv


__all__ = ["GCNConv", "GINEConv", "MolCLRGCN", "MolCLRGIN"]
