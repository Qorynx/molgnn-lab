"""Architecture-only ResGAT 2024 molecular property predictor."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import Parameter
from torch.nn import functional as F
from torch.nn.init import _calculate_fan_in_and_fan_out, zeros_
from torch_geometric.data import Batch
from torch_geometric.nn import GATConv, global_max_pool
from torch_geometric.nn.conv.message_passing import MessagePassing
from torch_geometric.typing import Adj, OptTensor
from torch_geometric.utils import softmax as pyg_softmax

from ..base import BaseMolecularModel
from ..contracts import molecular_batch, positive_int


def _glorot(tensor: Tensor | None) -> None:
    """In-place Xavier-uniform initialization (matches PyG's ``glorot_`` helper)."""

    if tensor is None:
        return
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    bound = math.sqrt(6.0 / (fan_in + fan_out))
    with torch.no_grad():
        tensor.uniform_(-bound, bound)


def _zeros(tensor: Tensor | None) -> None:
    """In-place zero initialization."""

    if tensor is None:
        return
    zeros_(tensor)


class GATEConv(MessagePassing):
    """Single-head attention with the source edge-feature projection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        edge_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(aggr="add", node_dim=0)
        positive_int(in_channels, "in_channels")
        positive_int(out_channels, "out_channels")
        positive_int(edge_dim, "edge_dim")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.dropout = float(dropout)
        self.att_l = Parameter(torch.empty(1, out_channels))
        self.att_r = Parameter(torch.empty(1, in_channels))
        self.lin1 = nn.Linear(in_channels + edge_dim, out_channels, bias=False)
        self.lin2 = nn.Linear(out_channels, out_channels, bias=False)
        self.bias = Parameter(torch.empty(out_channels))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _glorot(self.att_l)
        _glorot(self.att_r)
        _glorot(self.lin1.weight)
        _glorot(self.lin2.weight)
        _zeros(self.bias)

    def forward(self, x: Tensor, edge_index: Adj, edge_attr: Tensor) -> Tensor:
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        out = out + self.bias
        return out

    def message(
        self,
        x_j: Tensor,
        x_i: Tensor,
        edge_attr: Tensor,
        index: Tensor,
        ptr: OptTensor,
        size_i: int | None,
    ) -> Tensor:
        x_j = F.leaky_relu_(self.lin1(torch.cat([x_j, edge_attr], dim=-1)))
        alpha_j = (x_j * self.att_l).sum(dim=-1)
        alpha_i = (x_i * self.att_r).sum(dim=-1)
        alpha = alpha_j + alpha_i
        alpha = F.leaky_relu_(alpha)
        alpha = pyg_softmax(alpha, index, ptr, size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return self.lin2(x_j) * alpha.unsqueeze(-1)


class ResGATBlock(nn.Module):
    """Two ``GATConv`` layers with ReLU between, consuming bond features.

    Mirrors ``models.basic_block.py::BasicBlock`` from the upstream 2023-ResGAT
    paper. Uses PyG's standard ``GATConv`` (same as upstream).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        edge_dim: int,
    ) -> None:
        super().__init__()

        positive_int(in_dim, "in_dim")
        positive_int(out_dim, "out_dim")
        positive_int(edge_dim, "edge_dim")

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.edge_dim = edge_dim

        self.conv1 = GATConv(in_dim, out_dim, edge_dim=edge_dim)
        self.conv2 = GATConv(out_dim, out_dim, edge_dim=edge_dim)
        self.relu = nn.ReLU()

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        out = self.relu(self.conv1(x, edge_index, edge_attr))
        out = self.relu(self.conv2(out, edge_index, edge_attr))
        return out


class _PredictionHead(nn.Module):
    """One task-specific head with profile-dependent second activation."""

    def __init__(self, input_dim: int, activate_second: bool = True) -> None:
        super().__init__()
        self.activate_second = activate_second
        hidden_dim = input_dim // 2
        self.fc1 = nn.Linear(input_dim, input_dim)
        self.fc2 = nn.Linear(input_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, graph_repr: Tensor) -> Tensor:
        hidden = F.relu(self.fc1(graph_repr))
        hidden = self.fc2(hidden)
        return self.out(F.relu(hidden) if self.activate_second else hidden)


class ResGAT(BaseMolecularModel):
    """Residual graph attention with a projection between blocks of different widths."""

    required_batch_fields = ("x", "edge_index", "edge_attr", "batch")
    shortcut_slope = 0.2
    activate_second = True

    def __init__(
        self,
        atom_dim: int,
        bond_dim: int,
        num_targets: int,
        hidden_dim: int = 64,
        num_blocks: tuple[int, ...] = (2, 2, 2),
        embed_sizes: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()

        if len(num_blocks) == 0:
            raise ValueError("num_blocks must be a non-empty tuple")
        for value, name in (
            (atom_dim, "atom_dim"),
            (bond_dim, "bond_dim"),
            (num_targets, "num_targets"),
            (hidden_dim, "hidden_dim"),
        ):
            positive_int(value, name)
        for n in num_blocks:
            positive_int(n, "num_blocks entry")
        if embed_sizes is None:
            embed_sizes = (hidden_dim,) * len(num_blocks)
        if len(embed_sizes) != len(num_blocks):
            raise ValueError("embed_sizes must have the same length as num_blocks")
        for v in embed_sizes:
            positive_int(v, "embed_sizes entry")
        if embed_sizes[-1] < 2:
            raise ValueError("the final embed_sizes entry must be at least 2")

        self.atom_dim = atom_dim
        self.bond_dim = bond_dim
        self.num_targets = num_targets
        self.hidden_dim = hidden_dim
        self.num_blocks = tuple(num_blocks)
        self.embed_sizes = tuple(embed_sizes)

        # Input projection: custom GATEConv (matches upstream; fuses edge features
        # into the projection instead of treating them as an attention modulation).
        self.input_conv = GATEConv(atom_dim, hidden_dim, edge_dim=bond_dim)

        # Build block sets and their shortcuts.  Shortcut uses PyG GATConv with
        # ``add_self_loops=False`` to match the upstream configuration.
        self.block_sets = nn.ModuleList()
        self.shortcut_gats = nn.ModuleList()
        prev_dim = hidden_dim
        for num_blk, out_dim in zip(num_blocks, embed_sizes, strict=True):
            blocks = nn.ModuleList()
            for blk_idx in range(num_blk):
                in_blk = prev_dim if blk_idx == 0 else out_dim
                blocks.append(
                    ResGATBlock(
                        in_blk,
                        out_dim,
                        edge_dim=bond_dim,
                    )
                )
            self.block_sets.append(blocks)
            if prev_dim != out_dim:
                self.shortcut_gats.append(
                    GATConv(
                        prev_dim,
                        out_dim,
                        edge_dim=bond_dim,
                        add_self_loops=False,
                        negative_slope=self.shortcut_slope,
                    )
                )
            else:
                self.shortcut_gats.append(nn.Identity())
            prev_dim = out_dim

        self.relu = nn.ReLU()

        final_dim = embed_sizes[-1]
        self.task_heads = nn.ModuleList(
            _PredictionHead(final_dim, self.activate_second) for _ in range(num_targets)
        )

    def forward(self, batch: Batch) -> Tensor:
        """Return raw regression values or binary classification logits."""

        x, edge_index, edge_attr, graph_batch, num_graphs = molecular_batch(
            batch,
            self.atom_dim,
            self.bond_dim,
            fields=self.required_batch_fields,
            allow_self_loops=True,
        )

        x = self.relu(self.input_conv(x, edge_index, edge_attr))
        for blocks, shortcut in zip(self.block_sets, self.shortcut_gats, strict=True):
            for blk_idx, block in enumerate(blocks):
                residual = (
                    shortcut(x, edge_index, edge_attr)
                    if blk_idx == 0 and not isinstance(shortcut, nn.Identity)
                    else x
                )
                x = self.relu(residual + block(x, edge_index, edge_attr))

        graph_repr = global_max_pool(x, graph_batch, size=num_graphs)
        return torch.cat([head(graph_repr) for head in self.task_heads], dim=-1)


__all__ = ["GATEConv", "ResGAT", "ResGATBlock"]
