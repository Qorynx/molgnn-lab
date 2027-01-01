"""MV-GNNcross (Ma et al., 2020, arXiv:2005.13607)."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.utils import scatter, to_dense_batch

from ..base import BaseMolecularModel
from ..contracts import molecular_batch, positive_int

_VALID_ENSEMBLE_MODES = ("mean", "sum", "max")


def compute_reverse_edge_index(edge_index: Tensor) -> Tensor:
    """Match directed bonds to their reverse, even when edges are shuffled."""

    source, target = edge_index
    if not source.numel():
        return source

    # Sort both directions by the same pair key without a dense atom-by-atom lookup.
    width = edge_index.max() + 1
    keys, order = (source * width + target).sort(stable=True)
    reversed_keys, reversed_order = (target * width + source).sort(stable=True)
    if not torch.equal(keys, reversed_keys):
        raise ValueError("edge_index must store both directions of every bond")
    reverse = torch.empty_like(order)
    reverse[order] = reversed_order
    return reverse


class SelfAttentionReadout(nn.Module):
    """Per-molecule attention shared across atom and bond views (Eq. 8)."""

    def __init__(
        self,
        hidden_dim: int,
        attn_hidden: int,
        attn_heads: int,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.attn_hidden = attn_hidden
        self.attn_heads = attn_heads

        self.W_att1 = nn.Parameter(torch.empty(attn_hidden, hidden_dim))
        self.W_att2 = nn.Parameter(torch.empty(attn_heads, attn_hidden))
        nn.init.xavier_normal_(self.W_att1)
        nn.init.xavier_normal_(self.W_att2)

    def forward(self, h: Tensor, graph_batch: Tensor, num_graphs: int) -> Tensor:

        h_dense, mask = to_dense_batch(h, graph_batch)
        scores = torch.matmul(self.W_att1, h_dense.transpose(1, 2))
        scores = torch.tanh(scores)
        attn_logits = torch.matmul(self.W_att2, scores)
        attn_logits = attn_logits.masked_fill(~mask.unsqueeze(1), -1.0e9)
        attn = torch.softmax(attn_logits, dim=-1)
        graph_embed = torch.einsum("brn,bnd->brd", attn, h_dense)
        return graph_embed.reshape(num_graphs, self.attn_heads * self.hidden_dim)


class MVGNNCrossHop(nn.Module):
    """Update atoms first, then use their new states for the bond update (Eq. 9)."""

    def __init__(
        self,
        hidden_dim: int,
        atom_dim: int,
        bond_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.hidden_dim = hidden_dim
        self.dropout_p = float(dropout)

        self.W_node = nn.Linear(2 * hidden_dim + bond_dim, hidden_dim, bias=True)
        self.W_edge = nn.Linear(2 * hidden_dim + atom_dim, hidden_dim, bias=True)
        self.act = nn.ReLU()
        self.dropout_layer = (
            nn.Dropout(p=self.dropout_p) if self.dropout_p > 0 else nn.Identity()
        )

    def forward(
        self,
        atom_h: Tensor,
        bond_h: Tensor,
        atom_input: Tensor,
        bond_input: Tensor,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        reverse_edge_index: Tensor,
    ) -> tuple[Tensor, Tensor]:

        src, dst = edge_index
        num_atoms = atom_h.shape[0]

        atom_nei_per_atom = scatter(
            atom_h[src], dst, dim=0, dim_size=num_atoms, reduce="sum"
        )
        # MPNPlusEncoder aggregates bonds incoming to the source atom.
        bond_nei_per_atom = scatter(
            bond_h, dst, dim=0, dim_size=num_atoms, reduce="sum"
        )
        bond_e_per_atom = scatter(
            edge_attr, dst, dim=0, dim_size=num_atoms, reduce="sum"
        )
        atom_nei_fea = scatter(x[src], dst, dim=0, dim_size=num_atoms, reduce="sum")

        node_input = torch.cat(
            (atom_nei_per_atom, bond_nei_per_atom, bond_e_per_atom),
            dim=-1,
        )
        atom_msg = self.W_node(node_input)
        atom_h_new = self.dropout_layer(self.act(atom_input + atom_msg))

        # Use the updated atom states for both the sum and destination subtraction.
        atom_nei_per_atom_new = scatter(
            atom_h_new[src], dst, dim=0, dim_size=num_atoms, reduce="sum"
        )

        # Exclude the reverse bond and its source atom to prevent backtracking.
        bond_nei_excluded = bond_nei_per_atom[src] - bond_h[reverse_edge_index]
        atom_nei_excluded = atom_nei_per_atom_new[src] - atom_h_new[dst]
        atom_nei_fea_excluded = atom_nei_fea[src] - x[dst]

        edge_input = torch.cat(
            (bond_nei_excluded, atom_nei_excluded, atom_nei_fea_excluded),
            dim=-1,
        )
        bond_msg = self.W_edge(edge_input)
        bond_h_new = self.dropout_layer(self.act(bond_input + bond_msg))

        return atom_h_new, bond_h_new


class MVGNNcross(BaseMolecularModel):
    """Share hop weights across depth and ensemble the two readout heads."""

    required_batch_fields = ("x", "edge_index", "edge_attr", "batch")

    def __init__(
        self,
        atom_dim: int,
        bond_dim: int,
        num_targets: int,
        hidden_dim: int = 64,
        depth: int = 3,
        attn_hidden: int = 64,
        attn_heads: int = 1,
        dropout: float = 0.0,
        ensemble: str = "mean",
    ) -> None:
        super().__init__()

        for value, name in (
            (atom_dim, "atom_dim"),
            (bond_dim, "bond_dim"),
            (num_targets, "num_targets"),
            (hidden_dim, "hidden_dim"),
            (depth, "depth"),
            (attn_hidden, "attn_hidden"),
            (attn_heads, "attn_heads"),
        ):
            positive_int(value, name)
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if ensemble not in _VALID_ENSEMBLE_MODES:
            raise ValueError(
                f"ensemble must be one of {_VALID_ENSEMBLE_MODES}; got {ensemble!r}"
            )

        self.atom_dim = atom_dim
        self.bond_dim = bond_dim
        self.num_targets = num_targets
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.attn_hidden = attn_hidden
        self.attn_heads = attn_heads
        self.dropout_p = float(dropout)
        self.ensemble = ensemble

        self.W_atom_in = nn.Linear(atom_dim, hidden_dim)
        self.W_bond_in = nn.Linear(bond_dim, hidden_dim)
        self.W_atom_out = nn.Linear(atom_dim + hidden_dim, hidden_dim)
        self.W_bond_out = nn.Linear(atom_dim + hidden_dim, hidden_dim)
        self.act = nn.ReLU()
        self.dropout_layer = (
            nn.Dropout(p=self.dropout_p) if self.dropout_p > 0 else nn.Identity()
        )

        self.hop = MVGNNCrossHop(hidden_dim, atom_dim, bond_dim, self.dropout_p)

        self.readout = SelfAttentionReadout(hidden_dim, attn_hidden, attn_heads)
        head_in = attn_heads * hidden_dim
        self.head_node = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_targets),
        )
        self.head_edge = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_targets),
        )

    def forward(self, batch: Batch) -> Tensor:

        x, edge_index, edge_attr, graph_batch, num_graphs = molecular_batch(
            batch, self.atom_dim, self.bond_dim
        )
        reverse_edge_index = compute_reverse_edge_index(edge_index)

        # Each residual starts from the input projection, even at later hops.
        atom_input = self.W_atom_in(x)
        bond_input = self.W_bond_in(edge_attr)
        atom_h = self.act(atom_input)
        bond_h = self.act(bond_input)

        for _ in range(self.depth - 1):
            atom_h, bond_h = self.hop(
                atom_h,
                bond_h,
                atom_input,
                bond_input,
                x,
                edge_index,
                edge_attr,
                reverse_edge_index,
            )

        atom_out_nei = scatter(
            atom_h[edge_index[0]],
            edge_index[1],
            dim=0,
            dim_size=x.shape[0],
            reduce="sum",
        )
        atom_out = self.dropout_layer(
            self.act(self.W_atom_out(torch.cat((x, atom_out_nei), dim=-1)))
        )
        bond_out_nei = scatter(
            bond_h,
            edge_index[1],
            dim=0,
            dim_size=x.shape[0],
            reduce="sum",
        )
        bond_out = self.dropout_layer(
            self.act(self.W_bond_out(torch.cat((x, bond_out_nei), dim=-1)))
        )

        graph_atom = self.readout(atom_out, graph_batch, num_graphs)
        graph_edge = self.readout(bond_out, graph_batch, num_graphs)

        pred_atom = self.head_node(graph_atom)
        pred_edge = self.head_edge(graph_edge)
        if self.ensemble == "mean":
            return 0.5 * (pred_atom + pred_edge)
        if self.ensemble == "sum":
            return pred_atom + pred_edge
        return torch.maximum(pred_atom, pred_edge)


__all__ = ["MVGNNcross"]
