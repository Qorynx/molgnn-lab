"""EGNN with covalent edges and learned coordinate updates."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.nn import global_add_pool
from torch_geometric.utils import scatter

from ..base import BaseMolecularModel
from ..contracts import batch_positions, molecular_batch, positive_int

_COORDS_AGGREGATION_MODES = ("mean", "sum")


class EGCL(nn.Module):
    """Equivariant graph convolution with optional fixed coordinates."""

    def __init__(
        self,
        hidden_dim: int,
        edges_in_d: int = 0,
        act_fn: nn.Module | None = None,
        recurrent: bool = True,
        attention: bool = False,
        normalize: bool = False,
        tanh: bool = False,
        coords_agg: str = "mean",
        dropout: float = 0.0,
        node_attr_dim: int = 0,
        fixed_coordinates: bool = False,
    ) -> None:
        super().__init__()
        positive_int(hidden_dim, "hidden_dim")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if coords_agg not in _COORDS_AGGREGATION_MODES:
            raise ValueError(
                f"coords_agg must be one of {_COORDS_AGGREGATION_MODES}; got {coords_agg!r}"
            )

        if act_fn is None:
            act_fn = nn.SiLU()

        self.hidden_dim = hidden_dim
        self.recurrent = recurrent
        self.attention = attention
        self.normalize = normalize
        self.tanh = tanh
        self.coords_agg = coords_agg
        self.dropout_p = float(dropout)

        edge_input_dim = 2 * hidden_dim + 1 + edges_in_d
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_input_dim, hidden_dim),
            act_fn,
            nn.Linear(hidden_dim, hidden_dim),
            act_fn,
        )

        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + node_attr_dim, hidden_dim),
            act_fn,
            nn.Linear(hidden_dim, hidden_dim),
        )

        coord_layers: list[nn.Module] = [
            nn.Linear(hidden_dim, hidden_dim),
            act_fn,
        ]
        final = nn.Linear(hidden_dim, 1, bias=False)
        torch.nn.init.xavier_uniform_(final.weight, gain=0.001)
        coord_layers.append(final)
        if self.tanh:
            coord_layers.append(nn.Tanh())
        self.coord_mlp = None if fixed_coordinates else nn.Sequential(*coord_layers)

        if self.attention:
            self.att_mlp = nn.Sequential(
                nn.Linear(hidden_dim, 1),
                nn.Sigmoid(),
            )

        self.dropout_layer = (
            nn.Dropout(p=self.dropout_p) if self.dropout_p > 0 else nn.Identity()
        )

    def forward(
        self,
        h: Tensor,
        edge_index: Tensor,
        coord: Tensor,
        edge_attr: Tensor | None = None,
        node_attr: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        source, target = edge_index
        delta = coord[source] - coord[target]
        radial = (delta * delta).sum(dim=-1, keepdim=True)
        if self.normalize:
            delta = delta / (radial.sqrt().detach() + 1.0e-8)

        edge_input = [h[source], h[target], radial]
        if edge_attr is not None:
            edge_input.append(edge_attr)
        messages = self.edge_mlp(torch.cat(edge_input, dim=-1))
        if self.attention:
            messages = messages * self.att_mlp(messages)

        # The reference aggregates both updates into row 0 of edge_index.
        if self.coord_mlp is not None:
            displacement = (delta * self.coord_mlp(messages)).clamp(-100.0, 100.0)
            coord = coord + scatter(
                displacement,
                source,
                dim=0,
                dim_size=coord.shape[0],
                reduce=self.coords_agg,
            )

        context = scatter(messages, source, dim=0, dim_size=h.shape[0], reduce="sum")
        node_input = (h, context) if node_attr is None else (h, context, node_attr)
        update = self.dropout_layer(self.node_mlp(torch.cat(node_input, dim=-1)))
        return (h + update if self.recurrent else update), coord, edge_attr


class EGNN(BaseMolecularModel):
    """Satorras et al. (2021), with sum pooling over atoms."""

    required_batch_fields = ("x", "edge_index", "edge_attr", "pos", "batch")

    def __init__(
        self,
        atom_dim: int,
        bond_dim: int,
        num_targets: int,
        hidden_dim: int = 64,
        n_layers: int = 4,
        attention: bool = False,
        normalize: bool = False,
        tanh: bool = False,
        coords_agg: str = "mean",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        for value, name in (
            (atom_dim, "atom_dim"),
            (bond_dim, "bond_dim"),
            (num_targets, "num_targets"),
            (hidden_dim, "hidden_dim"),
            (n_layers, "n_layers"),
        ):
            positive_int(value, name)
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.atom_dim = atom_dim
        self.bond_dim = bond_dim
        self.num_targets = num_targets
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.attention = attention
        self.normalize = normalize
        self.tanh = tanh
        self.coords_agg = coords_agg
        self.dropout_p = float(dropout)

        self.embedding_in = nn.Linear(atom_dim, hidden_dim)
        self.gcl_layers = nn.ModuleList(
            EGCL(
                hidden_dim=hidden_dim,
                edges_in_d=bond_dim,
                recurrent=True,
                attention=attention,
                normalize=normalize,
                tanh=tanh,
                coords_agg=coords_agg,
                dropout=self.dropout_p,
            )
            for _ in range(n_layers)
        )

        self.node_dec = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.graph_dec = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_targets),
        )
        self.head_dropout = (
            nn.Dropout(p=self.dropout_p) if self.dropout_p > 0 else nn.Identity()
        )

    def forward(self, batch: Batch) -> Tensor:
        """Return raw regression values or binary classification logits."""

        x, edge_index, edge_attr, graph_batch, num_graphs = molecular_batch(
            batch, self.atom_dim, self.bond_dim
        )
        pos = batch_positions(batch, x)

        hidden = self.embedding_in(x)
        for layer in self.gcl_layers:
            hidden, pos, _ = layer(hidden, edge_index, pos, edge_attr)

        pooled = global_add_pool(self.node_dec(hidden), graph_batch, size=num_graphs)
        return self.graph_dec(self.head_dropout(pooled))


__all__ = ["EGCL", "EGNN", "_COORDS_AGGREGATION_MODES"]
