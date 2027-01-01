"""Executed MolCLR dense-edge GIN/GCN semantics at revision 3d3bc19."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops


def _with_self_loops(
    x: Tensor, edge_index: Tensor, edge_attr: Tensor
) -> tuple[Tensor, Tensor]:
    edges = add_self_loops(edge_index, num_nodes=x.shape[0])[0]
    tokens = edge_attr.new_zeros(x.shape[0], 2)
    tokens[:, 0] = 4
    return edges, torch.cat((edge_attr, tokens))


class SourceGINConv(MessagePassing):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim), nn.ReLU(), nn.Linear(2 * emb_dim, emb_dim)
        )
        self.edge_embedding1 = nn.Embedding(5, emb_dim)
        self.edge_embedding2 = nn.Embedding(3, emb_dim)
        nn.init.xavier_uniform_(self.edge_embedding1.weight)
        nn.init.xavier_uniform_(self.edge_embedding2.weight)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        edges, tokens = _with_self_loops(x, edge_index, edge_attr)
        embeddings = self.edge_embedding1(tokens[:, 0]) + self.edge_embedding2(
            tokens[:, 1]
        )
        return self.propagate(edges, x=x, edge_attr=embeddings)

    def message(self, x_j: Tensor, edge_attr: Tensor) -> Tensor:
        return x_j + edge_attr

    def update(self, aggr_out: Tensor) -> Tensor:
        return self.mlp(aggr_out)


class SourceGCNConv(MessagePassing):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(emb_dim, emb_dim))
        self.bias = nn.Parameter(torch.empty(emb_dim))
        bound = math.sqrt(6.0 / (2 * emb_dim))
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.zeros_(self.bias)
        self.edge_embedding1 = nn.Embedding(5, 1)
        self.edge_embedding2 = nn.Embedding(3, 1)
        nn.init.xavier_uniform_(self.edge_embedding1.weight)
        nn.init.xavier_uniform_(self.edge_embedding2.weight)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        edges, tokens = _with_self_loops(x, edge_index, edge_attr)
        embeddings = self.edge_embedding1(tokens[:, 0]) + self.edge_embedding2(
            tokens[:, 1]
        )
        # The source computes degree weights but does not use them on this path.
        output = self.propagate(edges, x=x @ self.weight, edge_attr=embeddings)
        return output + self.bias

    def message(self, x_j: Tensor, edge_attr: Tensor) -> Tensor:
        return edge_attr + x_j
