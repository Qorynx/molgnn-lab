"""Molecule Attention Transformer (Maziarka et al., 2020, arXiv:2002.08264)."""

from __future__ import annotations

import copy
import warnings

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_adj, to_dense_batch

from ..base import BaseMolecularModel
from ..contracts import batch_positions, molecular_batch, positive_int
from .layers import (
    _AGGREGATION_MODES,
    EncoderLayer,
    LayerNorm,
    MoleculeMultiHeadAttention,
    PositionwiseFeedForward,
)


def mat_relations(
    adjacency: Tensor, coordinates: Tensor, mask: Tensor
) -> tuple[Tensor, Tensor]:
    """Expand real-atom matrices to the token mask, which includes the dummy."""
    adjacency = adjacency + torch.diag_embed(mask[:, 1:].to(adjacency.dtype))
    adjacency = F.pad(adjacency, (1, 0, 1, 0))
    distances = torch.cdist(
        coordinates, coordinates, compute_mode="donot_use_mm_for_euclid_dist"
    )
    # Every dummy distance is 1e6, including the diagonal. Padding keys are masked.
    distances = F.pad(distances, (1, 0, 1, 0), value=1e6)
    distances = distances.masked_fill(~mask[:, :, None], 0.0)
    return adjacency, distances.masked_fill(~mask[:, None, :], torch.inf)


class Embeddings(nn.Module):
    """Project atom features into the encoder width."""

    def __init__(self, d_model: int, d_atom: int, dropout: float) -> None:
        super().__init__()
        self.lut = nn.Linear(d_atom, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.lut(x))


class Generator(nn.Module):
    """Pool valid tokens, including the dummy at index zero."""

    def __init__(
        self,
        d_model: int,
        aggregation_type: str = "mean",
        n_output: int = 1,
        n_generator_layers: int = 1,
        leaky_relu_slope: float = 0.01,
        dropout: float = 0.0,
        scale_norm: bool = False,
    ) -> None:
        super().__init__()
        if aggregation_type not in _AGGREGATION_MODES:
            raise ValueError(
                f"aggregation_type must be one of {_AGGREGATION_MODES}; "
                f"got {aggregation_type!r}"
            )
        if n_generator_layers < 1:
            raise ValueError("n_generator_layers must be >= 1")

        self.aggregation_type = aggregation_type

        if n_generator_layers == 1:
            self.proj = nn.Linear(d_model, n_output)
        else:
            layers: list[nn.Module] = []
            for _ in range(n_generator_layers - 1):
                layers.append(nn.Linear(d_model, d_model))
                layers.append(nn.LeakyReLU(leaky_relu_slope))
                if scale_norm:
                    layers.append(ScaleNorm(d_model))
                else:
                    layers.append(LayerNorm(d_model))
                layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(d_model, n_output))
            self.proj = nn.Sequential(*layers)

    def forward(
        self,
        x_dense: Tensor,
        mask: Tensor,
        num_graphs: int,
    ) -> Tensor:

        x_masked = x_dense * mask.unsqueeze(-1).to(x_dense.dtype)
        if self.aggregation_type == "mean":
            pooled = x_masked.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(
                min=1
            ).to(x_dense.dtype)
        elif self.aggregation_type == "sum":
            pooled = x_masked.sum(dim=1)
        else:
            pooled = x_dense[:, 0]
        return self.proj(pooled)


class ScaleNorm(nn.Module):
    """Scale each token to a learned norm."""

    def __init__(self, scale: float, eps: float = 1.0e-5) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale) ** 0.5))
        self.eps = float(eps)

    def forward(self, x: Tensor) -> Tensor:
        norm = self.scale / torch.norm(x, dim=-1, keepdim=True).clamp(min=self.eps)
        return x * norm


class MAT(BaseMolecularModel):
    """MAT with canonical atom features and a disconnected dummy node."""

    required_batch_fields = ("x", "edge_index", "edge_attr", "pos", "batch")

    def __init__(
        self,
        atom_dim: int,
        bond_dim: int,
        num_targets: int,
        d_model: int = 128,
        num_layers: int = 2,
        num_heads: int = 8,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
        lambda_attention: float = 0.3,
        lambda_distance: float = 0.3,
        trainable_lambda: bool = False,
        distance_matrix_kernel: str = "softmax",
        aggregation_type: str = "mean",
        n_generator_layers: int = 1,
    ) -> None:
        super().__init__()

        for value, name in (
            (atom_dim, "atom_dim"),
            (bond_dim, "bond_dim"),
            (num_targets, "num_targets"),
            (d_model, "d_model"),
            (num_layers, "num_layers"),
            (num_heads, "num_heads"),
            (n_generator_layers, "n_generator_layers"),
        ):
            positive_int(value, name)
        if dim_feedforward is None:
            dim_feedforward = d_model
        positive_int(dim_feedforward, "dim_feedforward")
        if dim_feedforward != d_model:
            warnings.warn(
                "Legacy MAT ignores dim_feedforward and uses d_model for both FFN layers",
                UserWarning,
                stacklevel=2,
            )
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.atom_dim = atom_dim
        self.bond_dim = bond_dim
        self.num_targets = num_targets
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dim_feedforward = d_model
        self.dropout_p = float(dropout)
        self.lambda_attention = lambda_attention
        self.lambda_distance = lambda_distance
        self.trainable_lambda = trainable_lambda
        self.distance_matrix_kernel = distance_matrix_kernel
        self.aggregation_type = aggregation_type
        self.n_generator_layers = n_generator_layers

        self.embeddings = Embeddings(d_model, atom_dim, dropout)
        self.attn = MoleculeMultiHeadAttention(
            h=num_heads,
            d_model=d_model,
            dropout=dropout,
            lambda_attention=lambda_attention,
            lambda_distance=lambda_distance,
            trainable_lambda=trainable_lambda,
            distance_matrix_kernel=distance_matrix_kernel,
        )
        self.feed_forward = PositionwiseFeedForward(
            d_model=d_model,
            n_dense=2,
            dropout=dropout,
            leaky_relu_slope=0.0,
            output_activation="relu",
        )
        self.encoder = _MoleculeTransformerEncoder(
            EncoderLayer(d_model, self.attn, self.feed_forward, dropout),
            num_layers,
        )
        self.generator = Generator(
            d_model=d_model,
            aggregation_type=aggregation_type,
            n_output=num_targets,
            n_generator_layers=n_generator_layers,
            leaky_relu_slope=0.0,
            dropout=0.0,
        )

    def forward(self, batch: Batch) -> Tensor:

        x, edge_index, _edge_attr, graph_batch, num_graphs = molecular_batch(
            batch, self.atom_dim, self.bond_dim
        )
        pos = batch_positions(batch, x)

        x_dense, mask = to_dense_batch(x, graph_batch)
        pos_dense, _ = to_dense_batch(pos, graph_batch)
        adjacency = to_dense_adj(
            edge_index, batch=graph_batch, max_num_nodes=x_dense.size(1)
        )
        adjacency, distances = mat_relations(
            adjacency[:, 1:, 1:], pos_dense[:, 1:], mask
        )
        h = self.encoder(self.embeddings(x_dense), adjacency, distances, mask)
        return self.generator(h, mask, num_graphs)


class _MoleculeTransformerEncoder(nn.Module):
    """Pre-norm blocks with independent copies of the initial parameters."""

    def __init__(self, layer: EncoderLayer, n: int) -> None:
        super().__init__()
        positive_int(n, "n")
        self.layers = nn.ModuleList(copy.deepcopy(layer) for _ in range(n))
        self.norm = LayerNorm(layer.size)

    def forward(
        self,
        x: Tensor,
        adj_matrix: Tensor,
        distances_matrix: Tensor,
        mask: Tensor,
    ) -> Tensor:
        for layer in self.layers:
            x = layer(x, adj_matrix, distances_matrix, mask)
        return self.norm(x)


__all__ = ["MAT", "_AGGREGATION_MODES", "Embeddings", "Generator"]
