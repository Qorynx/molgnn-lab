"""Attention and feed-forward blocks shared by the MAT profiles."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

_DISTANCE_KERNELS = ("softmax", "exp")
_AGGREGATION_MODES = ("mean", "sum", "dummy_node")


class LayerNorm(nn.Module):
    """MAT divides by the sample standard deviation plus epsilon."""

    def __init__(self, features: int, eps: float = 1.0e-6) -> None:
        super().__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


class PositionwiseFeedForward(nn.Module):
    """Position-wise MLP with leaky ReLU between projections."""

    def __init__(
        self,
        d_model: int,
        n_dense: int = 2,
        dropout: float = 0.1,
        leaky_relu_slope: float = 0.0,
        output_activation: str = "relu",
    ) -> None:
        super().__init__()
        if n_dense < 1:
            raise ValueError("n_dense must be >= 1")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if output_activation not in ("relu", "tanh", "none"):
            raise ValueError(
                f"output_activation must be one of ('relu', 'tanh', 'none'); "
                f"got {output_activation!r}"
            )

        self.d_model = d_model
        self.n_dense = n_dense
        self.leaky_relu_slope = leaky_relu_slope

        self.linears = nn.ModuleList(
            nn.Linear(d_model, d_model) for _ in range(n_dense)
        )
        self.dropouts = nn.ModuleList(nn.Dropout(dropout) for _ in range(n_dense))

        if output_activation == "tanh":
            self._final_activation: nn.Module = nn.Tanh()
        else:
            # The release applies leaky ReLU for both "relu" and "none".
            self._final_activation = nn.LeakyReLU(leaky_relu_slope)

    def forward(self, x: Tensor) -> Tensor:
        for linear, dropout in zip(self.linears[:-1], self.dropouts[:-1]):
            x = dropout(F.leaky_relu(linear(x), negative_slope=self.leaky_relu_slope))
        x = self.linears[-1](x)
        x = self._final_activation(x)
        return self.dropouts[-1](x)


class SublayerConnection(nn.Module):
    """Pre-norm residual: ``x + Dropout(sublayer(LayerNorm(x)))`` (Eq. 1)."""

    def __init__(self, size: int, dropout: float) -> None:
        super().__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, sublayer: nn.Module) -> Tensor:
        return x + self.dropout(sublayer(self.norm(x)))


class MoleculeMultiHeadAttention(nn.Module):
    """Mix attention, distance weights, and row-normalized adjacency (MAT Eq. 2)."""

    def __init__(
        self,
        h: int,
        d_model: int,
        dropout: float = 0.1,
        lambda_attention: float = 0.3,
        lambda_distance: float = 0.3,
        trainable_lambda: bool = False,
        distance_matrix_kernel: str = "softmax",
        attn_eps: float = 1.0e-6,
        clone_projections: bool = False,
    ) -> None:
        super().__init__()
        if d_model % h != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by h ({h})")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if distance_matrix_kernel not in _DISTANCE_KERNELS:
            raise ValueError(
                f"distance_matrix_kernel must be one of {_DISTANCE_KERNELS}; "
                f"got {distance_matrix_kernel!r}"
            )

        self.d_k = d_model // h
        self.h = h
        self.trainable_lambda = trainable_lambda
        self.attn_eps = float(attn_eps)

        lambda_adjacency = 1.0 - lambda_attention - lambda_distance
        if trainable_lambda:
            lambdas_tensor = torch.tensor(
                [lambda_attention, lambda_distance, lambda_adjacency],
                requires_grad=True,
            )
            self.lambdas = nn.Parameter(lambdas_tensor)
        else:
            self.lambdas = (lambda_attention, lambda_distance, lambda_adjacency)

        if clone_projections:
            projection = nn.Linear(d_model, d_model)
            self.linears = nn.ModuleList(copy.deepcopy(projection) for _ in range(4))
        else:
            self.linears = nn.ModuleList(nn.Linear(d_model, d_model) for _ in range(4))
        self.dropout = nn.Dropout(dropout)

        self.distance_matrix_kernel = distance_matrix_kernel

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        adj_matrix: Tensor,
        distances_matrix: Tensor,
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return projected values, mixed weights and plain attention per head."""

        nbatches = query.size(0)
        query, key, value = [
            projection(features).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for projection, features in zip(
                self.linears[:3], (query, key, value), strict=True
            )
        ]
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        p_attn = F.softmax(scores, dim=-1)

        # The dummy has an all-zero adjacency row.
        adj_normalised = adj_matrix / (
            adj_matrix.sum(dim=-1, keepdim=True) + self.attn_eps
        )
        p_adj = adj_normalised.unsqueeze(1)

        if self.distance_matrix_kernel == "softmax":
            p_dist = F.softmax(-distances_matrix, dim=-1)
        else:
            p_dist = torch.exp(-distances_matrix)

        weights = (
            F.softmax(self.lambdas, dim=-1) if self.trainable_lambda else self.lambdas
        )
        lambda_a, lambda_d, lambda_g = weights
        p_weighted = (
            lambda_a * p_attn + lambda_d * p_dist.unsqueeze(1) + lambda_g * p_adj
        )
        p_weighted = self.dropout(p_weighted)

        out = torch.matmul(p_weighted, value)
        out = out.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](out), p_weighted, p_attn


class EncoderLayer(nn.Module):
    """Pre-norm attention and feed-forward residuals."""

    def __init__(
        self,
        size: int,
        self_attn: MoleculeMultiHeadAttention,
        feed_forward: PositionwiseFeedForward,
        dropout: float,
    ) -> None:
        super().__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = nn.ModuleList(
            SublayerConnection(size, dropout) for _ in range(2)
        )
        self.size = size

    def forward(
        self,
        x: Tensor,
        adj_matrix: Tensor,
        distances_matrix: Tensor,
        mask: Tensor,
    ) -> Tensor:
        x = self.sublayer[0](
            x,
            lambda x: self.self_attn(
                x,
                x,
                x,
                adj_matrix,
                distances_matrix,
                mask=mask,
            )[0],
        )
        return self.sublayer[1](x, self.feed_forward)


__all__ = [
    "_AGGREGATION_MODES",
    "_DISTANCE_KERNELS",
    "EncoderLayer",
    "LayerNorm",
    "MoleculeMultiHeadAttention",
    "PositionwiseFeedForward",
    "SublayerConnection",
]
