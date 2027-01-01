"""Canonical small Uni-Mol adaptation with a continuous atom projection.

This model reads the leading synthetic atom, uses one Gaussian pair type
and returns one linear output per target. See native.py for the v0.1 encoder.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch

from ..base import BaseMolecularModel
from ..contracts import batch_positions, molecular_batch, positive_int
from .layers import GaussianLayer, LinearHead, NonLinearHead, TransformerEncoderWithPair


class UniMol(BaseMolecularModel):
    """Pool the [CLS] state after distance-biased self-attention."""

    required_batch_fields = ("x", "edge_index", "edge_attr", "batch", "pos")

    def __init__(
        self,
        atom_dim: int,
        bond_dim: int,
        num_targets: int,
        embed_dim: int = 64,
        ffn_embed_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 2,
        num_gaussian_kernels: int = 8,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.0,
        max_seq_len: int = 512,
        pooler_dropout: float = 0.0,
    ) -> None:
        super().__init__()

        for value, name in (
            (atom_dim, "atom_dim"),
            (bond_dim, "bond_dim"),
            (num_targets, "num_targets"),
            (embed_dim, "embed_dim"),
            (ffn_embed_dim, "ffn_embed_dim"),
            (num_layers, "num_layers"),
            (num_heads, "num_heads"),
            (num_gaussian_kernels, "num_gaussian_kernels"),
        ):
            positive_int(value, name)
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if num_gaussian_kernels < num_heads:
            raise ValueError("num_gaussian_kernels must be >= num_heads")
        for value, name in (
            (dropout, "dropout"),
            (attention_dropout, "attention_dropout"),
            (activation_dropout, "activation_dropout"),
            (pooler_dropout, "pooler_dropout"),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not 0 <= value < 1
            ):
                raise ValueError(f"{name} must be in [0, 1)")
        positive_int(max_seq_len, "max_seq_len")

        self.atom_dim = atom_dim
        self.bond_dim = bond_dim
        self.num_targets = num_targets
        self.embed_dim = embed_dim
        self.ffn_embed_dim = ffn_embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_gaussian_kernels = num_gaussian_kernels
        self.dropout = float(dropout)
        self.attention_dropout = float(attention_dropout)
        self.activation_dropout = float(activation_dropout)
        self.max_seq_len = max_seq_len
        self.pooler_dropout = float(pooler_dropout)

        # Canonical features replace the token lookup in this profile.
        self.atom_proj = nn.Linear(atom_dim, embed_dim)
        self.gbf = GaussianLayer(num_gaussian_kernels)
        self.gbf_proj = NonLinearHead(num_gaussian_kernels, num_heads)
        self.encoder = TransformerEncoderWithPair(
            embed_dim,
            ffn_embed_dim,
            num_layers,
            num_heads,
            dropout,
            attention_dropout,
            activation_dropout,
        )
        self.head = LinearHead(embed_dim, num_targets, dropout_rate=pooler_dropout)

    def forward(self, batch: Batch) -> Tensor:
        """Return raw regression values or binary classification logits."""

        x, _edge_index, _edge_attr, graph_batch, _ = molecular_batch(
            batch, self.atom_dim, self.bond_dim, allow_self_loops=True
        )
        pos = batch_positions(batch, x)

        x_dense, mask = to_dense_batch(x, batch=graph_batch)
        pos_dense, _ = to_dense_batch(
            pos, batch=graph_batch, max_num_nodes=x_dense.shape[1]
        )
        distances = torch.cdist(pos_dense, pos_dense)
        pair_features = self.gbf_proj(self.gbf(distances.unsqueeze(-1)))
        # MultiheadAttention takes one additive [N, N] mask per graph and head.
        attn_bias = pair_features.permute(0, 3, 1, 2).flatten(0, 1)
        h, _ = self.encoder(self.atom_proj(x_dense), attn_bias, key_padding_mask=~mask)
        return self.head(h[:, 0])


__all__ = ["UniMol"]
