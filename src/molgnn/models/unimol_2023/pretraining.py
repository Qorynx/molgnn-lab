"""Molecular pretraining on supplied conformers, using Uni-Mol's released heads."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .layers import NonLinearHead
from .native import MolecularBackbone, init_bert
from .tokens import SYMBOLS, TokenBatch

PRETRAINING_RECIPE = {
    "optimizer": "adamw_raw_eps",
    "optimizer_betas": (0.9, 0.99),
    "optimizer_eps": 1e-6,
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "max_grad_norm": 1.0,
    "batch_size": 128,
    "max_steps": 1_000_000,
    "scheduler": "polynomial",
    "scheduler_parameters": {"steps": 1_000_000, "warmup_steps": 10_000, "end_lr": 0.0},
}


class MaskedAtomHead(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.dense = nn.Linear(width, width)
        self.layer_norm = nn.LayerNorm(width)
        self.weight = nn.Linear(width, len(SYMBOLS), bias=False).weight
        self.bias = nn.Parameter(torch.zeros(len(SYMBOLS)))

    def forward(self, nodes: Tensor) -> Tensor:
        transformed = self.layer_norm(F.gelu(self.dense(nodes)))
        return F.linear(transformed, self.weight, self.bias)


class DistanceHead(nn.Module):
    def __init__(self, heads: int) -> None:
        super().__init__()
        self.dense = nn.Linear(heads, heads)
        self.layer_norm = nn.LayerNorm(heads)
        self.out_proj = nn.Linear(heads, 1)

    def forward(self, pairs: Tensor) -> Tensor:
        transformed = self.layer_norm(F.gelu(self.dense(pairs)))
        distance = self.out_proj(transformed).squeeze(-1)
        return 0.5 * (distance + distance.transpose(1, 2))


@dataclass(frozen=True)
class Reconstruction:
    logits: Tensor
    distances: Tensor
    coordinates: Tensor
    node_penalty: Tensor
    pair_penalty: Tensor

    def loss(self, clean: TokenBatch, selected: Tensor) -> Tensor | None:
        if not selected.any():
            return None
        token = F.cross_entropy(self.logits.float(), clean.tokens[selected])
        coord = F.smooth_l1_loss(
            self.coordinates[selected].float(), clean.positions[selected]
        )
        queries = selected.unsqueeze(2) & clean.valid.unsqueeze(1)
        _, target_distances = clean.pair_features()
        normalized = (
            target_distances[queries] - 6.312581655060595
        ) / 3.3899264663911888
        distance = F.smooth_l1_loss(self.distances[queries].float(), normalized)
        return (
            token
            + 5 * coord
            + 10 * distance
            + 0.01 * self.node_penalty
            + 0.01 * self.pair_penalty
        )


class MolecularPretraining(MolecularBackbone):
    def __init__(
        self, *, embed_dim: int = 512, num_heads: int = 64, **encoder_options
    ) -> None:
        super().__init__(
            embed_dim=embed_dim, num_heads=num_heads, pretrain=True, **encoder_options
        )
        self.lm_head = MaskedAtomHead(embed_dim)
        self.pair2coord_proj = NonLinearHead(num_heads, 1)
        self.dist_head = DistanceHead(num_heads)
        for head in (self.lm_head, self.pair2coord_proj, self.dist_head):
            head.apply(init_bert)

    def forward(self, inputs: TokenBatch, selected: Tensor) -> Reconstruction:
        state = super().forward(inputs)
        valid, coords = inputs.valid, inputs.positions
        valid_pairs = valid.unsqueeze(2) & valid.unsqueeze(1)
        displacement = coords.unsqueeze(1) - coords.unsqueeze(2)
        count = valid.sum(-1).reshape(-1, 1, 1, 1)
        updates = displacement / count * self.pair2coord_proj(state.delta)
        coordinates = coords + (updates * valid_pairs.unsqueeze(-1)).sum(2)
        return Reconstruction(
            self.lm_head(state.nodes[selected]),
            self.dist_head(state.pairs),
            coordinates,
            state.node_penalty,
            state.pair_penalty,
        )
