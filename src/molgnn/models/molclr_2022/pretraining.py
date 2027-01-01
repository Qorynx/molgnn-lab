"""MolCLR projection, NT-Xent and the official pretraining optimization recipe."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.data import Batch

from .native import SourceMolCLREncoder


class MolCLRPretrainer(SourceMolCLREncoder):
    def __init__(
        self,
        *,
        variant: str,
        num_layer: int = 5,
        emb_dim: int = 300,
        feat_dim: int = 512,
        drop_ratio: float = 0.0,
        pool: str = "mean",
    ) -> None:
        super().__init__(
            variant=variant,
            num_layer=num_layer,
            emb_dim=emb_dim,
            feat_dim=feat_dim,
            drop_ratio=drop_ratio,
            pool=pool,
        )
        self.out_lin = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, feat_dim // 2),
        )

    def forward(self, batch: Batch) -> tuple[Tensor, Tensor]:
        representation = self.encode(
            batch.x, batch.edge_index, batch.edge_attr, batch.batch
        )
        return representation, self.out_lin(representation)


def nt_xent(
    first: Tensor,
    second: Tensor,
    *,
    temperature: float = 0.1,
    use_cosine_similarity: bool = True,
) -> Tensor:
    if first.ndim != 2 or first.shape != second.shape or first.shape[0] < 1:
        raise ValueError(
            "MolCLR NT-Xent requires two equal nonempty [batch, features] tensors"
        )
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("MolCLR NT-Xent temperature must be finite and positive")
    count = first.shape[0]
    representations = torch.cat((second, first))
    if use_cosine_similarity:
        similarity = F.cosine_similarity(
            representations[:, None, :], representations[None, :, :], dim=-1
        )
    else:
        similarity = representations @ representations.t()
    positives = torch.cat(
        (similarity.diagonal(count), similarity.diagonal(-count))
    ).reshape(2 * count, 1)
    indices = torch.arange(2 * count, device=first.device)
    negatives_mask = (indices[:, None] != indices[None, :]) & (
        (indices[:, None] - indices[None, :]).abs() != count
    )
    negatives = similarity[negatives_mask].reshape(2 * count, -1)
    logits = torch.cat((positives, negatives), dim=1) / temperature
    return F.cross_entropy(
        logits,
        torch.zeros(2 * count, dtype=torch.long, device=first.device),
        reduction="sum",
    ) / (2 * count)


def contrastive_loss(
    model: MolCLRPretrainer, first: Batch, second: Batch, *, temperature: float = 0.1
) -> Tensor:
    _, first_projection = model(first)
    _, second_projection = model(second)
    return nt_xent(
        F.normalize(first_projection, dim=1),
        F.normalize(second_projection, dim=1),
        temperature=temperature,
    )


def pretraining_optimizer(
    model: MolCLRPretrainer,
    *,
    learning_rate: float = 5e-4,
    weight_decay: float = 1e-5,
    epochs: int = 100,
    warm_up: int = 10,
) -> tuple[Adam, CosineAnnealingLR]:
    """Call scheduler.step() after each zero-based epoch >= warm_up, as upstream."""
    if not 0 <= warm_up < epochs:
        raise ValueError(
            "MolCLR pretraining warm_up must be nonnegative and below epochs"
        )
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    return optimizer, CosineAnnealingLR(
        optimizer, T_max=epochs - warm_up, eta_min=0, last_epoch=-1
    )
