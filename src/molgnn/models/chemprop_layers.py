"""Matching GROVER/CD-MVGNN readout and source parameter initialization."""

import torch
from torch import Tensor, nn


class SourceAttention(nn.Module):
    def __init__(self, hidden_dim: int, attn_hidden: int, attn_out: int):
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(attn_hidden, hidden_dim))
        self.w2 = nn.Parameter(torch.empty(attn_out, attn_hidden))
        nn.init.xavier_normal_(self.w1)
        nn.init.xavier_normal_(self.w2)

    def forward(self, atoms: Tensor) -> Tensor:
        attention = torch.softmax(self.w2 @ torch.tanh(self.w1 @ atoms.t()), dim=-1)
        return (attention @ atoms).flatten()


class SourceReadout(nn.Module):
    def __init__(
        self, hidden_dim: int, self_attention: bool, attn_hidden: int, attn_out: int
    ):
        super().__init__()
        self.cached_zero_vector = nn.Parameter(
            torch.zeros(hidden_dim), requires_grad=False
        )
        self.attn = (
            SourceAttention(hidden_dim, attn_hidden, attn_out)
            if self_attention
            else None
        )

    def forward(self, atoms: Tensor, scope: tuple[tuple[int, int], ...]) -> Tensor:
        vectors = []
        for start, size in scope:
            if size < 1:
                raise ValueError("Source readout requires nonempty molecular graphs")
            selected = atoms.narrow(0, start, size)
            vectors.append(
                selected.sum(0) / size if self.attn is None else self.attn(selected)
            )
        return torch.stack(vectors)


def initialize_weights(module: nn.Module) -> None:
    for parameter in module.parameters():
        if parameter.ndim == 1:
            nn.init.zeros_(parameter)
        else:
            nn.init.xavier_normal_(parameter)
