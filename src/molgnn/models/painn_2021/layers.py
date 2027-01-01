"""Scalar/vector message and mixing blocks from PaiNN."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch_geometric.utils import scatter

from ..contracts import positive_int
from .constants import PAINN_CUTOFF, PAINN_EPS, PAINN_NUM_RBF


class BesselRBF(nn.Module):
    """The 20-term sine/Bessel basis used in the PaiNN paper."""

    def __init__(
        self, cutoff: float = PAINN_CUTOFF, num_rbf: int = PAINN_NUM_RBF
    ) -> None:
        super().__init__()
        positive_int(num_rbf, "num_rbf")
        if not isinstance(cutoff, (float, int)) or cutoff <= 0:
            raise ValueError("cutoff must be positive")
        self.cutoff = float(cutoff)
        self.num_rbf = int(num_rbf)
        self.register_buffer(
            "frequencies",
            torch.arange(1, self.num_rbf + 1, dtype=torch.float32)
            * math.pi
            / self.cutoff,
        )

    def forward(self, distances: Tensor) -> Tensor:
        if distances.ndim != 1:
            raise ValueError("distances must have shape [E]")
        scaled = distances.unsqueeze(-1) * self.frequencies
        # sin(a*d)/d = a*sinc(a*d/pi), with the analytic d=0 limit.
        denominator = distances.unsqueeze(-1)
        values = torch.sin(scaled) / denominator.clamp_min(
            torch.finfo(distances.dtype).eps
        )
        zero = distances == 0
        if bool(zero.any()):
            values = torch.where(
                zero.unsqueeze(-1),
                self.frequencies.to(dtype=distances.dtype).expand_as(values),
                values,
            )
        return values


class GaussianRBF(nn.Module):
    """SchNetPack-compatible fixed Gaussian radial basis."""

    def __init__(
        self, cutoff: float = PAINN_CUTOFF, num_rbf: int = PAINN_NUM_RBF
    ) -> None:
        super().__init__()
        positive_int(num_rbf, "num_rbf")
        if not isinstance(cutoff, (float, int)) or cutoff <= 0:
            raise ValueError("cutoff must be positive")
        if num_rbf < 2:
            raise ValueError("num_rbf must be at least 2 for GaussianRBF")
        self.cutoff = float(cutoff)
        self.num_rbf = int(num_rbf)
        offsets = torch.linspace(0.0, self.cutoff, self.num_rbf, dtype=torch.float32)
        widths = torch.full_like(offsets, float(offsets[1] - offsets[0]))
        self.register_buffer("offsets", offsets)
        self.register_buffer("widths", widths)

    def forward(self, distances: Tensor) -> Tensor:
        if distances.ndim != 1:
            raise ValueError("distances must have shape [E]")
        widths = self.widths.to(dtype=distances.dtype)
        offsets = self.offsets.to(dtype=distances.dtype)
        return torch.exp(-0.5 * ((distances.unsqueeze(-1) - offsets) / widths).square())


class CosineCutoff(nn.Module):
    """Behler-style cosine cutoff used by PaiNN."""

    def __init__(self, cutoff: float = PAINN_CUTOFF) -> None:
        super().__init__()
        if not isinstance(cutoff, (float, int)) or cutoff <= 0:
            raise ValueError("cutoff must be positive")
        self.cutoff = float(cutoff)

    def forward(self, distances: Tensor) -> Tensor:
        value = 0.5 * (torch.cos(math.pi * distances / self.cutoff) + 1.0)
        return value * (distances < self.cutoff).to(dtype=distances.dtype)


def build_radial_basis(
    name: str,
    *,
    cutoff: float = PAINN_CUTOFF,
    num_rbf: int = PAINN_NUM_RBF,
) -> nn.Module:
    """Construct a paper or SchNetPack-compatible radial basis."""

    if name == "bessel":
        return BesselRBF(cutoff=cutoff, num_rbf=num_rbf)
    if name == "gaussian":
        return GaussianRBF(cutoff=cutoff, num_rbf=num_rbf)
    raise ValueError("radial_basis must be either 'bessel' or 'gaussian'")


class PaiNNDense(nn.Linear):
    """SchNetPack-style Dense layer with Xavier weights and zero bias."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        activation: nn.Module | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.activation = activation if activation is not None else nn.Identity()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, value: Tensor) -> Tensor:
        return self.activation(super().forward(value))


class PaiNNInteraction(nn.Module):
    """One residual continuous-filter message block."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.context = nn.Sequential(
            PaiNNDense(hidden_dim, hidden_dim, activation=nn.SiLU()),
            PaiNNDense(hidden_dim, 3 * hidden_dim),
        )

    def forward(
        self,
        scalar: Tensor,
        vector: Tensor,
        filter_weight: Tensor,
        edge_index: Tensor,
        directions: Tensor,
    ) -> tuple[Tensor, Tensor]:
        source, target = edge_index
        context = self.context(scalar)
        filtered = filter_weight * context[source]
        delta_scalar, direction_gate, state_gate = filtered.split(
            self.hidden_dim, dim=-1
        )
        messages_vector = directions.unsqueeze(-1) * direction_gate.unsqueeze(
            1
        ) + vector[source] * state_gate.unsqueeze(1)
        delta_scalar = scatter(
            delta_scalar, target, dim=0, dim_size=scalar.shape[0], reduce="sum"
        )
        messages_vector = scatter(
            messages_vector, target, dim=0, dim_size=scalar.shape[0], reduce="sum"
        )
        return scalar + delta_scalar, vector + messages_vector


class PaiNNMixing(nn.Module):
    """One residual intra-atomic scalar/vector update block."""

    def __init__(
        self,
        hidden_dim: int,
        epsilon: float = PAINN_EPS,
        *,
        context_first: bool = False,
    ) -> None:
        super().__init__()
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        self.hidden_dim = hidden_dim
        self.epsilon = float(epsilon)
        if not context_first:
            self.vector_projection = PaiNNDense(hidden_dim, 2 * hidden_dim, bias=False)
        self.context = nn.Sequential(
            PaiNNDense(2 * hidden_dim, hidden_dim, activation=nn.SiLU()),
            PaiNNDense(hidden_dim, 3 * hidden_dim),
        )
        if context_first:
            self.vector_projection = PaiNNDense(hidden_dim, 2 * hidden_dim, bias=False)

    def forward(self, scalar: Tensor, vector: Tensor) -> tuple[Tensor, Tensor]:
        projected = self.vector_projection(vector)
        vector_v, vector_w = projected.split(self.hidden_dim, dim=-1)
        vector_norm = torch.sqrt(vector_v.square().sum(dim=1) + self.epsilon)
        context = self.context(torch.cat((scalar, vector_norm), dim=-1))
        delta_scalar, delta_vector, scalar_vector = context.split(
            self.hidden_dim, dim=-1
        )
        delta_vector = delta_vector.unsqueeze(1) * vector_w
        scalar_vector = scalar_vector * (vector_v * vector_w).sum(dim=1)
        return scalar + delta_scalar + scalar_vector, vector + delta_vector


__all__ = [
    "BesselRBF",
    "CosineCutoff",
    "GaussianRBF",
    "PaiNNDense",
    "PaiNNInteraction",
    "PaiNNMixing",
    "build_radial_basis",
]
