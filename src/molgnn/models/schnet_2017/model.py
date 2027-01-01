"""SchNet (Schutt et al., 2017) molecular property predictor."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from ..base import BaseMolecularModel
from ..contracts import positive_int, spatial_batch
from .constants import (
    SCHNET_CUTOFF,
    SCHNET_MAX_ATOMIC_NUMBER,
    SCHNET_RBF_GAMMA,
    SCHNET_RBF_GAP,
)


class ShiftedSoftplus(nn.Module):
    """``softplus(x) - log(2)`` used by the original implementation."""

    threshold = 20.0

    def forward(self, value: Tensor) -> Tensor:
        return torch.nn.functional.softplus(value, threshold=self.threshold) - math.log(
            2.0
        )


class GaussianRBF(nn.Module):
    """Fixed Gaussian distance expansion used to condition SchNet filters."""

    def __init__(self, cutoff: float, gap: float, gamma: float) -> None:
        super().__init__()
        if cutoff <= 0 or gap <= 0 or gamma <= 0:
            raise ValueError("cutoff, gap, and gamma must be positive")
        center_count = round(cutoff / gap)
        centers = torch.linspace(0.0, cutoff, center_count + 1)
        self.register_buffer("centers", centers)
        self.gamma = float(gamma)

    @property
    def num_rbf(self) -> int:
        return int(self.centers.numel())

    def forward(self, distances: Tensor) -> Tensor:
        if distances.ndim != 1:
            raise ValueError("distances must have shape [E]")
        return torch.exp(
            -self.gamma * (distances.unsqueeze(-1) - self.centers).square()
        )


class ContinuousFilterConvolution(nn.Module):
    """Distance-conditioned aggregation from source atoms into target atoms."""

    def __init__(self, hidden_dim: int, num_filters: int, num_rbf: int) -> None:
        super().__init__()
        for value, name in (
            (hidden_dim, "hidden_dim"),
            (num_filters, "num_filters"),
            (num_rbf, "num_rbf"),
        ):
            positive_int(value, name)
        self.input_projection = nn.Linear(hidden_dim, num_filters, bias=False)
        self.filter_network = nn.Sequential(
            nn.Linear(num_rbf, num_filters),
            ShiftedSoftplus(),
            nn.Linear(num_filters, num_filters),
            ShiftedSoftplus(),
        )
        self.output_projection = nn.Linear(num_filters, hidden_dim)
        self.activation = ShiftedSoftplus()

    def forward(self, features: Tensor, edge_index: Tensor, rbf: Tensor) -> Tensor:
        if features.ndim != 2:
            raise ValueError("features must have shape [N, F]")
        if edge_index.shape != (2, rbf.shape[0]):
            raise ValueError("edge_index and rbf must agree on edge count")

        source, target = edge_index
        projected = self.input_projection(features)
        filters = self.filter_network(rbf)
        messages = projected[source] * filters
        aggregated = scatter(
            messages,
            target,
            dim=0,
            dim_size=features.shape[0],
            reduce="sum",
        )
        return self.activation(self.output_projection(aggregated))


class InteractionBlock(nn.Module):
    """One residual continuous-filter interaction block."""

    def __init__(self, hidden_dim: int, num_filters: int, num_rbf: int) -> None:
        super().__init__()
        self.cfconv = ContinuousFilterConvolution(hidden_dim, num_filters, num_rbf)
        self.atomwise = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, features: Tensor, edge_index: Tensor, rbf: Tensor) -> Tensor:
        return features + self.atomwise(self.cfconv(features, edge_index, rbf))


class SchNet(BaseMolecularModel):
    """Continuous-filter convolutions using atomic numbers and interatomic distances."""

    rbf_cutoff = SCHNET_CUTOFF
    neighbor_cutoff = SCHNET_CUTOFF
    rbf_class = GaussianRBF
    required_batch_fields = (
        "atomic_number",
        "pos",
        "schnet_edge_index",
        "batch",
    )

    def __init__(
        self,
        num_targets: int,
        hidden_dim: int = 64,
        num_interactions: int = 3,
        num_filters: int = 64,
        readout: str = "sum",
        max_atomic_number: int = SCHNET_MAX_ATOMIC_NUMBER,
    ) -> None:
        super().__init__()
        for value, name in (
            (num_targets, "num_targets"),
            (hidden_dim, "hidden_dim"),
            (num_interactions, "num_interactions"),
            (num_filters, "num_filters"),
            (max_atomic_number, "max_atomic_number"),
        ):
            positive_int(value, name)
        if hidden_dim < 2:
            raise ValueError("hidden_dim must be at least 2 for SchNet's output head")
        if readout not in {"sum", "mean"}:
            raise ValueError("readout must be either 'sum' or 'mean'")

        self.num_targets = num_targets
        self.hidden_dim = hidden_dim
        self.num_interactions = num_interactions
        self.num_filters = num_filters
        self.readout = readout
        self.max_atomic_number = max_atomic_number
        self.cutoff = self.neighbor_cutoff

        self.atom_embedding = nn.Embedding(max_atomic_number + 1, hidden_dim)
        self.rbf = self.rbf_class(self.rbf_cutoff, SCHNET_RBF_GAP, SCHNET_RBF_GAMMA)
        self.interactions = nn.ModuleList(
            InteractionBlock(hidden_dim, num_filters, self.rbf.num_rbf)
            for _ in range(num_interactions)
        )
        self.output_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            ShiftedSoftplus(),
            nn.Linear(hidden_dim // 2, num_targets),
        )
        final_linear = self.output_network[-1]
        nn.init.zeros_(final_linear.weight)
        nn.init.zeros_(final_linear.bias)

    def forward(self, batch: Batch) -> Tensor:
        """Return raw graph-level predictions with shape ``[B, num_targets]``."""

        atomic_number, pos, edge_index, graph_batch, num_graphs = spatial_batch(
            batch, "schnet_edge_index", self.max_atomic_number, reciprocal=True
        )
        source, target = edge_index
        distances = torch.linalg.vector_norm(pos[source] - pos[target], dim=-1)
        if (distances > self.cutoff).any():
            raise ValueError(
                "batch.schnet_edge_index contains an edge beyond the fixed cutoff"
            )
        radial_basis = self.rbf(distances)

        features = self.atom_embedding(atomic_number)
        for interaction in self.interactions:
            features = interaction(features, edge_index, radial_basis)
        atom_outputs = self._atom_outputs(features, atomic_number)
        return scatter(
            atom_outputs,
            graph_batch,
            dim=0,
            dim_size=num_graphs,
            reduce=self.readout,
        )

    def _atom_outputs(self, features: Tensor, atomic_number: Tensor) -> Tensor:
        return self.output_network(features)


__all__ = [
    "ContinuousFilterConvolution",
    "GaussianRBF",
    "InteractionBlock",
    "SchNet",
    "ShiftedSoftplus",
]
