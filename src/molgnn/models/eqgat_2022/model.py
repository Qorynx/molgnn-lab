"""Graph-level EQGAT predictor over an explicit 3-D spatial graph."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from ..base import BaseMolecularModel
from ..contracts import positive_int, spatial_batch
from .constants import (
    EQGAT_CUTOFF,
    EQGAT_EPS,
    EQGAT_MAX_ATOMIC_NUMBER,
    EQGAT_MAX_NEIGHBORS,
    EQGAT_NUM_RADIAL,
)
from .layers import DenseLayer, EQGATConv, GatedEquivariantBlock


class EQGAT(BaseMolecularModel):
    """Scalar and vector messages over a 3D graph. Cross products distinguish reflections."""

    atom3d = False
    required_batch_fields = (
        "atomic_number",
        "pos",
        "eqgat_edge_index",
        "batch",
    )

    def __init__(
        self,
        num_targets: int,
        scalar_dim: int = 100,
        vector_dim: int = 16,
        depth: int = 3,
        num_radial: int = EQGAT_NUM_RADIAL,
        vector_aggr: str = "mean",
        graph_pooling: str = "mean",
        dropout: float = 0.0,
        max_atomic_number: int = EQGAT_MAX_ATOMIC_NUMBER,
    ) -> None:
        super().__init__()
        for value, name in (
            (num_targets, "num_targets"),
            (scalar_dim, "scalar_dim"),
            (vector_dim, "vector_dim"),
            (depth, "depth"),
            (num_radial, "num_radial"),
            (max_atomic_number, "max_atomic_number"),
        ):
            positive_int(value, name)
        if vector_aggr not in {"mean", "sum"}:
            raise ValueError("vector_aggr must be either 'mean' or 'sum'")
        if graph_pooling not in {"mean", "sum"}:
            raise ValueError("graph_pooling must be either 'mean' or 'sum'")
        if not isinstance(dropout, (float, int)) or not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.num_targets = num_targets
        self.scalar_dim = scalar_dim
        self.vector_dim = vector_dim
        self.depth = depth
        self.num_radial = num_radial
        self.vector_aggr = vector_aggr
        self.graph_pooling = graph_pooling
        self.max_atomic_number = max_atomic_number
        self.cutoff = EQGAT_CUTOFF
        self.max_neighbors = EQGAT_MAX_NEIGHBORS

        if self.atom3d:
            # experiments/utils.py maps every other element (including Br and I) to index 8.
            types = torch.full((max_atomic_number + 1,), 8, dtype=torch.long)
            types[[1, 6, 7, 8, 9, 16, 17, 15]] = torch.arange(8)
            self.register_buffer("element_ids", types)
        self.atom_embedding = nn.Embedding(
            9 if self.atom3d else max_atomic_number + 1, scalar_dim
        )
        self.convs = nn.ModuleList(
            EQGATConv(
                scalar_dim,
                vector_dim,
                num_radial,
                self.cutoff,
                has_vector_input=index > 0,
                vector_aggr=vector_aggr,
                eps=EQGAT_EPS,
            )
            for index in range(depth)
        )
        self.scalarization = GatedEquivariantBlock(
            scalar_dim,
            vector_dim,
            scalar_dim,
            None,
            scalar_hidden=scalar_dim,
            vector_hidden=vector_dim,
            eps=EQGAT_EPS,
        )
        self.output_network = nn.Sequential(
            DenseLayer(scalar_dim, scalar_dim, activation=nn.SiLU()),
            nn.Dropout(float(dropout)),
            DenseLayer(scalar_dim, num_targets),
        )

    def forward(self, batch: Batch) -> Tensor:
        """Return graph-level raw predictions with shape ``[B, num_targets]``."""

        atomic_number, pos, edge_index, graph_batch, num_graphs = spatial_batch(
            batch, "eqgat_edge_index", self.max_atomic_number
        )
        self._validate_spatial_edges(pos, edge_index)
        scalar, vector = self._encode(atomic_number, pos, edge_index)
        scalar, _ = self.scalarization(scalar, vector)
        graph_features = scatter(
            scalar,
            graph_batch,
            dim=0,
            dim_size=num_graphs,
            reduce=self.graph_pooling,
        )
        return self.output_network(graph_features)

    def _encode(
        self,
        atomic_number: Tensor,
        pos: Tensor,
        edge_index: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return final node scalar/vector states for structural tests and readout."""

        source, target = edge_index
        displacement = pos[source] - pos[target]
        if self.atom3d:
            # LBA stores distances during preprocessing. Only directions are differentiated.
            delta = pos[source].detach().double() - pos[target].detach().double()
            distances = delta.square().sum(-1).sqrt().float()
            atomic_number = self.element_ids[atomic_number]
        else:
            distances = torch.linalg.vector_norm(displacement, dim=-1)
        directions = functional.normalize(displacement, dim=-1, eps=EQGAT_EPS)
        scalar = self.atom_embedding(atomic_number)
        vector = torch.zeros(
            (atomic_number.shape[0], 3, self.vector_dim),
            dtype=scalar.dtype,
            device=scalar.device,
        )
        for conv in self.convs:
            scalar, vector = conv(scalar, vector, edge_index, distances, directions)
        return scalar, vector

    def _validate_spatial_edges(self, pos: Tensor, edge_index: Tensor) -> None:
        """Require the transform's unique, capped, strict-radius topology."""

        if edge_index.numel() == 0:
            return
        source, target = edge_index
        incoming = torch.bincount(target, minlength=pos.shape[0])
        if bool((incoming > self.max_neighbors).any()):
            raise ValueError(
                "batch.eqgat_edge_index exceeds EQGAT's maximum incoming-neighbor cap"
            )
        coordinates = pos.double() if self.atom3d else pos
        distances = torch.linalg.vector_norm(
            coordinates[source] - coordinates[target], dim=-1
        )
        if bool((distances >= self.cutoff).any()):
            raise ValueError(
                "batch.eqgat_edge_index contains an edge outside the fixed cutoff"
            )


__all__ = ["EQGAT"]
