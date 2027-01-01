"""Paper-oriented DimeNet-2020 over an explicit coordinate-backed contract."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from ..base import BaseMolecularModel
from ..contracts import nonnegative_int, positive_int, spatial_batch
from .basis import RadialBesselBasis, SphericalBesselBasis
from .constants import DIMENET_CUTOFF, DIMENET_ENVELOPE_P, DIMENET_MAX_ATOMIC_NUMBER
from .layers import EmbeddingBlock, InteractionBlock, OutputBlock


class DirectionalMessagePassing(BaseMolecularModel):
    """DimeNet edge states and atom readout, with geometry recomputed for coordinate gradients."""

    radial_type = RadialBesselBasis
    spherical_type = SphericalBesselBasis
    embedding_type = EmbeddingBlock
    readout = "sum"
    required_batch_fields = (
        "atomic_number",
        "pos",
        "dimenet_edge_index",
        "dimenet_triplet_edge_index",
        "batch",
    )

    def __init__(
        self,
        hidden_dim: int,
        num_radial: int,
        num_spherical: int,
        max_atomic_number: int,
        cutoff: float,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_spherical = num_spherical
        self.num_radial = num_radial
        self.max_atomic_number = max_atomic_number
        self.cutoff = cutoff
        self.envelope_p = DIMENET_ENVELOPE_P
        self.radial_basis = self.radial_type(
            num_radial, cutoff=cutoff, envelope_p=self.envelope_p
        )
        self.spherical_basis = self.spherical_type(
            num_spherical, num_radial, cutoff=cutoff, envelope_p=self.envelope_p
        )
        self.embedding_block = self.embedding_type(
            num_radial, hidden_dim, max_atomic_number
        )

    def forward(self, batch: Batch) -> Tensor:
        atomic_number, pos, edge_index, graph_batch, num_graphs = spatial_batch(
            batch, "dimenet_edge_index", self.max_atomic_number, reciprocal=True
        )
        source, target = edge_index
        distances = torch.linalg.vector_norm(pos[target] - pos[source], dim=-1)
        if ((distances <= 0) | (distances > self.cutoff)).any():
            raise ValueError(
                "batch.dimenet_edge_index must contain nonzero radius edges within the fixed cutoff"
            )

        rbf = self.radial_basis(distances)
        idx_kj, idx_ji = self._triplets(batch, edge_index)
        if idx_kj.numel():
            cosines = self._triplet_angle_cosines(
                pos, edge_index, distances, idx_kj, idx_ji
            )
            sbf = self.spherical_basis.forward_from_cosine(distances[idx_kj], cosines)
        else:
            sbf = rbf.new_empty((0, self.num_spherical * self.num_radial))

        num_atoms = atomic_number.shape[0]
        messages = self.embedding_block(atomic_number, rbf, source, target)
        atom_outputs = self.output_blocks[0](messages, rbf, target, num_atoms)
        for interaction, output in zip(
            self.interaction_blocks, self.output_blocks[1:], strict=True
        ):
            messages = interaction(messages, rbf, sbf, idx_kj, idx_ji)
            atom_outputs = atom_outputs + output(messages, rbf, target, num_atoms)
        return scatter(
            atom_outputs, graph_batch, dim=0, dim_size=num_graphs, reduce=self.readout
        )

    @staticmethod
    def _triplets(batch: Batch, edge_index: Tensor) -> tuple[Tensor, Tensor]:
        triplets = getattr(batch, "dimenet_triplet_edge_index", None)
        if (
            not isinstance(triplets, Tensor)
            or triplets.ndim != 2
            or triplets.shape[0] != 2
            or triplets.dtype != torch.long
        ):
            raise ValueError(
                "batch.dimenet_triplet_edge_index must have shape [2, Q] and dtype torch.long"
            )
        if triplets.device != edge_index.device:
            raise ValueError("all DimeNet batch tensors must share the position device")

        incoming, outgoing = triplets
        if not triplets.numel():
            return incoming, outgoing
        edge_count = edge_index.shape[1]
        lower, upper = torch.aminmax(triplets)
        if lower < 0 or upper >= edge_count:
            raise ValueError(
                "batch.dimenet_triplet_edge_index contains an invalid directed-edge index"
            )
        source, target = edge_index
        if not torch.equal(target[incoming], source[outgoing]):
            raise ValueError(
                "batch.dimenet_triplet_edge_index must encode k -> j -> i paths"
            )
        if (source[incoming] == target[outgoing]).any():
            raise ValueError(
                "batch.dimenet_triplet_edge_index must exclude immediate backtracking"
            )
        if torch.unique(incoming * edge_count + outgoing).numel() != incoming.numel():
            raise ValueError(
                "batch.dimenet_triplet_edge_index must not contain duplicate triplets"
            )
        return incoming, outgoing

    @staticmethod
    def _triplet_angle_cosines(
        pos: Tensor,
        edge_index: Tensor,
        edge_distances: Tensor,
        idx_kj: Tensor,
        idx_ji: Tensor,
    ) -> Tensor:
        """Interior angle at j. Direct cosines preserve higher derivatives for collinear triplets."""
        source, target = edge_index
        k = source[idx_kj]
        j = target[idx_kj]
        incoming_direction = pos[k] - pos[j]
        outgoing_direction = pos[target[idx_ji]] - pos[j]
        dot = (incoming_direction * outgoing_direction).sum(dim=-1)
        return dot / (edge_distances[idx_kj] * edge_distances[idx_ji])


class DimeNet2020(DirectionalMessagePassing):
    """Bilinear DimeNet with interior angles and additive readout."""

    interaction_type = InteractionBlock

    def __init__(
        self,
        hidden_dim: int = 128,
        num_blocks: int = 6,
        num_bilinear: int = 8,
        num_spherical: int = 7,
        num_radial: int = 6,
        num_before_skip: int = 1,
        num_after_skip: int = 2,
        num_dense_output: int = 3,
        max_atomic_number: int = DIMENET_MAX_ATOMIC_NUMBER,
        output_initializer: str = "zeros",
        num_targets: int = 1,
    ) -> None:
        for value, name in (
            (hidden_dim, "hidden_dim"),
            (num_blocks, "num_blocks"),
            (num_bilinear, "num_bilinear"),
            (num_spherical, "num_spherical"),
            (num_radial, "num_radial"),
            (max_atomic_number, "max_atomic_number"),
            (num_targets, "num_targets"),
        ):
            positive_int(value, name)
        nonnegative_int(num_before_skip, "num_before_skip")
        nonnegative_int(num_after_skip, "num_after_skip")
        nonnegative_int(num_dense_output, "num_dense_output")
        if output_initializer not in {"zeros", "glorot_orthogonal"}:
            raise ValueError(
                "output_initializer must be 'zeros' or 'glorot_orthogonal'"
            )

        super().__init__(
            hidden_dim, num_radial, num_spherical, max_atomic_number, DIMENET_CUTOFF
        )
        self.num_blocks = num_blocks
        self.num_bilinear = num_bilinear
        self.num_before_skip = num_before_skip
        self.num_after_skip = num_after_skip
        self.num_dense_output = num_dense_output
        self.output_initializer = output_initializer
        self.num_targets = num_targets

        self.interaction_blocks = nn.ModuleList(
            self.interaction_type(
                hidden_dim,
                num_bilinear,
                num_spherical,
                num_radial,
                num_before_skip=num_before_skip,
                num_after_skip=num_after_skip,
            )
            for _ in range(num_blocks)
        )
        self.output_blocks = nn.ModuleList(
            OutputBlock(
                num_radial,
                hidden_dim,
                num_targets,
                num_dense_output=num_dense_output,
                output_initializer=output_initializer,
            )
            for _ in range(num_blocks + 1)
        )


__all__ = ["DimeNet2020"]
