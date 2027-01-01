"""DimeNet++ with directed turning angles and factorized interactions."""

from __future__ import annotations

from torch import Tensor, nn

from ..contracts import nonnegative_int, positive_float, positive_int
from ..dimenet_2020.constants import DIMENET_CUTOFF
from ..dimenet_2020.model import DirectionalMessagePassing
from .layers import InteractionPPBlock, OutputPPBlock


class DimeNetPlusPlus2020(DirectionalMessagePassing):
    interaction_type = InteractionPPBlock

    def __init__(
        self,
        hidden_dim: int = 128,
        interaction_dim: int = 64,
        basis_dim: int = 8,
        output_dim: int = 256,
        num_blocks: int = 4,
        num_spherical: int = 7,
        num_radial: int = 6,
        num_before_skip: int = 1,
        num_after_skip: int = 2,
        num_dense_output: int = 3,
        cutoff: float = DIMENET_CUTOFF,
        max_atomic_number: int = 118,
        output_initializer: str = "zeros",
        readout: str = "sum",
        num_targets: int = 1,
    ) -> None:
        for value, name in (
            (hidden_dim, "hidden_dim"),
            (interaction_dim, "interaction_dim"),
            (basis_dim, "basis_dim"),
            (output_dim, "output_dim"),
            (num_blocks, "num_blocks"),
            (num_spherical, "num_spherical"),
            (num_radial, "num_radial"),
            (max_atomic_number, "max_atomic_number"),
            (num_targets, "num_targets"),
        ):
            positive_int(value, name)
        nonnegative_int(num_before_skip, "num_before_skip")
        nonnegative_int(num_after_skip, "num_after_skip")
        nonnegative_int(num_dense_output, "num_dense_output")
        positive_float(cutoff, "cutoff")
        if abs(float(cutoff) - DIMENET_CUTOFF) > 1e-6:
            raise ValueError(
                "cutoff must equal the transform's fixed "
                f"DIMENET_CUTOFF={DIMENET_CUTOFF}; got {cutoff}"
            )
        if output_initializer not in {"zeros", "glorot_orthogonal"}:
            raise ValueError(
                "output_initializer must be 'zeros' or 'glorot_orthogonal'"
            )
        if readout not in {"sum", "mean"}:
            raise ValueError("readout must be 'sum' or 'mean'")

        super().__init__(
            hidden_dim, num_radial, num_spherical, max_atomic_number, float(cutoff)
        )
        self.interaction_dim = interaction_dim
        self.basis_dim = basis_dim
        self.output_dim = output_dim
        self.num_blocks = num_blocks
        self.num_before_skip = num_before_skip
        self.num_after_skip = num_after_skip
        self.num_dense_output = num_dense_output
        self.output_initializer = output_initializer
        self.readout = readout
        self.num_targets = num_targets

        self.interaction_blocks = nn.ModuleList(
            self.interaction_type(
                hidden_dim=hidden_dim,
                interaction_dim=interaction_dim,
                basis_dim=basis_dim,
                num_spherical=num_spherical,
                num_radial=num_radial,
                num_before_skip=num_before_skip,
                num_after_skip=num_after_skip,
            )
            for _ in range(num_blocks)
        )
        self.output_blocks = nn.ModuleList(
            OutputPPBlock(
                num_radial=num_radial,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                num_targets=num_targets,
                num_dense_output=num_dense_output,
                output_initializer=output_initializer,
            )
            for _ in range(num_blocks + 1)
        )

    @staticmethod
    def _triplet_angle_cosines(
        pos: Tensor,
        edge_index: Tensor,
        edge_distances: Tensor,
        idx_kj: Tensor,
        idx_ji: Tensor,
    ) -> Tensor:
        """Directed angle between k -> j and j -> i, with the opposite cosine to the interior angle."""
        source, target = edge_index
        k = source[idx_kj]
        j = target[idx_kj]
        i = target[idx_ji]
        v_kj = pos[j] - pos[k]
        v_ji = pos[i] - pos[j]
        dot = (v_kj * v_ji).sum(dim=-1)
        return dot / (edge_distances[idx_kj] * edge_distances[idx_ji])


__all__ = ["DimeNetPlusPlus2020"]
