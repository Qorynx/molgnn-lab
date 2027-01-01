"""Scalar extensive GemNet-T and GemNet-Q from the authors' PyTorch port."""

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from ..variance_calibration import CalibratedModel
from .basis import CircularBasis, RadialBasis
from .constants import GEMNET_CUTOFF, GEMNET_INTERACTION_CUTOFF
from .model import GemNetGraph, GemNetQ, GemNetT
from .source_basis import SourceTensorBasis, angle, quadruplet_angles
from .source_layers import (
    DownProjection,
    EnergyBlock,
    PathBasis,
    Projection,
    SourceEdge,
    SourceInteraction,
    Widths,
)


def source_name(key: str) -> str:
    """Normalize author aliases without discarding a disagreeing tensor."""
    return (
        key.replace(".linear.weight", ".weight")
        .replace(".seq_energy.", ".layers.")
        .replace(".scale_factor", ".value")
        .replace(".dense_db.", ".edge.")
        .replace(".dense_ba.", ".edge.")
        .replace(".quad_interaction.mlp_sbf.", ".quad_interaction.bilinear.")
        .replace(".trip_interaction.mlp_cbf.", ".trip_interaction.bilinear.")
        .replace(".scale_sbf_sum.", ".sum_scale.")
        .replace(".scale_cbf_sum.", ".sum_scale.")
        .replace("atom_emb.embeddings.", "atom_emb.")
    )


class SourceGemNet(CalibratedModel, GemNetGraph):
    calibration_policy = "gemnet_train_first_25_batches_sequential_v1"
    calibration_batches = 25
    max_atomic_number = 93
    cutoff = GEMNET_CUTOFF
    interaction_cutoff = GEMNET_INTERACTION_CUTOFF
    epsilon = 1e-8
    use_quadruplets: bool

    def __init__(
        self,
        num_targets: int,
        *,
        num_spherical: int = 7,
        num_radial: int = 6,
        num_blocks: int = 4,
        emb_size_atom: int = 128,
        emb_size_edge: int = 128,
        emb_size_trip: int = 64,
        emb_size_quad: int = 32,
        emb_size_rbf: int = 16,
        emb_size_cbf: int = 16,
        emb_size_sbf: int = 32,
        emb_size_bil_trip: int = 64,
        emb_size_bil_quad: int = 32,
        num_before_skip: int = 1,
        num_after_skip: int = 1,
        num_concat: int = 1,
        num_atom: int = 2,
        cutoff: float = 5.0,
        int_cutoff: float = 10.0,
        envelope_exponent: int = 5,
    ):
        super().__init__()
        if num_targets != 1 or (cutoff, int_cutoff, envelope_exponent) != (
            self.cutoff,
            self.interaction_cutoff,
            5,
        ):
            raise ValueError(
                "The scalar GemNet profiles require cutoffs 5/10 and envelope exponent 5"
            )
        widths = Widths(
            emb_size_atom,
            emb_size_edge,
            emb_size_trip,
            emb_size_quad,
            emb_size_rbf,
            emb_size_cbf,
            emb_size_sbf,
            emb_size_bil_trip,
            emb_size_bil_quad,
        )
        if (
            min(
                num_blocks,
                num_before_skip + 1,
                num_after_skip + 1,
                num_concat + 1,
                num_atom + 1,
            )
            < 1
        ):
            raise ValueError(
                "GemNet requires positive depth and non-negative residual counts"
            )
        if min(num_spherical, num_radial, *vars(widths).values()) < 2:
            raise ValueError(
                "GemNet release basis and hidden dimensions must be at least two"
            )
        self.num_blocks = num_blocks
        self.rbf_basis = RadialBasis(num_radial, cutoff)
        if self.use_quadruplets:
            self.cbf_basis = CircularBasis(num_spherical, num_radial, int_cutoff)
            self.sbf_basis = SourceTensorBasis(num_spherical, num_radial, cutoff)
            self.mlp_rbf4 = Projection(num_radial, widths.rbf)
            self.mlp_cbf4 = Projection(num_radial * num_spherical, widths.cbf)
            self.mlp_sbf4 = DownProjection(num_spherical**2, num_radial, widths.sbf)
        self.cbf_basis3 = CircularBasis(num_spherical, num_radial, cutoff)
        self.mlp_rbf3 = Projection(num_radial, widths.rbf)
        self.mlp_cbf3 = DownProjection(num_spherical, num_radial, widths.cbf)
        self.mlp_rbf_h = Projection(num_radial, widths.rbf)
        self.mlp_rbf_out = Projection(num_radial, widths.rbf)
        self.atom_emb = nn.Embedding(self.max_atomic_number, widths.atom)
        nn.init.uniform_(self.atom_emb.weight, -math.sqrt(3), math.sqrt(3))
        self.edge_emb = SourceEdge(widths.atom, num_radial, widths.edge)
        self.int_blocks = nn.ModuleList(
            SourceInteraction(
                widths,
                index + 1,
                self.use_quadruplets,
                num_before_skip,
                num_after_skip,
                num_atom,
                num_concat,
            )
            for index in range(num_blocks)
        )
        self.out_blocks = nn.ModuleList(
            EnergyBlock(widths, num_atom, index) for index in range(num_blocks + 1)
        )

    def no_weight_decay(self) -> set[str]:
        return {"atom_emb.weight", "rbf_basis.frequencies"}

    @torch.no_grad()
    def scale_shared_grads(self) -> None:
        layers = [self.mlp_rbf3, self.mlp_cbf3, self.mlp_rbf_h]
        if self.use_quadruplets:
            layers.extend([self.mlp_rbf4, self.mlp_cbf4, self.mlp_sbf4])
        for layer in layers:
            if layer.weight.grad is not None:
                layer.weight.grad.div_(self.num_blocks)
        if self.mlp_rbf_out.weight.grad is not None:
            self.mlp_rbf_out.weight.grad.div_(self.num_blocks + 1)

    def load_release_weights(self, state: Mapping[str, Tensor]) -> None:
        weights = {}
        for key, value in state.items():
            name = source_name(key)
            if name in weights and not torch.equal(weights[name], value):
                raise ValueError(f"Inconsistent GemNet release aliases for {name}")
            weights[name] = value
        expected = dict(self.named_parameters()) | {
            key: site.value for key, site in self._scales().items()
        }
        if set(weights) != set(expected):
            raise ValueError(
                f"Unmatched GemNet weights: {sorted(set(weights) ^ set(expected))}"
            )
        if any(
            value.shape != expected[key].shape or not torch.isfinite(value).all()
            for key, value in weights.items()
        ):
            raise ValueError("GemNet release has invalid tensor values or dimensions")
        self._factor_values(weights)
        self.load_state_dict({**self.state_dict(), **weights})

    def _triplets(
        self, batch: Batch, displacement: Tensor, distance: Tensor, radial: Tensor
    ) -> PathBasis:
        reduce, expand = batch.gemnet_triplet_edge_index
        angles = angle(displacement[reduce], displacement[expand])
        return PathBasis(
            self.mlp_rbf3(radial),
            self.mlp_cbf3(self.cbf_basis3.radial_components(distance)),
            self.cbf_basis3.angular_components(angles.cos()),
            reduce,
            expand,
        )

    def _quadruplets(self, batch: Batch, distance: Tensor, radial: Tensor) -> PathBasis:
        db, abd, lengths, angles, polar, azimuth = quadruplet_angles(batch)
        return PathBasis(
            self.mlp_rbf4(radial),
            self.mlp_sbf4(self.sbf_basis.radial_components(distance)),
            self.sbf_basis.harmonics(polar, azimuth),
            batch.gemnet_quadruplet_edge_index[0],
            db,
            self.mlp_cbf4(self.cbf_basis.flattened(lengths, angles.cos())),
            abd,
        )

    def forward(self, batch: Batch) -> Tensor:
        self.require_calibration()
        self._validate_batch(batch)
        edges = batch.gemnet_edge_index
        displacement = batch.pos[edges[0]] - batch.pos[edges[1]]
        distance = displacement.norm(dim=-1)
        if (distance == 0).any():
            raise ValueError(
                "GemNet source requires distinct positions for linked atoms"
            )
        radial = self.rbf_basis(distance)
        atoms = self.atom_emb(batch.atomic_number - 1)
        messages = self.edge_emb(atoms, radial, edges)
        triplet = self._triplets(batch, displacement, distance, radial)
        quad = (
            self._quadruplets(batch, distance, radial) if self.use_quadruplets else None
        )
        atom_features = self.mlp_rbf_h(radial)
        out_features = self.mlp_rbf_out(radial)
        energy = self.out_blocks[0](atoms, messages, out_features, edges[1])
        for block, head in zip(self.int_blocks, self.out_blocks[1:], strict=True):
            atoms, messages = block(
                atoms,
                messages,
                edges,
                batch.gemnet_reverse_edge_index,
                atom_features,
                triplet,
                quad,
            )
            energy = energy + head(atoms, messages, out_features, edges[1])
        return scatter(energy, batch.batch, dim_size=batch.num_graphs, reduce="sum")


class SourceGemNetT(SourceGemNet):
    use_quadruplets = False
    required_batch_fields = GemNetT.required_batch_fields


class SourceGemNetQ(SourceGemNet):
    use_quadruplets = True
    required_batch_fields = GemNetQ.required_batch_fields
