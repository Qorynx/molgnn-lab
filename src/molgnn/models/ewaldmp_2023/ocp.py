"""Non-periodic OCP PaiNN with the EwaldMP OE62 interaction and readout."""

import itertools
import math

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.nn.models.schnet import GaussianSmearing
from torch_geometric.utils import scatter

from ...data import MolecularData
from ...transforms.base import TransformError, with_shared_geometry
from ..gemnet_2021.basis import PolynomialEnvelope
from ..variance_calibration import CalibratedModel, VarianceScale
from .fourier import voxel_damping
from .layers import EwaldBlock, EwaldDense, ScaledSiLU


def add_ewald_ocp_inputs(data: MolecularData) -> MolecularData:
    if getattr(data, "batch", None) is not None:
        raise TransformError("OCP graphs are built before batching")
    result = with_shared_geometry(data)
    if result.atomic_number.max() > 83:
        raise TransformError("OCP PaiNN accepts atomic numbers 1 through 83")
    delta = result.pos[:, None] - result.pos[None, :]
    mask = delta.square().sum(-1) < 6.0**2
    mask.fill_diagonal_(False)
    if (mask.sum(1) > 50).any():
        raise TransformError(
            "OE62 neighbor truncation above 50 requires the release radius backend"
        )
    target, source = mask.tril(-1).nonzero(as_tuple=True)
    if not source.numel():
        raise TransformError(
            "OCP PaiNN needs at least one pair within 6 angstroms per molecule"
        )
    half = torch.stack((source, target))
    result.ewald_edge_index = torch.cat((half, half.flip(0)), dim=1)
    return result


def svd_frame(positions: Tensor, ptr: Tensor) -> Tensor:
    frames = []
    offsets = ptr.tolist()
    for start, end in itertools.pairwise(offsets):
        centered = positions[start:end] - positions[start:end].mean(0)
        if end - start > 2:
            _, singular, rotation = torch.svd(centered)
            if centered.requires_grad:
                # A tied singular subspace has no unique derivative of its frame.
                tolerance = (
                    singular[0] * (end - start) * torch.finfo(centered.dtype).eps
                )
                if (singular.diff().abs() <= tolerance).any():
                    rotation = rotation.detach()
            centered = centered @ rotation
        frames.append(centered)
    return torch.cat(frames)


class _GaussianBasis(nn.Module):
    def __init__(self, size: int, cutoff: float) -> None:
        super().__init__()
        self.inv_cutoff = 1 / cutoff
        self.envelope = PolynomialEnvelope(5)
        self.rbf = GaussianSmearing(0.0, 1.0, size)

    def forward(self, distances: Tensor) -> Tensor:
        scaled = distances * self.inv_cutoff
        return self.envelope(scaled)[:, None] * self.rbf(scaled)


def _voxel_grid(size: int, cutoff: float, spacing: float) -> tuple[Tensor, Tensor]:
    radius = cutoff / spacing
    axis = torch.arange(-radius, radius + 1, dtype=torch.float32)
    cartesian = torch.cartesian_prod(axis, axis, axis)
    grid = cartesian[len(cartesian) // 2 + 1 :] @ (torch.eye(3) * spacing)
    grid = grid[grid.square().sum(-1) <= cutoff**2]
    basis = _GaussianBasis(size, cutoff + (0.1 if size <= 48 else 0.25))
    return grid, basis(grid.norm(dim=-1))


def _initialize(*layers: nn.Linear) -> None:
    for layer in layers:
        nn.init.xavier_uniform_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


class _Message(nn.Module):
    def __init__(self, width: int, num_rbf: int) -> None:
        super().__init__()
        self.x_proj = nn.Sequential(
            nn.Linear(width, width), ScaledSiLU(), nn.Linear(width, width * 3)
        )
        self.rbf_proj = nn.Linear(num_rbf, width * 3)
        self.x_layernorm = nn.LayerNorm(width)
        self.inv_sqrt_h = 1 / math.sqrt(width)
        _initialize(self.x_proj[0], self.x_proj[2], self.rbf_proj)

    def forward(
        self,
        scalar: Tensor,
        vector: Tensor,
        edges: Tensor,
        radial: Tensor,
        direction: Tensor,
    ) -> tuple[Tensor, Tensor]:
        source, target = edges
        atom = self.x_proj(self.x_layernorm(scalar))
        values, gate, axis = (atom[source] * self.rbf_proj(radial)).chunk(3, -1)
        messages = (
            vector[source] * (gate * (1 / math.sqrt(3)))[:, None]
            + axis[:, None] * direction[..., None]
        )
        return (
            scatter(values, target, dim_size=len(scalar), reduce="sum"),
            scatter(
                messages * self.inv_sqrt_h, target, dim_size=len(scalar), reduce="sum"
            ),
        )


class _Update(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.vec_proj = nn.Linear(width, width * 2, bias=False)
        self.xvec_proj = nn.Sequential(
            nn.Linear(width * 2, width), ScaledSiLU(), nn.Linear(width, width * 3)
        )
        self.inv_sqrt_h = 1 / math.sqrt(width)
        _initialize(self.vec_proj, self.xvec_proj[0], self.xvec_proj[2])

    def forward(self, scalar: Tensor, vector: Tensor) -> tuple[Tensor, Tensor]:
        left, right = self.vec_proj(vector).chunk(2, -1)
        dot = (left * right).sum(1) * self.inv_sqrt_h
        norm = torch.sqrt(right.square().sum(1) + 1e-8)
        offset, weight, gate = self.xvec_proj(torch.cat((scalar, norm), -1)).chunk(
            3, -1
        )
        return (offset + weight * dot) * (1 / math.sqrt(2)), gate[:, None] * left


class OCPPaiNNEwald(CalibratedModel):
    calibration_batches = 16
    calibration_policy = "ocp_train_first_16_batches_sequential_v1"
    fixed_factors = ()
    required_batch_fields = ("atomic_number", "pos", "ewald_edge_index", "batch", "ptr")

    def __init__(
        self,
        num_targets: int,
        *,
        hidden_channels: int = 512,
        num_layers: int = 4,
        num_rbf: int = 128,
        cutoff: float = 6.0,
        max_neighbors: int = 50,
        k_cutoff: float = 0.6,
        delta_k: float = 0.2,
        num_k_rbf: int = 128,
        downprojection_size: int = 8,
        num_hidden: int = 0,
    ):
        super().__init__()
        if num_targets != 1 or (cutoff, max_neighbors, k_cutoff, delta_k) != (
            6.0,
            50,
            0.6,
            0.2,
        ):
            raise ValueError(
                "OCP OE62 requires the aperiodic 6 angstrom, 50-neighbor, 0.6/0.2 scalar profile"
            )
        if (
            num_layers < 1
            or min(hidden_channels, num_rbf, num_k_rbf, downprojection_size) < 2
        ):
            raise ValueError(
                "OCP PaiNN requires positive depth and widths of at least two"
            )
        if self.fixed_factors and (
            hidden_channels,
            num_layers,
            num_rbf,
            num_k_rbf,
            downprojection_size,
            num_hidden,
        ) != (512, 4, 128, 128, 8, 0):
            raise ValueError("The released OE62 scales require the exact OE62 model")
        self.delta_k = delta_k
        grid, frequency = _voxel_grid(num_k_rbf, k_cutoff, delta_k)
        self.register_buffer("k_grid", grid)
        self.register_buffer("k_rbf_values", frequency)
        shared = EwaldDense(num_k_rbf, downprojection_size, activate=False)
        self.ewald_blocks = nn.ModuleList(
            EwaldBlock(
                shared,
                hidden_dim=hidden_channels,
                downprojection_size=downprojection_size,
                num_hidden=num_hidden,
                update_scale=0.01,
            )
            for _ in range(num_layers)
        )
        self.atom_emb = nn.Embedding(83, hidden_channels)
        nn.init.uniform_(self.atom_emb.weight, -math.sqrt(3), math.sqrt(3))
        self.radial_basis = _GaussianBasis(num_rbf, cutoff)
        self.message_layers = nn.ModuleList()
        self.update_layers = nn.ModuleList()
        self.scales = nn.ModuleList()
        for index in range(num_layers):
            self.message_layers.append(_Message(hidden_channels, num_rbf))
            self.update_layers.append(_Update(hidden_channels))
            value = self.fixed_factors[index] if self.fixed_factors else None
            self.scales.append(VarianceScale(f"upd_out_scalar_scale_{index}", value))
        self.out_energy = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            ScaledSiLU(),
            nn.Linear(hidden_channels // 2, 1),
        )
        _initialize(self.out_energy[0], self.out_energy[2])

    def forward(self, batch: Batch) -> Tensor:
        self.require_calibration()
        source, target = batch.ewald_edge_index
        if (batch.batch[source] != batch.batch[target]).any():
            raise ValueError("OCP edges must stay within molecules")
        delta = batch.pos[source] - batch.pos[target]
        distance = delta.norm(dim=-1).clamp_min(1.0e-6)
        direction = delta / distance[:, None]
        radial = self.radial_basis(distance)
        positions = svd_frame(batch.pos, batch.ptr)
        dot = (positions[:, None] * self.k_grid).sum(-1)
        damping = voxel_damping(positions, self.delta_k)
        scalar = self.atom_emb(batch.atomic_number - 1)
        vector = scalar.new_zeros(len(scalar), 3, scalar.size(1))
        for fourier, message, update, scale in zip(
            self.ewald_blocks,
            self.message_layers,
            self.update_layers,
            self.scales,
            strict=True,
        ):
            far = fourier(
                scalar, dot, damping, self.k_rbf_values, batch.batch, batch.num_graphs
            )
            values, vectors = message(
                scalar, vector, batch.ewald_edge_index, radial, direction
            )
            scalar = (scalar + values + far) * (3**-0.5)
            vector = vector + vectors
            values, vectors = update(scalar, vector)
            scalar = scale(scalar + values)
            vector = vector + vectors
        return scatter(
            self.out_energy(scalar),
            batch.batch,
            dim_size=batch.num_graphs,
            reduce="sum",
        )


class ReleasedOCPPaiNNEwald(OCPPaiNNEwald):
    calibration_batches = 0
    calibration_policy = "ocp_fixed_oe62_release_v1"
    fixed_factors = (
        2.111246347427368,
        1.5981072187423706,
        1.6075211763381958,
        1.6305955648422241,
    )
