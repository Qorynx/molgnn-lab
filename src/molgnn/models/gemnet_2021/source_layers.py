"""GemNet-PyTorch block order, input conventions, initialization and variance references."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from ..variance_calibration import VarianceScale
from .basis import TensorBasis, _associated_legendre
from .geometry import _vector_rejection
from .layers import BasisDownProjection, EfficientBilinear


def angle(left: Tensor, right: Tensor) -> Tensor:
    cross = torch.linalg.cross(left, right, dim=-1).norm(dim=-1)
    return torch.atan2(cross.clamp_min(1e-9), (left * right).sum(-1))


class SourceTensorBasis(TensorBasis):
    def harmonics(self, polar: Tensor, azimuth: Tensor) -> Tensor:
        cosine, sine = torch.cos(polar), torch.sin(polar)
        values = []
        for degree in range(self.num_spherical):
            # basis_utils.real_sph_harm fills a Python list by signed m index.
            for order in (*range(degree + 1), *range(-degree, 0)):
                magnitude = abs(order)
                legendre = _associated_legendre(degree, magnitude, cosine, sine)
                norm = math.sqrt(
                    (2 * degree + 1)
                    / (4 * math.pi)
                    * math.factorial(degree - magnitude)
                    / math.factorial(degree + magnitude)
                )
                value = legendre * norm
                if magnitude:
                    phase = (
                        torch.cos(order * azimuth)
                        if order > 0
                        else torch.sin(magnitude * azimuth)
                    )
                    value = value * (math.sqrt(2) * (-1) ** magnitude) * phase
                values.append(value)
        return torch.stack(values, dim=-1)


def _expand_db(edges: Tensor, centers: Tensor, num_nodes: int) -> tuple[Tensor, Tensor]:
    source, target = edges
    counts = torch.bincount(target, minlength=num_nodes)
    order = torch.argsort(target * num_nodes + source)
    lengths = counts[centers]
    central = torch.repeat_interleave(
        torch.arange(len(centers), device=edges.device), lengths
    )
    starts = (counts.cumsum(0) - counts)[centers]
    offsets = starts - (lengths.cumsum(0) - lengths)
    neighbors = order[
        torch.arange(len(central), device=edges.device) + offsets[central]
    ]
    return central, neighbors


def _lookup_paths(
    central: Tensor,
    neighbors: Tensor,
    interaction_ids: Tensor,
    db: Tensor,
    edge_count: int,
) -> Tensor:
    # Local PyG ordering is per molecule. Use integer edge identities, not assumptions about a global half-edge order.
    keys, order = torch.sort(central * edge_count + neighbors)
    query = interaction_ids * edge_count + db
    return order[torch.searchsorted(keys, query)]


def quadruplet_angles(
    batch: Batch,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    pos, edges = batch.pos, batch.gemnet_edge_index
    centers, endpoints = batch.gemnet_interaction_edge_index
    reduce, expand = batch.gemnet_quadruplet_edge_index
    interaction = batch.gemnet_quadruplet_interaction_index
    central, db = _expand_db(edges, centers, len(pos))
    abd = _lookup_paths(central, db, interaction, expand, edges.shape[1])
    ab = pos[centers] - pos[endpoints]
    ba = -ab[central]
    bd = pos[edges[0, db]] - pos[centers[central]]
    ac = pos[edges[0, reduce]] - pos[edges[1, reduce]]
    left = _vector_rejection(ac, ab[interaction], epsilon=1e-12)
    right = _vector_rejection(bd, ba, epsilon=1e-12)
    polar = angle(ab[interaction], ac)
    azimuth = angle(left, right[abd])
    return db, abd, ab[central].norm(dim=-1), angle(ba, bd), polar, azimuth


@dataclass(frozen=True)
class Widths:
    atom: int
    edge: int
    trip: int
    quad: int
    rbf: int
    cbf: int
    sbf: int
    bil_trip: int
    bil_quad: int


@dataclass(frozen=True)
class PathBasis:
    radial: Tensor
    projected: Tensor
    angular: Tensor
    reduce: Tensor
    expand: Tensor
    circular: Tensor | None = None
    expand_abd: Tensor | None = None


@torch.no_grad()
def _orthogonal(weight: Tensor) -> None:
    nn.init.orthogonal_(weight)
    axes = (0, 1) if weight.ndim == 3 else (1,)
    fan_in = math.prod(weight.shape[axis] for axis in axes)
    variance, mean = torch.var_mean(weight, dim=axes, unbiased=True, keepdim=True)
    weight.copy_((weight - mean) / torch.sqrt(variance + 1e-6) * (1 / fan_in) ** 0.5)


class DownProjection(BasisDownProjection):
    def reset_parameters(self) -> None:
        _orthogonal(self.weight)


class _Bilinear(EfficientBilinear):
    def reset_parameters(self) -> None:
        _orthogonal(self.weight)


class Projection(nn.Linear):
    def __init__(self, inputs: int, outputs: int, *, activate: bool = False):
        super().__init__(inputs, outputs, bias=False)
        self.activate = activate
        _orthogonal(self.weight)

    def forward(self, tensor: Tensor) -> Tensor:
        result = super().forward(tensor)
        return torch.nn.functional.silu(result) * (1 / 0.6) if self.activate else result


class _Residual(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.dense_mlp = nn.Sequential(
            Projection(width, width, activate=True),
            Projection(width, width, activate=True),
        )

    def forward(self, tensor: Tensor) -> Tensor:
        return (tensor + self.dense_mlp(tensor)) * (1 / math.sqrt(2))


class SourceEdge(nn.Module):
    def __init__(self, atom: int, inputs: int, edge: int):
        super().__init__()
        self.dense = Projection(2 * atom + inputs, edge, activate=True)

    def forward(self, atoms: Tensor, values: Tensor, edges: Tensor) -> Tensor:
        source, target = edges
        return self.dense(torch.cat((atoms[source], atoms[target], values), -1))


class _AtomBlock(nn.Module):
    def __init__(self, widths: Widths, num_atom: int, name: str):
        super().__init__()
        self.dense_rbf = Projection(widths.rbf, widths.edge)
        self.scale_sum = VarianceScale(name + "_sum")
        self.layers = nn.Sequential(
            Projection(widths.edge, widths.atom, activate=True),
            *(_Residual(widths.atom) for _ in range(num_atom)),
        )

    def forward(
        self, atoms: Tensor, messages: Tensor, radial: Tensor, target: Tensor
    ) -> Tensor:
        values = messages * self.dense_rbf(radial)
        pooled = scatter(values, target, dim_size=len(atoms), reduce="sum")
        return self.layers(self.scale_sum(pooled, messages))


class EnergyBlock(_AtomBlock):
    def __init__(self, widths: Widths, num_atom: int, index: int):
        super().__init__(widths, num_atom, f"OutBlock_{index}")
        # The release re-creates this filter after the atom MLP and reinitializes the output a second time.
        self.dense_rbf = Projection(widths.rbf, widths.edge)
        self.out_energy = Projection(widths.atom, 1)
        _orthogonal(self.out_energy.weight)

    def forward(
        self, atoms: Tensor, messages: Tensor, radial: Tensor, target: Tensor
    ) -> Tensor:
        return self.out_energy(super().forward(atoms, messages, radial, target))


class _InteractionPath(nn.Module):
    def __init__(self, widths: Widths, index: int, quadruplet: bool):
        super().__init__()
        name = f"QuadInteraction_{index}" if quadruplet else f"TripInteraction_{index}"
        hidden = widths.quad if quadruplet else widths.trip
        output = widths.bil_quad if quadruplet else widths.bil_trip
        self.edge = Projection(widths.edge, widths.edge, activate=True)
        self.mlp_rbf = Projection(widths.rbf, widths.edge)
        self.scale_rbf = VarianceScale(name + "_had_rbf")
        if quadruplet:
            self.mlp_cbf = Projection(widths.cbf, hidden)
            self.scale_cbf = VarianceScale(name + "_had_cbf")
        self.bilinear = _Bilinear(
            hidden, widths.sbf if quadruplet else widths.cbf, output
        )
        self.sum_scale = VarianceScale(
            name + ("_sum_sbf" if quadruplet else "_sum_cbf")
        )
        self.down_projection = Projection(widths.edge, hidden, activate=True)
        self.up_projection_ca = Projection(output, widths.edge, activate=True)
        self.up_projection_ac = Projection(output, widths.edge, activate=True)

    def forward(self, messages: Tensor, basis: PathBasis, reverse: Tensor) -> Tensor:
        features = self.edge(messages)
        filtered = self.scale_rbf(features * self.mlp_rbf(basis.radial), features)
        incoming = self.down_projection(filtered)[basis.expand]
        if basis.circular is not None:
            # This variance is fitted over all a-b-d triples, before the four-distinct-atoms mask.
            incoming = self.scale_cbf(incoming * self.mlp_cbf(basis.circular), incoming)
            incoming = incoming[basis.expand_abd]
        total = self.bilinear(basis.projected, basis.angular, incoming, basis.reduce)
        total = self.sum_scale(total, incoming)
        return (
            self.up_projection_ca(total) + self.up_projection_ac(total)[reverse]
        ) * (1 / math.sqrt(2))


class SourceInteraction(nn.Module):
    def __init__(
        self,
        widths: Widths,
        index: int,
        quadruplets: bool,
        num_before_skip: int,
        num_after_skip: int,
        num_atom: int,
        num_concat: int,
    ):
        super().__init__()
        self.dense_ca = Projection(widths.edge, widths.edge, activate=True)
        self.quad_interaction = (
            _InteractionPath(widths, index, True) if quadruplets else None
        )
        self.trip_interaction = _InteractionPath(widths, index, False)
        self.layers_before_skip = nn.Sequential(
            *(_Residual(widths.edge) for _ in range(num_before_skip))
        )
        self.layers_after_skip = nn.Sequential(
            *(_Residual(widths.edge) for _ in range(num_after_skip))
        )
        self.atom_update = _AtomBlock(widths, num_atom, f"AtomUpdate_{index}")
        self.concat_layer = SourceEdge(widths.atom, widths.edge, widths.edge)
        self.residual_m = nn.Sequential(
            *(_Residual(widths.edge) for _ in range(num_concat))
        )

    def forward(
        self,
        atoms: Tensor,
        messages: Tensor,
        edges: Tensor,
        reverse: Tensor,
        radial: Tensor,
        triplets: PathBasis,
        quadruplets: PathBasis | None,
    ) -> tuple[Tensor, Tensor]:
        update = self.dense_ca(messages) + self.trip_interaction(
            messages, triplets, reverse
        )
        if self.quad_interaction is not None:
            update = (
                update + self.quad_interaction(messages, quadruplets, reverse)
            ) * (1 / math.sqrt(3))
        else:
            update = update * (1 / math.sqrt(2))
        messages = self.layers_after_skip(
            (messages + self.layers_before_skip(update)) * (1 / math.sqrt(2))
        )
        atoms = (atoms + self.atom_update(atoms, messages, radial, edges[1])) * (
            1 / math.sqrt(2)
        )
        correction = self.residual_m(self.concat_layer(atoms, messages, edges))
        return atoms, (messages + correction) * (1 / math.sqrt(2))
