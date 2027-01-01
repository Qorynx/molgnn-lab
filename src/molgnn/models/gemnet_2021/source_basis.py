"""Geometry of the PyTorch release, including pre-mask a-b-d paths for GemNet-Q."""

import math

import torch
from torch import Tensor
from torch_geometric.data import Batch

from .basis import TensorBasis, _associated_legendre
from .geometry import _vector_rejection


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
