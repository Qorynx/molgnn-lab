"""SphereNet radius edges, non-backtracking triplets and torsion pairs (DIG 21476b0).

Keep the reference neighbor as the cyclic 2π fallback. The model recomputes
continuous geometry from positions to preserve coordinate gradients."""

from __future__ import annotations

import torch
from torch import Tensor

from ..data import MolecularData, sample_id_of
from ..models.spherenet_2022.constants import SPHERENET_CUTOFF
from .base import TransformError, geometry_inputs, geometry_is_proxy


def add_spherenet_inputs(data: MolecularData, *, dig: bool = False) -> MolecularData:
    """Attach SphereNet's radius/triplet/torsion index contract."""

    data = geometry_inputs(data)
    sample = sample_id_of(data)
    atomic_number, pos = data.atomic_number, data.pos

    if dig and torch.any(atomic_number > 94):
        raise TransformError(f"sample {sample} exceeds DIG's atomic number limit of 94")
    edge_index = _radius_edge_index(pos, sample=sample, dig=dig)
    triplet_edge_index = _triplet_edge_index(
        edge_index, num_nodes=atomic_number.shape[0]
    )
    torsion_pair_index = _torsion_pair_index(
        edge_index, triplet_edge_index, num_nodes=atomic_number.shape[0]
    )

    transformed = data.clone()
    transformed.spherenet_edge_index = edge_index
    transformed.spherenet_triplet_edge_index = triplet_edge_index
    transformed.spherenet_torsion_pair_index = torsion_pair_index
    transformed.spherenet_geometry_is_proxy = torch.tensor(
        [geometry_is_proxy(transformed)],
        dtype=torch.bool,
        device=pos.device,
    )
    return transformed


def _radius_edge_index(pos: Tensor, *, sample: int | str, dig: bool = False) -> Tensor:
    """Return source-major deterministic directed edges inside the cutoff."""

    node_count = pos.shape[0]
    nodes = torch.arange(node_count, dtype=torch.long, device=pos.device)
    source = nodes.repeat_interleave(node_count)
    target = nodes.repeat(node_count)
    pair_distances = torch.cdist(
        pos, pos, p=2, compute_mode="donot_use_mm_for_euclid_dist"
    ).reshape(-1)
    cutoff = pos.new_tensor(SPHERENET_CUTOFF)
    non_self = source != target
    if bool(((pair_distances == 0) & non_self).any()):
        raise TransformError(f"sample {sample} pos must not contain coincident atoms")
    if dig:
        keep = non_self & (pair_distances < cutoff)
        if torch.any(keep.view(node_count, node_count).sum(1) > 32):
            raise TransformError(f"sample {sample} exceeds DIG's 32-neighbor limit")
        return torch.stack((target[keep], source[keep]))
    keep = non_self & (pair_distances <= cutoff)
    return torch.stack((source[keep], target[keep]), dim=0).contiguous()


def _incoming_excluding_reverse(
    edge_index: Tensor, current: Tensor, num_nodes: int
) -> tuple[Tensor, Tensor]:
    """Collect k -> j for each selected j -> i, in source order within each center."""
    source, target = edge_index
    incoming = edge_index.new_full((num_nodes, num_nodes), -1)
    incoming[target, source] = torch.arange(source.numel(), device=source.device)
    candidates = incoming[source[current]]
    candidates.scatter_(1, target[current, None], -1)
    row, neighbor = (candidates >= 0).nonzero(as_tuple=True)
    return row, candidates[row, neighbor]


def _triplet_edge_index(edge_index: Tensor, *, num_nodes: int) -> Tensor:
    edges = torch.arange(edge_index.size(1), device=edge_index.device)
    current, incoming = _incoming_excluding_reverse(edge_index, edges, num_nodes)
    return torch.stack((incoming, current))


def _torsion_pair_index(
    edge_index: Tensor,
    triplet_edge_index: Tensor,
    *,
    num_nodes: int,
) -> Tensor:
    triplet, candidate = _incoming_excluding_reverse(
        edge_index, triplet_edge_index[1], num_nodes
    )
    return torch.stack((triplet, candidate))


__all__ = ["add_spherenet_inputs"]
