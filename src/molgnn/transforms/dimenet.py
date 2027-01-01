"""Coordinate-derived radius and triplet topology for DimeNet-2020."""

from __future__ import annotations

import torch
from torch import Tensor

from ..data import MolecularData, sample_id_of
from ..models.dimenet_2020.constants import DIMENET_CUTOFF
from .base import TransformError, geometry_inputs


def add_dimenet_inputs(
    data: MolecularData, *, source_order: bool = False
) -> MolecularData:
    """Attach DimeNet's directed radius graph and edge-indexed triplets."""

    data = geometry_inputs(data)
    sample = sample_id_of(data)
    atomic_number, pos = data.atomic_number, data.pos

    dimenet_edge_index = _radius_edge_index(pos, sample=sample)
    if source_order:
        dimenet_edge_index = dimenet_edge_index.flip(0)
    dimenet_triplet_edge_index = _triplet_edge_index(
        dimenet_edge_index, num_nodes=atomic_number.shape[0]
    )

    if source_order:
        # CSR rows are edge targets. Triplets follow each j->i and then each k->j.
        order = torch.argsort(dimenet_triplet_edge_index[1], stable=True)
        dimenet_triplet_edge_index = dimenet_triplet_edge_index[:, order]
    transformed = data.clone()
    transformed.dimenet_edge_index = dimenet_edge_index
    transformed.dimenet_triplet_edge_index = dimenet_triplet_edge_index
    return transformed


def _radius_edge_index(pos: Tensor, *, sample: int | str) -> Tensor:
    """Return source-major deterministic directed edges in the fixed radius."""

    node_count = pos.shape[0]
    nodes = torch.arange(node_count, dtype=torch.long, device=pos.device)
    source = nodes.repeat_interleave(node_count)
    target = nodes.repeat(node_count)
    pair_distances = torch.cdist(pos, pos, p=2).reshape(-1)
    cutoff = pos.new_tensor(DIMENET_CUTOFF)
    non_self = source != target
    if bool(((pair_distances == 0) & non_self).any()):
        raise TransformError(f"sample {sample} pos must not contain coincident atoms")
    keep = non_self & (pair_distances <= cutoff)
    return torch.stack((source[keep], target[keep]), dim=0).contiguous()


def _triplet_edge_index(edge_index: Tensor, *, num_nodes: int) -> Tensor:
    """Build deterministic non-backtracking ``[k -> j, j -> i]`` edge IDs."""

    edge_count = edge_index.shape[1]
    if edge_count == 0:
        return torch.empty((2, 0), dtype=torch.long, device=edge_index.device)

    source, target = edge_index
    incoming_parts: list[Tensor] = []
    outgoing_parts: list[Tensor] = []
    for center in range(num_nodes):
        incoming = torch.nonzero(target == center, as_tuple=False).flatten()
        outgoing = torch.nonzero(source == center, as_tuple=False).flatten()
        if incoming.numel() == 0 or outgoing.numel() == 0:
            continue

        # Every column below represents k -> j -> i.  The direct reversal
        # k == i is deliberately excluded, as required by the paper.
        non_backtracking = source[incoming][:, None] != target[outgoing][None, :]
        pairs = torch.nonzero(non_backtracking, as_tuple=False)
        if pairs.numel() == 0:
            continue
        incoming_parts.append(incoming[pairs[:, 0]])
        outgoing_parts.append(outgoing[pairs[:, 1]])

    if not incoming_parts:
        return torch.empty((2, 0), dtype=torch.long, device=edge_index.device)
    return torch.stack(
        (torch.cat(incoming_parts), torch.cat(outgoing_parts)), dim=0
    ).contiguous()


__all__ = ["add_dimenet_inputs"]
