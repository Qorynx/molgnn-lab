"""Topological structural inputs for the 2D GPS++ architecture.

GPS++ uses an all-pairs shortest-path embedding as a bias for its global
self-attention branch.  This transform derives that topology from the
canonical directed covalent graph before PyG batching.  It deliberately does
not inspect SMILES, construct coordinates, or derive any 3D features.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..data import MolecularData
from .base import ordered_pairs, paired_bonds


def add_gpspp_inputs(data: MolecularData) -> MolecularData:
    """Store source-major ordered pairs with hop distance 0 for self and -1 for unreachable atoms."""

    x, edge_index, _, _ = paired_bonds(data, canonical=False)
    node_count = x.size(0)
    transformed = data.clone()
    transformed.gpspp_pair_index = ordered_pairs(node_count, x.device)
    transformed.gpspp_spd = _all_pairs_shortest_paths(
        edge_index, num_nodes=node_count
    ).reshape(-1)
    return transformed


def _all_pairs_shortest_paths(edge_index: Tensor, *, num_nodes: int) -> Tensor:
    """Return unweighted shortest paths for the undirected covalent topology."""

    adjacency = torch.zeros(
        (num_nodes, num_nodes), dtype=torch.bool, device=edge_index.device
    )
    if edge_index.numel():
        adjacency[edge_index[0], edge_index[1]] = True
        # Reciprocity was validated above; retaining this assignment makes the
        # topology explicit and keeps this helper correct in isolation.
        adjacency[edge_index[1], edge_index[0]] = True

    distances = torch.full(
        (num_nodes, num_nodes), -1, dtype=torch.long, device=edge_index.device
    )
    for source in range(num_nodes):
        visited = torch.zeros(num_nodes, dtype=torch.bool, device=edge_index.device)
        frontier = torch.zeros(num_nodes, dtype=torch.bool, device=edge_index.device)
        visited[source] = True
        distances[source, source] = 0
        frontier[source] = True

        for distance in range(1, num_nodes):
            next_frontier = adjacency[frontier].any(dim=0) & ~visited
            if not bool(next_frontier.any()):
                break
            distances[source, next_frontier] = distance
            visited |= next_frontier
            frontier = next_frontier

    return distances


__all__ = ["add_gpspp_inputs"]
