"""Graphormer features and the shortest-path records also used by Transformer-M."""

from collections import deque

import torch
from torch import Tensor

from ..data import MolecularData, sample_id_of
from ..featurizer import ATOM_FEATURE_BLOCKS, BOND_FEATURE_BLOCKS
from ..models.graphormer_2021.constants import UNREACHABLE_SPD
from .base import TransformError, ordered_pairs, paired_bonds


def add_graphormer_inputs(data: MolecularData) -> MolecularData:
    x, edge_index, edge_attr, _ = paired_bonds(data)
    sample = sample_id_of(data)
    node_count = x.size(0)
    bond_features = categorical_features(edge_attr, BOND_FEATURE_BLOCKS, sample, "bond")
    distances, pairs, steps, edges = shortest_path_records(
        edge_index, node_count, sort_neighbors=True
    )

    graph = data.clone()
    graph.graphormer_x = categorical_features(x, ATOM_FEATURE_BLOCKS, sample, "atom")
    graph.graphormer_in_degree = torch.bincount(edge_index[1], minlength=node_count)
    graph.graphormer_out_degree = torch.bincount(edge_index[0], minlength=node_count)
    graph.graphormer_pair_index = ordered_pairs(node_count, x.device)
    graph.graphormer_spatial_pos = distances.masked_fill(distances < 0, UNREACHABLE_SPD)
    graph.graphormer_path_index = pairs
    graph.graphormer_path_step = steps
    graph.graphormer_path_edge_type = bond_features[edges]
    return graph


def categorical_features(
    values: Tensor,
    blocks: tuple[tuple[str, int], ...],
    sample: int | str,
    kind: str,
) -> Tensor:
    columns: list[Tensor] = []
    offset = 0
    for _, width in blocks:
        block = values[:, offset : offset + width]
        if width == 1:
            if not bool(((block == 0) | (block == 1)).all()):
                raise TransformError(
                    f"sample {sample} binary {kind} features must be 0/1"
                )
            columns.append(block[:, 0].to(dtype=torch.long))
        else:
            if not bool(((block == 0) | (block == 1)).all()) or not bool(
                (block.sum(dim=-1) == 1).all()
            ):
                raise TransformError(
                    f"sample {sample} categorical {kind} features must be one-hot"
                )
            columns.append(torch.argmax(block, dim=-1).to(dtype=torch.long))
        offset += width
    return torch.stack(columns, dim=-1)


def shortest_path_records(
    edge_index: Tensor, node_count: int, *, sort_neighbors: bool
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return hop counts and the ordered input edge IDs along each reachable path."""
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(node_count)]
    for edge_id, (source, target) in enumerate(edge_index.t().tolist()):
        adjacency[source].append((target, edge_id))

    # Graphormer breaks ties by atom ID. Transformer-M uses the original bond order.
    if sort_neighbors:
        for neighbors in adjacency:
            neighbors.sort()

    distances = []
    sources, targets, steps, edges = [], [], [], []
    for source in range(node_count):
        distance = [-1] * node_count
        distance[source] = 0
        parent = [-1] * node_count
        parent_edge = [-1] * node_count
        queue = deque([source])
        while queue:
            current = queue.popleft()
            for neighbor, edge_id in adjacency[current]:
                if distance[neighbor] != -1:
                    continue
                distance[neighbor] = distance[current] + 1
                parent[neighbor] = current
                parent_edge[neighbor] = edge_id
                queue.append(neighbor)

        distances.extend(distance)
        for target, hops in enumerate(distance):
            if hops <= 0:
                continue
            reverse_path = []
            current = target
            while current != source:
                reverse_path.append(parent_edge[current])
                current = parent[current]
            sources.extend([source] * hops)
            targets.extend([target] * hops)
            steps.extend(range(hops))
            edges.extend(reversed(reverse_path))

    return (
        edge_index.new_tensor(distances),
        edge_index.new_tensor([sources, targets]),
        edge_index.new_tensor(steps),
        edge_index.new_tensor(edges),
    )


__all__ = ["add_graphormer_inputs"]
