"""OGB inputs used by the Microsoft Graphormer and Transformer-M releases."""

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch

from ...data import MolecularData
from ...transforms.source_categories import ogb_131_categories
from ..contracts import validate_batched_molecular_graph

PATH_STEPS = 5
SOURCE_FIELDS = (
    "token_atoms",
    "token_degree",
    "token_pair_index",
    "token_distance",
    "token_paths",
    "batch",
)


def _paths(
    adjacency: np.ndarray, edges: np.ndarray, zero_sentinel: bool
) -> tuple[np.ndarray, np.ndarray]:
    size = len(adjacency)
    distance = np.where(adjacency, 1, 510)
    np.fill_diagonal(distance, 0)
    source, target = np.indices((size, size))
    next_node = target.copy()
    for pivot in range(size):
        candidate = distance[:, pivot, None] + distance[None, pivot, :]
        shorter = candidate < distance
        # Transformer-M uses 0 as the end of recursion, even when 0 is a real midpoint.
        if pivot != 0 or not zero_sentinel:
            np.copyto(next_node, next_node[:, pivot, None], where=shorter)
        distance[shorter] = candidate[shorter]

    paths = np.zeros((size, size, PATH_STEPS, 3), dtype=np.int64)
    current = source
    for step in range(PATH_STEPS):
        active = (current != target) & (distance < 510)
        if not active.any():
            break
        following = next_node[current, target]
        paths[active, step] = edges[current[active], following[active]] + 1
        current = following
    return distance + 1, paths


def add_token_paths(
    data: MolecularData, *, zero_sentinel: bool = False, max_nodes: int = 128
) -> MolecularData:
    size = data.num_nodes
    if not 1 <= size <= max_nodes:
        raise ValueError(
            f"Source graph must have 1 to {max_nodes} atoms, received {size}"
        )
    atoms, bonds = ogb_131_categories(data)
    source, target = data.edge_index.cpu().numpy()
    adjacency = np.zeros((size, size), dtype=bool)
    adjacency[source, target] = True
    edges = np.zeros((size, size, 3), dtype=np.int64)
    edges[source, target] = bonds.cpu().numpy() + 2 + 512 * np.arange(3)
    distance, paths = _paths(adjacency, edges, zero_sentinel)

    result = data.clone()
    indices = torch.arange(size, device=atoms.device)
    result.token_atoms = atoms + 2 + 512 * torch.arange(9, device=atoms.device)
    result.token_degree = torch.from_numpy(adjacency.sum(1) + 1).to(atoms.device)
    result.token_pair_index = torch.cartesian_prod(indices, indices).t().contiguous()
    result.token_distance = torch.from_numpy(distance.flatten()).to(atoms.device)
    result.token_paths = torch.from_numpy(paths.reshape(-1, PATH_STEPS, 3)).to(
        atoms.device
    )
    return result


def token_batch(batch: Batch) -> dict[str, Tensor]:
    atoms = batch.token_atoms
    pairs = batch.token_pair_index
    count = validate_batched_molecular_graph(
        pairs,
        batch.batch,
        num_nodes=batch.num_nodes,
        device=atoms.device,
        edge_field="token_pair_index",
    )
    if atoms.shape != (batch.num_nodes, 9) or batch.token_degree.shape != (
        batch.num_nodes,
    ):
        raise ValueError("Token inputs require 9 OGB columns and one degree per atom")
    source, target = pairs
    if (
        batch.token_paths.shape != (source.numel(), PATH_STEPS, 3)
        or batch.token_distance.shape != source.shape
    ):
        raise ValueError(
            "A shared shortest path and distance are required for each ordered pair"
        )

    tokens, valid = to_dense_batch(atoms, batch.batch)
    degrees, _ = to_dense_batch(batch.token_degree, batch.batch)
    width = tokens.size(1)
    graph = batch.batch[source]
    start = batch.ptr[graph]
    ids = graph, source - start, target - start
    spatial = atoms.new_zeros((count, width, width))
    spatial[ids] = batch.token_distance
    expected = valid[:, :, None] & valid[:, None, :]
    if not torch.equal(spatial > 0, expected) or expected.sum() != source.numel():
        raise ValueError(
            "Expected every ordered pair exactly once, including the diagonal"
        )
    # The released all-singleton reshape has ambiguous size (0,-1,H). One empty hop has zero bias.
    hops = max(1, min(PATH_STEPS, int(spatial.max()) - 1))
    paths = atoms.new_zeros((count, width, width, hops, 3))
    paths[ids] = batch.token_paths[:, :hops]
    padding = F.pad(~valid, (1, 0), value=False)
    bias = batch.x.new_zeros((count, width + 1, width + 1))
    bias.masked_fill_(padding[:, None, :], -torch.inf)
    return {
        "x": tokens,
        "in_degree": degrees,
        "out_degree": degrees,
        "attn_bias": bias,
        "spatial_pos": spatial,
        "edge_input": paths,
    }
