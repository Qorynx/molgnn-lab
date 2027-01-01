"""Source node/subgraph/mix views with explicit local randomness."""

import math
import random

import networkx as nx
import torch
from torch_geometric.data import Data

from .features import source_graph


def _mask(graph: Data, atoms: list[int], bonds: list[int]) -> Data:
    view = graph.clone()
    view.x[atoms] = view.x.new_tensor([118, 0])
    keep = torch.ones(graph.edge_attr.shape[0], dtype=torch.bool)
    for bond in bonds:
        keep[2 * bond : 2 * bond + 2] = False
    view.edge_index = view.edge_index[:, keep]
    view.edge_attr = view.edge_attr[keep]
    return view


def _node_views(graph: Data, rng: random.Random) -> tuple[Data, Data]:
    atom_count, bond_count = graph.num_nodes, graph.num_edges // 2
    mask_nodes = max(1, math.floor(0.25 * atom_count))
    mask_bonds = math.floor(0.25 * bond_count)
    atoms = [rng.sample(range(atom_count), mask_nodes) for _ in range(2)]
    bonds = [rng.sample(range(bond_count), mask_bonds) for _ in range(2)]
    return tuple(
        _mask(graph, node_ids, bond_ids)
        for node_ids, bond_ids in zip(atoms, bonds, strict=True)
    )


def _remove_subgraph(
    graph: nx.Graph, center: int, fraction: float, *, stop_at_component: bool
):
    remaining = graph.copy()
    count = math.floor(len(remaining.nodes) * fraction)
    removed, frontier = [], [center]
    while len(removed) < count:
        if not frontier:
            if stop_at_component:
                break
            raise ValueError(
                "MolCLR source subgraph loop cannot terminate for this disconnected component"
            )
        if any(atom not in remaining for atom in frontier):
            raise ValueError(
                "MolCLR source subgraph center is absent from its bond-only graph"
            )
        neighbors = [
            neighbor
            for atom in frontier
            for neighbor in remaining.neighbors(atom)
            if neighbor not in frontier
        ]
        for atom in frontier:
            if len(removed) == count:
                break
            remaining.remove_node(atom)
            removed.append(atom)
        frontier = list(set(neighbors))
    return remaining, removed


def _subgraph_views(graph: Data, rng: random.Random, *, mixed: bool):
    if graph.num_nodes < 2:
        raise ValueError(
            "MolCLR source subgraph/mix requires two different atom centers"
        )
    centers = rng.sample(range(graph.num_nodes), 2)
    fractions = [rng.uniform(0, 0.2) for _ in range(2)] if mixed else [0.25, 0.25]
    bonds = graph.edge_index[:, ::2].t().tolist()
    molecular_graph = nx.Graph(bonds)
    views, removed_atoms = [], []
    for center, fraction in zip(centers, fractions, strict=True):
        remaining, removed = _remove_subgraph(
            molecular_graph, center, fraction, stop_at_component=mixed
        )
        # The subgraph source checks the NetworkX edge orientation literally.
        surviving = set(remaining.edges)
        deleted = [
            index
            for index, (start, end) in enumerate(bonds)
            if (start, end) not in surviving
            and (not mixed or (end, start) not in surviving)
        ]
        views.append(_mask(graph, removed, deleted))
        removed_atoms.append(removed)
    return views, removed_atoms


def _mixed_views(graph: Data, rng: random.Random) -> tuple[Data, Data]:
    views, removed = _subgraph_views(graph, rng, mixed=True)
    atom_masks = [
        rng.sample(
            [atom for atom in range(graph.num_nodes) if atom not in deleted],
            max(0, math.floor(0.25 * graph.num_nodes) - len(deleted)),
        )
        for deleted in removed
    ]
    bond_masks = [
        rng.sample(
            range(view.num_edges // 2),
            max(0, view.num_edges // 2 - math.ceil(0.75 * graph.num_edges / 2)),
        )
        for view in views
    ]
    return tuple(
        _mask(view, atoms, bonds)
        for view, atoms, bonds in zip(views, atom_masks, bond_masks, strict=True)
    )


def molclr_views(
    smiles: str, *, rng: random.Random, augmentation: str = "node"
) -> tuple[Data, Data]:
    if augmentation not in {"node", "subgraph", "mix"}:
        raise ValueError("MolCLR augmentation must be node, subgraph or mix")
    graph = source_graph(smiles, explicit_hydrogens=augmentation == "mix")
    if augmentation == "node":
        return _node_views(graph, rng)
    if augmentation == "mix":
        return _mixed_views(graph, rng)
    return tuple(_subgraph_views(graph, rng, mixed=False)[0])
