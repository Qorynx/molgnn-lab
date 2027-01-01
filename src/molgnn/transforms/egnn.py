"""Validate shared coordinates and derive EGNN's property graph from atomic numbers."""

from __future__ import annotations

import torch
from torch import Tensor

from ..data import MolecularData
from .base import TransformError, positioned_graph


def add_egnn_inputs(data: MolecularData) -> MolecularData:
    """Use the supplied coordinates and the original bond graph."""
    return positioned_graph(data)


def add_egnn_qm9_inputs(data: MolecularData) -> MolecularData:
    """Drop padding and diagonal pairs exactly as in the source edge mask."""
    graph = add_egnn_inputs(data)
    numbers = getattr(graph, "atomic_number", None)
    if (
        not isinstance(numbers, Tensor)
        or numbers.shape != (graph.pos.size(0),)
        or numbers.dtype != torch.long
    ):
        raise TransformError("EGNN needs one atomic number per coordinate")
    elements = numbers.new_tensor([1, 6, 7, 8, 9])
    categories = numbers[:, None] == elements[None, :]
    if not categories.any(dim=1).all():
        raise TransformError("EGNN QM9 supports only H, C, N, O and F")
    powers = torch.arange(3, dtype=graph.pos.dtype, device=numbers.device)
    charge = (numbers[:, None] / elements[-1]).pow(powers)
    graph.egnn_features = (categories[:, :, None] * charge[:, None, :]).flatten(1)
    nodes = torch.arange(numbers.numel(), device=numbers.device)
    graph.egnn_edge_index = (nodes[:, None] != nodes[None, :]).nonzero().T.contiguous()
    return graph


__all__ = ["add_egnn_inputs"]
