"""Dummy node for the canonical-feature Molecule Attention Transformer."""

import torch

from ..data import MolecularData
from .base import positioned_graph


def add_mat_inputs(data: MolecularData) -> MolecularData:
    """Reserve row zero for a disconnected dummy and shift all real bonds."""
    graph = positioned_graph(data)
    dummy = graph.x.new_zeros(1, graph.x.size(1))
    dummy[0, 0] = 1.0
    graph.x = torch.cat((dummy, graph.x))
    graph.pos = torch.cat((graph.pos.new_full((1, 3), 1e6), graph.pos))
    graph.edge_index = graph.edge_index + 1
    return graph


__all__ = ["add_mat_inputs"]
