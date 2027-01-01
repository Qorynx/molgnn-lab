"""Canonical adaptation with a synthetic leading atom and distant sentinel.

Use unimol_2023.tokens for dictionary-based [CLS]/[SEP] inputs, centered
conformer coordinates and the pair types used by released Uni-Mol weights.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..data import MolecularData, sample_id_of
from .base import TransformError, with_shared_geometry

_CLS_SENTINEL_DISTANCE = 1.0e6


def add_unimol_inputs(data: MolecularData) -> MolecularData:
    """Insert a distant [CLS] token before the canonical graph."""
    sample = sample_id_of(data)
    if getattr(data, "batch", None) is not None:
        raise TransformError(f"sample {sample} is already batched")
    graph = with_shared_geometry(data)
    x, pos = graph.x, graph.pos
    edge_index, edge_attr = graph.edge_index, graph.edge_attr
    if (
        not isinstance(edge_index, Tensor)
        or edge_index.ndim != 2
        or edge_index.shape[0] != 2
    ):
        raise TransformError(f"sample {sample} has invalid edge_index")
    if not isinstance(edge_attr, Tensor) or edge_attr.shape[0] != edge_index.shape[1]:
        raise TransformError(f"sample {sample} has invalid edge_attr")

    cls_pos = pos.mean(dim=0, keepdim=True) + _CLS_SENTINEL_DISTANCE
    graph.x = torch.cat((x.new_zeros(1, x.size(1)), x))
    graph.pos = torch.cat((cls_pos, pos))
    # The canonical profile represents the [CLS] loop as two directed edges.
    graph.edge_index = torch.cat((edge_index.new_zeros(2, 2), edge_index + 1), dim=1)
    graph.edge_attr = torch.cat((edge_attr.new_zeros(2, edge_attr.size(1)), edge_attr))
    graph.batch = torch.zeros(graph.x.size(0), dtype=torch.long, device=x.device)
    return graph


__all__ = ["add_unimol_inputs"]
