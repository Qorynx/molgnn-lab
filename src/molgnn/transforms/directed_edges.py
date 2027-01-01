"""Directed-edge metadata derived from the canonical paired bond ordering."""

from __future__ import annotations

import torch
from torch import Tensor

from ..data import MolecularData, sample_id_of
from .base import TransformError


def add_reverse_edge_index(data: MolecularData) -> MolecularData:
    """Return a clone with the reverse directed-edge mapping required by D-MPNN."""

    edge_index = getattr(data, "edge_index", None)
    edge_attr = getattr(data, "edge_attr", None)
    if (
        not isinstance(edge_index, Tensor)
        or edge_index.ndim != 2
        or edge_index.shape[0] != 2
    ):
        raise TransformError(f"sample {sample_id_of(data)} has invalid edge_index")
    if not isinstance(edge_attr, Tensor) or edge_attr.ndim != 2:
        raise TransformError(f"sample {sample_id_of(data)} has invalid edge_attr")

    edge_count = edge_index.shape[1]
    if edge_attr.shape[0] != edge_count:
        raise TransformError(
            f"sample {sample_id_of(data)} has mismatched edge feature count"
        )
    if edge_count % 2:
        raise TransformError(
            f"sample {sample_id_of(data)} has odd directed-edge count {edge_count}"
        )

    # Each consecutive pair represents one covalent bond in both directions.
    first, second = edge_index[:, ::2], edge_index[:, 1::2]
    paired = (first == second.flip(0)).all(dim=0)
    matching = (edge_attr[::2] == edge_attr[1::2]).all(dim=1)
    invalid = ~(paired & matching)
    if invalid.any():
        edge = 2 * int(invalid.nonzero()[0, 0])
        raise TransformError(
            f"sample {sample_id_of(data)} has invalid reverse pair at edges {edge}/{edge + 1}"
        )

    transformed = data.clone()
    transformed.reverse_edge_index = (
        torch.arange(edge_count, device=edge_index.device) ^ 1
    )
    return transformed


__all__ = ["add_reverse_edge_index"]
