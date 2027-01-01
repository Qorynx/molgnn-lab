"""MGCN's coordinate-derived complete directed atom graph."""

from __future__ import annotations

import torch
from torch import Tensor

from ..data import MolecularData, sample_id_of
from .base import (
    TransformError,
    geometry_inputs,
    geometry_is_proxy,
    has_coincident_atoms,
)


def add_mgcn_inputs(data: MolecularData) -> MolecularData:
    """Attach MGCN's complete directed atom graph to one unbatched sample."""

    data = geometry_inputs(data)
    sample = sample_id_of(data)
    atomic_number, pos = data.atomic_number, data.pos
    if has_coincident_atoms(pos, 1.0e-8):
        raise TransformError(f"sample {sample} contains coincident distinct atoms")

    transformed = data.clone()
    transformed.atomic_number = atomic_number
    transformed.pos = pos
    transformed.mgcn_edge_index = _complete_edge_index(
        atomic_number.shape[0], device=pos.device
    )
    transformed.mgcn_geometry_is_proxy = torch.tensor(
        [geometry_is_proxy(data)], dtype=torch.bool, device=pos.device
    )
    return transformed


def _complete_edge_index(node_count: int, device: torch.device) -> Tensor:
    """Enumerate all N(N−1) directed non-self pairs in source-major order."""
    nodes = torch.arange(node_count, dtype=torch.long, device=device)
    source = nodes.repeat_interleave(node_count)
    target = nodes.repeat(node_count)
    keep = source != target
    return torch.stack((source[keep], target[keep]), dim=0)


__all__ = ["add_mgcn_inputs"]
