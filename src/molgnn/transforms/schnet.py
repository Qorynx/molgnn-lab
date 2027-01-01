"""SchNet's coordinate-derived spatial graph."""

from __future__ import annotations

import torch
from torch import Tensor

from ..data import MolecularData
from ..models.schnet_2017.constants import SCHNET_CUTOFF
from .base import geometry_inputs, geometry_is_proxy


def add_schnet_inputs(data: MolecularData) -> MolecularData:
    """Attach SchNet's directed fixed-radius graph to one unbatched sample."""

    data = geometry_inputs(data)
    atomic_number, pos = data.atomic_number, data.pos

    transformed = data.clone()
    transformed.atomic_number = atomic_number
    transformed.pos = pos
    transformed.schnet_edge_index = _radius_edge_index(pos)
    transformed.schnet_geometry_is_proxy = torch.tensor(
        [geometry_is_proxy(data)], dtype=torch.bool, device=pos.device
    )
    return transformed


def _radius_edge_index(pos: Tensor) -> Tensor:
    """Return deterministic source-major directed edges within SchNet's cutoff."""

    node_count = pos.shape[0]
    nodes = torch.arange(node_count, dtype=torch.long, device=pos.device)
    source = nodes.repeat_interleave(node_count)
    target = nodes.repeat(node_count)
    distances = torch.linalg.vector_norm(pos[source] - pos[target], dim=-1)
    keep = (source != target) & (distances <= SCHNET_CUTOFF)
    return torch.stack((source[keep], target[keep]), dim=0)


__all__ = ["add_schnet_inputs"]
