"""PaiNN's coordinate-derived radius graph."""

from __future__ import annotations

import torch
from torch import Tensor

from ..data import MolecularData, sample_id_of
from ..models.painn_2021.constants import PAINN_CUTOFF
from .base import TransformError, geometry_inputs, geometry_is_proxy


def add_painn_inputs(data: MolecularData) -> MolecularData:
    """Attach PaiNN's directed reciprocal radius graph to one sample."""

    data = geometry_inputs(data)
    sample = sample_id_of(data)
    atomic_number, pos = data.atomic_number, data.pos

    transformed = data.clone()
    transformed.atomic_number = atomic_number
    transformed.pos = pos
    transformed.painn_edge_index = _radius_edge_index(pos, sample=sample)
    transformed.painn_geometry_is_proxy = torch.tensor(
        [geometry_is_proxy(data)], dtype=torch.bool, device=pos.device
    )
    return transformed


def _radius_edge_index(pos: Tensor, *, sample: int | str) -> Tensor:
    nodes = torch.arange(pos.shape[0], device=pos.device)
    chunks = []
    for start in range(0, pos.shape[0], 256):
        distances = torch.cdist(pos[start : start + 256], pos)
        distinct = nodes[start : start + 256, None] != nodes
        if (distinct & (distances <= 1.0e-8)).any():
            raise TransformError(f"sample {sample} contains coincident distinct atoms")
        target, source = (distinct & (distances < PAINN_CUTOFF)).nonzero(as_tuple=True)
        chunks.append(torch.stack((source, target + start)))
    edges = torch.cat(chunks, dim=1)
    order = torch.argsort(edges[0] * pos.shape[0] + edges[1], stable=True)
    return edges[:, order]


__all__ = ["add_painn_inputs"]
