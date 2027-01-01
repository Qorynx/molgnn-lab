"""Coordinate-derived graph for pre-training via denoising TorchMD-ET."""

from __future__ import annotations

import torch

from ..data import MolecularData
from ..models.pvd_2023.constants import (
    PVD_CUTOFF_LOWER,
    PVD_CUTOFF_UPPER,
    PVD_MAX_ATOMIC_NUMBER,
    PVD_MAX_NUM_NEIGHBORS,
)
from ..models.pvd_2023.geometry import build_pvd_radius_graph
from .base import geometry_inputs, geometry_is_proxy


def add_pvd_inputs(data: MolecularData) -> MolecularData:
    """Attach TorchMD-ET's looped, capped directed radius graph."""

    data = geometry_inputs(data, max_atomic_number=PVD_MAX_ATOMIC_NUMBER)
    atomic_number, pos = data.atomic_number, data.pos

    transformed = data.clone()
    transformed.atomic_number = atomic_number
    transformed.pos = pos
    transformed.pvd_edge_index = build_pvd_radius_graph(
        pos,
        cutoff_lower=PVD_CUTOFF_LOWER,
        cutoff_upper=PVD_CUTOFF_UPPER,
        max_num_neighbors=PVD_MAX_NUM_NEIGHBORS,
        loop=True,
    )
    transformed.pvd_geometry_is_proxy = torch.tensor(
        [geometry_is_proxy(data)], dtype=torch.bool, device=pos.device
    )
    return transformed


__all__ = ["add_pvd_inputs"]
