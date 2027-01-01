"""EQGAT's coordinate-derived radius graph."""

from __future__ import annotations

import torch
from torch import Tensor

from ..data import MolecularData
from ..models.eqgat_2022.constants import EQGAT_CUTOFF, EQGAT_MAX_NEIGHBORS
from .base import TransformError, geometry_inputs, geometry_is_proxy


def add_eqgat_inputs(data: MolecularData, *, atom3d: bool = False) -> MolecularData:
    """Attach EQGAT's capped directed radius graph to one unbatched sample."""

    data = geometry_inputs(data)
    atomic_number, pos = data.atomic_number, data.pos

    transformed = data.clone()
    transformed.atomic_number = atomic_number
    transformed.pos = pos
    transformed.eqgat_edge_index = _radius_edge_index(
        pos.double() if atom3d else pos, atom3d=atom3d
    )
    transformed.eqgat_geometry_is_proxy = torch.tensor(
        [geometry_is_proxy(data)], dtype=torch.bool, device=pos.device
    )
    return transformed


def _radius_edge_index(pos: Tensor, *, atom3d: bool = False) -> Tensor:
    """Return nearest-first directed edges ``j -> i`` in EQGAT's radius.

    The official ATOM3D transform limits each target to 32 neighbors.  We
    compute distances in small target chunks so topology construction does not
    retain an ``N x N x 3`` displacement tensor, then use source-ID order as a
    deterministic tie break for equal distances.
    """

    node_count = pos.shape[0]
    source_ids = torch.arange(node_count, dtype=torch.long, device=pos.device)
    source_parts: list[Tensor] = []
    target_parts: list[Tensor] = []
    chunk_size = 256
    for start in range(0, node_count, chunk_size):
        stop = min(start + chunk_size, node_count)
        distances = torch.cdist(
            pos[start:stop], pos, p=2, compute_mode="donot_use_mm_for_euclid_dist"
        )
        if atom3d:
            inside = distances < EQGAT_CUTOFF
            inside.scatter_(1, source_ids[start:stop, None], False)
            if torch.any(inside.sum(1) > EQGAT_MAX_NEIGHBORS):
                raise TransformError(
                    "LBA radius exceeds 32 neighbors and requires backend-specific truncation"
                )
            targets, sources = inside.nonzero(as_tuple=True)
            source_parts.append(sources)
            target_parts.append(targets + start)
            continue
        for local_target in range(stop - start):
            target = start + local_target
            keep = (source_ids != target) & (distances[local_target] < EQGAT_CUTOFF)
            candidates = source_ids[keep]
            if candidates.numel() == 0:
                continue
            candidate_distances = distances[local_target, keep]
            order = torch.argsort(candidate_distances, stable=True)
            selected = candidates[order[:EQGAT_MAX_NEIGHBORS]]
            source_parts.append(selected)
            target_parts.append(torch.full_like(selected, target))
    if not source_parts:
        return torch.empty((2, 0), dtype=torch.long, device=pos.device)
    return torch.stack((torch.cat(source_parts), torch.cat(target_parts)), dim=0)


__all__ = ["add_eqgat_inputs"]
