"""ViSNet's coordinate-derived radius graph."""

from __future__ import annotations

import torch
from torch import Tensor

from ..data import MolecularData, sample_id_of
from ..models.visnet_2023.constants import (
    VISNET_CUTOFF,
    VISNET_EPS,
    VISNET_MAX_ATOMIC_NUMBER,
    VISNET_MAX_NEIGHBORS,
)
from .base import (
    TransformError,
    geometry_inputs,
    geometry_is_proxy,
    has_coincident_atoms,
)


def add_visnet_inputs(data: MolecularData, *, qm9: bool = False) -> MolecularData:
    """Attach ViSNet's capped, self-looped spatial graph to one sample."""

    data = geometry_inputs(data, max_atomic_number=VISNET_MAX_ATOMIC_NUMBER)
    sample = sample_id_of(data)
    atomic_number, pos = data.atomic_number, data.pos
    if has_coincident_atoms(pos, VISNET_EPS):
        raise TransformError(f"sample {sample} contains coincident distinct atoms")

    transformed = data.clone()
    transformed.atomic_number = atomic_number
    transformed.pos = pos
    if qm9:
        if not torch.isin(
            atomic_number, atomic_number.new_tensor([1, 6, 7, 8, 9])
        ).all():
            raise TransformError(f"sample {sample} ViSNet QM9 requires H, C, N, O or F")
        inside = (
            torch.cdist(pos, pos, compute_mode="donot_use_mm_for_euclid_dist")
            < VISNET_CUTOFF
        )
        if torch.any(inside.sum(1) > VISNET_MAX_NEIGHBORS):
            raise TransformError(
                f"sample {sample} exceeds 32 ViSNet neighbors including self"
            )
        transformed.visnet_edge_index = inside.nonzero().T.flip(0).contiguous()
    else:
        transformed.visnet_edge_index = _radius_edge_index(pos)
    transformed.visnet_geometry_is_proxy = torch.tensor(
        [geometry_is_proxy(data)], dtype=torch.bool, device=pos.device
    )
    return transformed


def _radius_edge_index(pos: Tensor) -> Tensor:
    """Build directed ViSNet neighborhoods with a self-loop per atom. A cap can break reciprocity."""

    node_count = pos.shape[0]
    source_ids = torch.arange(node_count, dtype=torch.long, device=pos.device)
    source_parts: list[Tensor] = []
    target_parts: list[Tensor] = []
    chunk_size = 256
    for start in range(0, node_count, chunk_size):
        stop = min(start + chunk_size, node_count)
        distances = torch.cdist(pos[start:stop], pos, p=2)
        for local_target in range(stop - start):
            target = start + local_target
            candidate_distances = distances[local_target]
            keep = candidate_distances < VISNET_CUTOFF
            candidates = source_ids[keep]
            ordered = torch.argsort(candidate_distances[keep], stable=True)
            selected = candidates[ordered[:VISNET_MAX_NEIGHBORS]]
            # The target itself is distance zero, therefore first under the
            # deterministic sort and always retained by the positive cap.
            source_parts.append(selected)
            target_parts.append(torch.full_like(selected, target))
    return torch.stack((torch.cat(source_parts), torch.cat(target_parts)), dim=0)


__all__ = ["add_visnet_inputs"]
