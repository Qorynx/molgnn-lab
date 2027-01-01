"""Equiformer's coordinate-derived radius topology.

The 2023 Equiformer consumes coordinates through its own radius graph.  This
module deliberately leaves the framework's canonical 2-D bond graph intact;
it only adds the model-local data needed by Equiformer.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ..data import MolecularData, sample_id_of
from .base import TransformError, geometry_inputs, geometry_is_proxy

# These are the main QM9 settings in the author implementation.  They are
# kept local so this input boundary remains importable before optional e3nn is
# installed; the model validates the same public defaults independently.
_EQUIFORMER_CUTOFF = 5.0
_EQUIFORMER_MAX_NEIGHBORS = 1000
_EQUIFORMER_MAX_ATOMIC_NUMBER = 118


def add_equiformer_inputs(data: MolecularData, *, qm9: bool = False) -> MolecularData:
    """Attach Equiformer's directed, reciprocal radius graph to one sample."""

    data = geometry_inputs(data, max_atomic_number=_EQUIFORMER_MAX_ATOMIC_NUMBER)
    sample = sample_id_of(data)
    atomic_number, pos = data.atomic_number, data.pos
    x = getattr(data, "x", None)
    if not isinstance(x, Tensor) or x.ndim != 2 or x.shape[0] != atomic_number.shape[0]:
        raise TransformError(
            f"sample {sample} canonical x must have one row for each Equiformer atom"
        )

    transformed = data.clone()
    transformed.atomic_number = atomic_number
    transformed.pos = pos
    if qm9:
        valid = atomic_number.new_tensor([1, 6, 7, 8, 9])
        if not torch.isin(atomic_number, valid).all():
            raise TransformError(
                f"sample {sample} Equiformer QM9 requires H, C, N, O or F"
            )
        if atomic_number.numel() > _EQUIFORMER_MAX_NEIGHBORS + 1:
            raise TransformError(f"sample {sample} exceeds the QM9 neighbor domain")
    transformed.equiformer_edge_index = _radius_edge_index(pos, sample=sample)
    if qm9:
        edges = transformed.equiformer_edge_index
        transformed.equiformer_edge_index = edges[
            :, (edges[1] * pos.size(0) + edges[0]).argsort()
        ]
    transformed.equiformer_geometry_is_proxy = torch.tensor(
        [geometry_is_proxy(data)], dtype=torch.bool, device=pos.device
    )
    return transformed


def _radius_edge_index(pos: Tensor, *, sample: int | str) -> Tensor:
    """Keep reciprocal pairs after applying the source neighbor cap to each target."""

    node_count = pos.shape[0]
    source_ids = torch.arange(node_count, dtype=torch.long, device=pos.device)
    source_parts: list[Tensor] = []
    target_parts: list[Tensor] = []
    cutoff = pos.new_tensor(_EQUIFORMER_CUTOFF)

    # Avoid retaining an N x N x 3 displacement tensor while preparing the
    # topology.  This preprocessing operation is intentionally outside the
    # differentiable model path.
    chunk_size = 256
    for start in range(0, node_count, chunk_size):
        stop = min(start + chunk_size, node_count)
        distances = torch.cdist(pos[start:stop], pos, p=2)
        for local_target in range(stop - start):
            target = start + local_target
            non_self = source_ids != target
            target_distances = distances[local_target]
            if bool((target_distances[non_self] == 0).any()):
                raise TransformError(f"sample {sample} contains coincident atoms")
            candidates = source_ids[non_self & (target_distances < cutoff)]
            if candidates.numel() == 0:
                continue
            candidate_distances = target_distances[candidates]
            order = torch.argsort(candidate_distances, stable=True)
            selected = candidates[order[:_EQUIFORMER_MAX_NEIGHBORS]]
            source_parts.append(selected)
            target_parts.append(torch.full_like(selected, target))

    if not source_parts:
        return torch.empty((2, 0), dtype=torch.long, device=pos.device)

    source = torch.cat(source_parts)
    target = torch.cat(target_parts)
    keys = source * node_count + target
    reverse_keys = target * node_count + source
    sorted_keys = torch.sort(keys).values
    reverse_positions = torch.searchsorted(sorted_keys, reverse_keys)
    in_bounds = reverse_positions < sorted_keys.numel()
    reciprocal = torch.zeros_like(in_bounds)
    reciprocal[in_bounds] = (
        sorted_keys[reverse_positions[in_bounds]] == reverse_keys[in_bounds]
    )
    return torch.stack((source[reciprocal], target[reciprocal]), dim=0).contiguous()


__all__ = ["add_equiformer_inputs"]
