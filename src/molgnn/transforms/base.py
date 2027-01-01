"""Minimal graph-transform contract used by model registry metadata."""

from __future__ import annotations

from typing import Protocol

import torch
from torch import Tensor

from ..data import MolecularData, sample_id_of
from ..featurizer import CANONICAL_FEATURE_SCHEMA_V1
from ..geometry import GeometryError, ensure_sample_geometry


class GraphTransform(Protocol):
    """Callable that derives a model-specific view from canonical graph data."""

    def __call__(self, data: MolecularData) -> MolecularData: ...


class TransformError(ValueError):
    """Raised when a graph transform cannot be resolved or applied."""


def graph_tensors(data: MolecularData) -> tuple[Tensor, Tensor, Tensor]:
    if getattr(data, "batch", None) is not None:
        raise TransformError(f"sample {sample_id_of(data)} is already batched")
    for name in ("x", "edge_index", "edge_attr"):
        if not isinstance(getattr(data, name, None), Tensor):
            raise TransformError(
                f"sample {sample_id_of(data)} is missing tensor field '{name}'"
            )
    return data.x, data.edge_index, data.edge_attr


def paired_bonds(
    data: MolecularData, *, canonical: bool = True
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Read a simple bidirected graph and recover reverse IDs in input order."""
    x, edge_index, edge_attr = graph_tensors(data)
    sample = sample_id_of(data)
    if (
        x.ndim != 2
        or not x.size(0)
        or x.dtype != torch.float32
        or not torch.isfinite(x).all()
    ):
        raise TransformError(
            f"sample {sample} needs a non-empty finite float32 x matrix"
        )
    if (
        edge_index.ndim != 2
        or edge_index.size(0) != 2
        or edge_index.dtype != torch.long
    ):
        raise TransformError(
            f"sample {sample} edge_index must be long with shape [2, E]"
        )
    if edge_index.device != x.device or edge_attr.device != x.device:
        raise TransformError(f"sample {sample} edges must share the x device")
    if (
        edge_attr.ndim != 2
        or edge_attr.size(0) != edge_index.size(1)
        or edge_attr.dtype != torch.float32
        or not torch.isfinite(edge_attr).all()
    ):
        raise TransformError(f"sample {sample} needs finite float32 edge_attr per edge")
    schema = CANONICAL_FEATURE_SCHEMA_V1
    if canonical and (
        x.size(1) != schema.atom_dim or edge_attr.size(1) != schema.bond_dim
    ):
        raise TransformError(
            f"sample {sample} requires canonical x and edge_attr widths"
        )

    source, target = edge_index
    if ((edge_index < 0) | (edge_index >= x.size(0))).any():
        raise TransformError(f"sample {sample} edge_index contains an invalid node")
    if (source == target).any():
        raise TransformError(f"sample {sample} edge_index must not contain self-loops")
    keys, order = (source * x.size(0) + target).sort()
    if (keys[1:] == keys[:-1]).any():
        raise TransformError(
            f"sample {sample} edge_index must not contain duplicate edges"
        )
    reversed_keys, reversed_order = (target * x.size(0) + source).sort()
    if not torch.equal(keys, reversed_keys):
        raise TransformError(
            f"sample {sample} edge_index must contain reciprocal edges"
        )
    reverse = torch.empty_like(order)
    reverse[order] = reversed_order
    if not torch.equal(edge_attr, edge_attr[reverse]):
        raise TransformError(
            f"sample {sample} reciprocal edges must have matching edge_attr"
        )
    return x, edge_index, edge_attr, reverse


def ordered_pairs(num_nodes: int, device: torch.device) -> Tensor:
    nodes = torch.arange(num_nodes, dtype=torch.long, device=device)
    return torch.stack((nodes.repeat_interleave(num_nodes), nodes.repeat(num_nodes)))


def geometry_is_proxy(data: MolecularData) -> bool:
    """Return the shared geometry provenance marker for one sample."""

    marker = getattr(data, "geometry_is_proxy", None)
    return (
        bool(marker.flatten()[0].item())
        if isinstance(marker, Tensor) and marker.numel()
        else False
    )


def with_shared_geometry(data: MolecularData) -> MolecularData:
    """Route direct transform calls through the shared geometry provider."""

    try:
        transformed, _ = ensure_sample_geometry(data)
    except GeometryError as exc:
        raise TransformError(str(exc)) from exc
    return transformed


def positioned_graph(data: MolecularData) -> MolecularData:
    """Return a single graph with one 3D position per atom feature row."""
    sample = sample_id_of(data)
    if getattr(data, "batch", None) is not None:
        raise TransformError(f"sample {sample} is already batched")
    pos = getattr(data, "pos", None)
    if pos is None:
        return with_shared_geometry(data)

    x = getattr(data, "x", None)
    if not isinstance(x, Tensor) or x.ndim != 2 or x.shape[0] < 1:
        raise TransformError(f"sample {sample} has invalid x")
    if x.dtype != torch.float32 or not torch.isfinite(x).all():
        raise TransformError(f"sample {sample} x must be finite float32")
    if (
        not isinstance(pos, Tensor)
        or pos.shape != (x.shape[0], 3)
        or pos.dtype != torch.float32
        or pos.device != x.device
        or not torch.isfinite(pos).all()
    ):
        raise TransformError(
            f"sample {sample} requires finite float32 pos with shape [N, 3] on the node device"
        )
    return data.clone()


def geometry_inputs(
    data: MolecularData, *, max_atomic_number: int | None = None
) -> MolecularData:
    """Use supplied coordinates, or request shared geometry when both fields are absent."""
    sample = sample_id_of(data)
    if getattr(data, "batch", None) is not None:
        raise TransformError(f"sample {sample} is already batched")

    numbers = getattr(data, "atomic_number", None)
    pos = getattr(data, "pos", None)
    if numbers is None and pos is None:
        data = with_shared_geometry(data)
        numbers, pos = data.atomic_number, data.pos
    if not isinstance(numbers, Tensor):
        raise TransformError(
            f"sample {sample} requires atomic_number for native geometry"
        )
    if (
        numbers.ndim != 1
        or not numbers.numel()
        or numbers.dtype != torch.long
        or (numbers <= 0).any()
    ):
        raise TransformError(
            f"sample {sample} atomic_number must be a non-empty positive long tensor with shape [N]"
        )
    if max_atomic_number is not None and (numbers > max_atomic_number).any():
        raise TransformError(
            f"sample {sample} atomic_number exceeds {max_atomic_number}"
        )
    if not isinstance(pos, Tensor):
        raise TransformError(f"sample {sample} requires pos for native geometry")
    if (
        pos.shape != (numbers.shape[0], 3)
        or pos.dtype != torch.float32
        or pos.device != numbers.device
        or not torch.isfinite(pos).all()
    ):
        raise TransformError(
            f"sample {sample} pos must have shape [N, 3] finite float32 on the atomic_number device"
        )
    return data


def has_coincident_atoms(pos: Tensor, epsilon: float) -> bool:
    indices = torch.arange(pos.shape[0], device=pos.device)
    for start in range(0, pos.shape[0], 256):
        distances = torch.cdist(pos[start : start + 256], pos)
        distinct = indices[start : start + 256, None] != indices
        if (distinct & (distances <= epsilon)).any():
            return True
    return False


__all__ = [
    "GraphTransform",
    "TransformError",
    "geometry_inputs",
    "geometry_is_proxy",
    "graph_tensors",
    "has_coincident_atoms",
    "ordered_pairs",
    "paired_bonds",
    "positioned_graph",
    "with_shared_geometry",
]
