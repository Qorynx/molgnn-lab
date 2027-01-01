"""Validate shared coordinates and derive EGNN's property graph from atomic numbers."""

from __future__ import annotations

import torch
from torch import Tensor

from ..data import MolecularData
from .base import TransformError, with_shared_geometry


def add_egnn_inputs(data: MolecularData) -> MolecularData:
    """Clone a canonical graph and attach a ``pos`` ``[N, 3]`` float32 tensor.

    The function never mutates the input ``data`` and never generates or
    replaces coordinates.

    .. warning::

       See the module-level warning: shared ETKDG coordinates are a benchmark
       proxy, not the DFT-optimised QM9 geometry assumed by the paper.
    """

    sample = _sample_id(data)
    if getattr(data, "batch", None) is not None:
        raise TransformError(
            f"sample {sample} is already batched; EGNN inputs must be derived before batching"
        )

    x = getattr(data, "x", None)
    if not isinstance(x, Tensor) or x.ndim != 2 or x.shape[0] < 1:
        raise TransformError(f"sample {sample} has invalid x")
    if x.dtype != torch.float32:
        raise TransformError(f"sample {sample} x must be float32")
    if not torch.isfinite(x).all():
        raise TransformError(f"sample {sample} x must contain only finite values")

    pos = getattr(data, "pos", None)
    if pos is None:
        data = with_shared_geometry(data)
        pos = data.pos
    if not isinstance(pos, Tensor):
        raise TransformError(f"sample {sample} requires pos for EGNN")
    if (
        pos.shape != (x.shape[0], 3)
        or pos.dtype != torch.float32
        or pos.device != x.device
        or not bool(torch.isfinite(pos).all())
    ):
        raise TransformError(
            f"sample {sample} pos must have shape [N, 3] finite float32 on the node device"
        )
    transformed = data.clone()
    transformed.pos = pos
    return transformed


def add_egnn_qm9_inputs(data: MolecularData) -> MolecularData:
    """Drop padding and diagonal pairs exactly as in the source edge mask."""
    graph = add_egnn_inputs(data)
    numbers = getattr(graph, "atomic_number", None)
    if (
        not isinstance(numbers, Tensor)
        or numbers.shape != (graph.pos.size(0),)
        or numbers.dtype != torch.long
    ):
        raise TransformError("EGNN needs one atomic number per coordinate")
    elements = numbers.new_tensor([1, 6, 7, 8, 9])
    categories = numbers[:, None] == elements[None, :]
    if not categories.any(dim=1).all():
        raise TransformError("EGNN QM9 supports only H, C, N, O and F")
    powers = torch.arange(3, dtype=graph.pos.dtype, device=numbers.device)
    charge = (numbers[:, None] / elements[-1]).pow(powers)
    graph.egnn_features = (categories[:, :, None] * charge[:, None, :]).flatten(1)
    nodes = torch.arange(numbers.numel(), device=numbers.device)
    graph.egnn_edge_index = (nodes[:, None] != nodes[None, :]).nonzero().T.contiguous()
    return graph


def _sample_id(data: MolecularData) -> int | str:
    value = getattr(data, "sample_id", None)
    if isinstance(value, Tensor) and value.numel():
        return int(value.flatten()[0].item())
    return "<unknown>"


__all__ = ["add_egnn_inputs"]
