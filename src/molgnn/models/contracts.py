"""Shared checks for model parameters and batched molecular graphs."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor
from torch_geometric.data import Batch


def positive_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def positive_ints(values: Sequence[int], name: str) -> tuple[int, ...]:
    message = f"{name} must be a non-empty sequence of positive integers"
    try:
        sizes = tuple(values)
    except TypeError as exc:
        raise ValueError(message) from exc
    if not sizes or isinstance(values, (str, bytes)):
        raise ValueError(message)
    for size in sizes:
        positive_int(size, name)
    return sizes


def positive_float(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number")


def nonnegative_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def validate_dropout(value: float, name: str = "dropout") -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not 0 <= value < 1
    ):
        raise ValueError(f"{name} must be in [0, 1)")


def batch_tensors(batch: Batch, fields: tuple[str, ...]) -> tuple[Tensor, ...]:
    values = tuple(getattr(batch, field, None) for field in fields)
    if not all(isinstance(value, Tensor) for value in values):
        raise ValueError(f"batch must provide {', '.join(fields)} tensors")
    return values


def validate_batched_molecular_graph(
    edge_index: Tensor,
    graph_batch: Tensor,
    *,
    num_nodes: int,
    device: torch.device,
    edge_field: str = "edge_index",
    forbid_self_loops: bool = False,
) -> int:
    """Return the graph count for a dense partition with no cross-graph edges."""

    if num_nodes < 1:
        raise ValueError("a molecular graph batch must contain at least one node")
    if (
        edge_index.ndim != 2
        or edge_index.shape[0] != 2
        or edge_index.dtype != torch.long
    ):
        raise ValueError(
            f"batch.{edge_field} must have shape [2, E] and dtype torch.long"
        )
    if graph_batch.shape != (num_nodes,) or graph_batch.dtype != torch.long:
        raise ValueError("batch.batch must have shape [N] and dtype torch.long")
    if edge_index.device != device or graph_batch.device != device:
        raise ValueError(
            "batch edge indices and graph assignments must share the node device"
        )

    graph_ids = torch.unique(graph_batch, sorted=True)
    num_graphs = graph_ids.numel()
    if not torch.equal(graph_ids, torch.arange(num_graphs, device=device)):
        raise ValueError("batch.batch graph indices must be contiguous from zero")
    if edge_index.numel() == 0:
        return num_graphs

    lower, upper = torch.aminmax(edge_index)
    if lower < 0 or upper >= num_nodes:
        raise ValueError(f"batch.{edge_field} contains an invalid node index")
    source, target = edge_index
    if not torch.equal(graph_batch[source], graph_batch[target]):
        raise ValueError(f"batch.{edge_field} must not connect different graphs")
    if forbid_self_loops and torch.any(source == target):
        raise ValueError(f"batch.{edge_field} must not contain self-loops")
    return num_graphs


def molecular_batch(
    batch: Batch,
    atom_dim: int,
    bond_dim: int,
    *,
    fields: tuple[str, str, str, str] = ("x", "edge_index", "edge_attr", "batch"),
    finite_float32: bool = True,
    allow_self_loops: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
    """Read a molecular graph with one feature vector per atom and directed bond."""

    atom_field, index_field, bond_field, _ = fields
    x, edge_index, edge_attr, graph_batch = batch_tensors(batch, fields)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != atom_dim:
        raise ValueError(
            f"batch.{atom_field} must have shape [N, {atom_dim}] with N >= 1"
        )
    num_graphs = validate_batched_molecular_graph(
        edge_index,
        graph_batch,
        num_nodes=x.shape[0],
        device=x.device,
        edge_field=index_field,
        forbid_self_loops=not allow_self_loops,
    )
    if edge_attr.shape != (edge_index.shape[1], bond_dim):
        raise ValueError(f"batch.{bond_field} must have shape [E, {bond_dim}]")
    if edge_attr.device != x.device:
        raise ValueError("atom and bond features must be on the same device")
    for name, value in ((atom_field, x), (bond_field, edge_attr)):
        if finite_float32:
            if value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError(
                    f"batch.{name} must contain finite torch.float32 values"
                )
        elif not value.is_floating_point():
            raise ValueError(f"batch.{name} must be a floating tensor")
    return x, edge_index, edge_attr, graph_batch, num_graphs


def validate_edge_types(
    edge_type: Tensor,
    edge_count: int,
    num_edge_types: int,
    type_field: str,
    device: torch.device,
) -> None:
    if edge_type.shape != (edge_count,) or edge_type.dtype != torch.long:
        raise ValueError(f"batch.{type_field} must have shape [E] and dtype torch.long")
    if edge_type.device != device:
        raise ValueError(f"batch.{type_field} must share the node device")
    if ((edge_type < 0) | (edge_type >= num_edge_types)).any():
        raise ValueError(f"batch.{type_field} contains an invalid edge type")


def typed_edge_batch(
    batch: Batch, fields: tuple[str, ...], atom_dim: int, num_edge_types: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
    x, edge_index, edge_type, graph_batch = batch_tensors(batch, fields)
    atom_field, index_field, type_field, _ = fields
    if (
        x.ndim != 2
        or not x.size(0)
        or x.size(1) != atom_dim
        or x.dtype != torch.float32
    ):
        raise ValueError(
            f"batch.{atom_field} must have shape [N, {atom_dim}] and dtype torch.float32"
        )
    num_graphs = validate_batched_molecular_graph(
        edge_index,
        graph_batch,
        num_nodes=x.shape[0],
        device=x.device,
        edge_field=index_field,
        forbid_self_loops=True,
    )
    validate_edge_types(
        edge_type, edge_index.size(1), num_edge_types, type_field, x.device
    )
    return x, edge_index, edge_type, graph_batch, num_graphs


def reverse_edges(batch: Batch, edge_index: Tensor) -> Tensor:
    reverse = getattr(batch, "reverse_edge_index", None)
    size = edge_index.shape[1]
    if (
        not isinstance(reverse, Tensor)
        or reverse.shape != (size,)
        or reverse.dtype != torch.long
    ):
        raise ValueError(
            "batch.reverse_edge_index must have shape [E] and dtype torch.long"
        )
    if reverse.device != edge_index.device:
        raise ValueError("batch.reverse_edge_index must share the edge device")
    if ((reverse < 0) | (reverse >= size)).any():
        raise ValueError("batch.reverse_edge_index contains an invalid edge index")
    if not torch.equal(reverse[reverse], torch.arange(size, device=reverse.device)):
        raise ValueError("batch.reverse_edge_index must be an involution")
    if not torch.equal(edge_index[:, reverse], edge_index.flip(0)):
        raise ValueError("batch.reverse_edge_index must map each edge to its reverse")
    return reverse


def batch_positions(batch: Batch, nodes: Tensor) -> Tensor:
    pos = getattr(batch, "pos", None)
    if not isinstance(pos, Tensor) or pos.shape != (nodes.shape[0], 3):
        raise ValueError("batch.pos must have shape [N, 3] to match the nodes")
    if pos.dtype != torch.float32 or not torch.isfinite(pos).all():
        raise ValueError("batch.pos must contain finite torch.float32 coordinates")
    if pos.device != nodes.device:
        raise ValueError("batch.pos must share the node device")
    return pos


def spatial_batch(
    batch: Batch,
    edge_field: str,
    max_atomic_number: int,
    *,
    allow_self_loops: bool = False,
    reciprocal: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
    """Read atom numbers, coordinates and a model-supplied spatial graph."""

    atomic_number, edge_index, graph_batch = batch_tensors(
        batch, ("atomic_number", edge_field, "batch")
    )
    if (
        atomic_number.ndim != 1
        or atomic_number.numel() == 0
        or atomic_number.dtype != torch.long
    ):
        raise ValueError(
            "batch.atomic_number must have shape [N] and dtype torch.long with N >= 1"
        )
    lower, upper = torch.aminmax(atomic_number)
    if lower < 1 or upper > max_atomic_number:
        raise ValueError(
            "batch.atomic_number contains a value outside the configured vocabulary"
        )

    num_nodes = atomic_number.numel()
    pos = batch_positions(batch, atomic_number)
    num_graphs = validate_batched_molecular_graph(
        edge_index,
        graph_batch,
        num_nodes=num_nodes,
        device=pos.device,
        edge_field=edge_field,
        forbid_self_loops=not allow_self_loops,
    )
    source, target = edge_index
    pairs = source * num_nodes + target
    if torch.unique(pairs).numel() != pairs.numel():
        raise ValueError(f"batch.{edge_field} must not contain duplicate edges")
    if reciprocal and not torch.isin(target * num_nodes + source, pairs).all():
        raise ValueError(f"batch.{edge_field} must contain reciprocal radius edges")
    return atomic_number, pos, edge_index, graph_batch, num_graphs
