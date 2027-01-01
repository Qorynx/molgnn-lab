"""PotentialNet's full staged protein-ligand graph architecture."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from ..base import BaseMolecularModel
from ..contracts import (
    batch_tensors,
    positive_int,
    validate_batched_molecular_graph,
    validate_dropout,
    validate_edge_types,
)
from .layers import LigandReadout, TypedRecurrentStage


class PotentialNet(BaseMolecularModel):
    """Propagate over bonds, optionally add spatial edges, then pool ligand atoms."""

    stage_type = TypedRecurrentStage
    _validate_edge_types = staticmethod(validate_edge_types)
    required_batch_fields = (
        "x",
        "potentialnet_bond_edge_index",
        "potentialnet_bond_edge_type",
        "ligand_mask",
        "batch",
    )

    def __init__(
        self,
        atom_dim: int,
        bond_hidden_dim: int = 256,
        spatial_hidden_dim: int = 256,
        gather_dim: int = 256,
        num_bond_edge_types: int = 5,
        num_stage2_edge_types: int = 9,
        num_bond_steps: int = 2,
        num_spatial_steps: int = 2,
        message_hidden_dim: int | None = None,
        readout_hidden_dims: Sequence[int] = (128, 32),
        num_targets: int = 1,
        dropout: float = 0.0,
        spatial_mode: str = "auto",
    ) -> None:
        super().__init__()
        for value, name in (
            (atom_dim, "atom_dim"),
            (bond_hidden_dim, "bond_hidden_dim"),
            (spatial_hidden_dim, "spatial_hidden_dim"),
            (gather_dim, "gather_dim"),
            (num_bond_edge_types, "num_bond_edge_types"),
            (num_stage2_edge_types, "num_stage2_edge_types"),
            (num_bond_steps, "num_bond_steps"),
            (num_spatial_steps, "num_spatial_steps"),
            (num_targets, "num_targets"),
        ):
            positive_int(value, name)
        if message_hidden_dim is not None:
            positive_int(message_hidden_dim, "message_hidden_dim")
        validate_dropout(dropout)
        if spatial_mode not in {"auto", "required", "disabled"}:
            raise ValueError("spatial_mode must be one of: auto, required, disabled")
        if bond_hidden_dim < atom_dim:
            raise ValueError(
                "bond_hidden_dim must be at least atom_dim for zero-padded Stage 1 h0"
            )
        if spatial_hidden_dim < gather_dim:
            raise ValueError(
                "spatial_hidden_dim must be at least gather_dim for zero-padded Stage 2 h0"
            )
        if num_stage2_edge_types < num_bond_edge_types:
            raise ValueError(
                "num_stage2_edge_types must include all num_bond_edge_types"
            )

        bond_message_hidden_dim = message_hidden_dim or bond_hidden_dim
        spatial_message_hidden_dim = message_hidden_dim or spatial_hidden_dim
        self.atom_dim = atom_dim
        self.bond_hidden_dim = bond_hidden_dim
        self.spatial_hidden_dim = spatial_hidden_dim
        self.gather_dim = gather_dim
        self.num_bond_edge_types = num_bond_edge_types
        self.num_stage2_edge_types = num_stage2_edge_types
        self.num_bond_steps = num_bond_steps
        self.num_spatial_steps = num_spatial_steps
        self.message_hidden_dim = message_hidden_dim
        self.num_targets = num_targets
        self.spatial_mode = spatial_mode

        self.stage1 = self.stage_type(
            input_dim=atom_dim,
            state_dim=bond_hidden_dim,
            gather_dim=gather_dim,
            num_edge_types=num_bond_edge_types,
            num_steps=num_bond_steps,
            message_hidden_dim=bond_message_hidden_dim,
            dropout=dropout,
        )
        self.stage2 = self.stage_type(
            input_dim=gather_dim,
            state_dim=spatial_hidden_dim,
            gather_dim=gather_dim,
            num_edge_types=num_stage2_edge_types,
            num_steps=num_spatial_steps,
            message_hidden_dim=spatial_message_hidden_dim,
            dropout=dropout,
        )
        self.readout = LigandReadout(
            gather_dim, readout_hidden_dims, num_targets, dropout
        )

    def reset_parameters(self) -> None:
        """Reset both independent recurrent stages and the final predictor."""

        self.stage1.reset_parameters()
        self.stage2.reset_parameters()
        self.readout.reset_parameters()

    def forward(self, batch: Batch) -> Tensor:
        x, bond_index, bond_type, ligand_mask, graph_batch = batch_tensors(
            batch, self.required_batch_fields
        )
        if x.ndim != 2 or x.shape[1] != self.atom_dim:
            raise ValueError(f"batch.x must have shape [N, {self.atom_dim}]")
        if x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError("batch.x must contain finite torch.float32 values")
        num_graphs = validate_batched_molecular_graph(
            bond_index,
            graph_batch,
            num_nodes=x.size(0),
            device=x.device,
            edge_field="potentialnet_bond_edge_index",
            forbid_self_loops=True,
        )
        self._validate_edge_types(
            bond_type,
            bond_index.size(1),
            self.num_bond_edge_types,
            "potentialnet_bond_edge_type",
            x.device,
        )
        if (
            ligand_mask.shape != (x.size(0),)
            or ligand_mask.dtype != torch.bool
            or ligand_mask.device != x.device
        ):
            raise ValueError(
                "batch.ligand_mask must be a boolean vector on the node device"
            )
        ligand_counts = scatter(
            ligand_mask.long(), graph_batch, dim_size=num_graphs, reduce="sum"
        )
        if torch.any(ligand_counts == 0):
            raise ValueError(
                "each PotentialNet graph must contain at least one ligand atom"
            )

        spatial = self._spatial_edges(batch, graph_batch, num_graphs)
        hidden = self.stage1(x, bond_index, bond_type)
        if spatial is not None:
            hidden = self.stage2(hidden, *spatial)
        return self.readout(hidden, ligand_mask, graph_batch, num_graphs)

    def _spatial_edges(
        self, batch: Batch, graph_batch: Tensor, num_graphs: int
    ) -> tuple[Tensor, Tensor] | None:
        """A batch uses a single branch. An explicit false marker permits empty placeholders."""
        device = graph_batch.device
        edge_index = getattr(batch, "potentialnet_stage2_edge_index", None)
        edge_type = getattr(batch, "potentialnet_stage2_edge_type", None)
        if (edge_index is None) != (edge_type is None):
            raise ValueError(
                "batch.potentialnet_stage2_edge_index and "
                "batch.potentialnet_stage2_edge_type must be provided together"
            )
        if edge_index is not None:
            if not isinstance(edge_index, Tensor) or not isinstance(edge_type, Tensor):
                raise ValueError("PotentialNet Stage 2 edges and types must be tensors")
            validate_batched_molecular_graph(
                edge_index,
                graph_batch,
                num_nodes=graph_batch.numel(),
                device=device,
                edge_field="potentialnet_stage2_edge_index",
                forbid_self_loops=True,
            )
            self._validate_edge_types(
                edge_type,
                edge_index.size(1),
                self.num_stage2_edge_types,
                "potentialnet_stage2_edge_type",
                device,
            )

        use_spatial = edge_index is not None
        marker = getattr(batch, "potentialnet_use_spatial", None)
        if marker is not None:
            if not isinstance(marker, Tensor):
                raise ValueError(
                    "batch.potentialnet_use_spatial must be a torch.Tensor"
                )
            if marker.dtype != torch.bool or marker.device != device:
                raise ValueError(
                    "batch.potentialnet_use_spatial must be a bool tensor on the node device"
                )
            if marker.ndim == 0 and num_graphs == 1:
                marker = marker.reshape(1)
            if marker.shape != (num_graphs,):
                raise ValueError(
                    "batch.potentialnet_use_spatial must have shape [num_graphs]"
                )
            if not torch.equal(marker, marker[:1].expand_as(marker)):
                raise ValueError(
                    "batch.potentialnet_use_spatial must be homogeneous across a batch"
                )
            use_spatial = bool(marker[0].item())
            if use_spatial and edge_index is None:
                raise ValueError(
                    "batch.potentialnet_use_spatial=True requires paired Stage 2 tensors"
                )
            if not use_spatial and edge_index is not None and edge_index.numel():
                raise ValueError(
                    "batch.potentialnet_use_spatial=False only permits empty "
                    "Stage 2 tensors"
                )

        if self.spatial_mode == "required" and not use_spatial:
            raise ValueError(
                "spatial_mode='required' requires paired PotentialNet Stage 2 tensors"
            )
        if self.spatial_mode == "disabled" and use_spatial:
            raise ValueError(
                "spatial_mode='disabled' does not accept PotentialNet Stage 2 tensors"
            )
        return (edge_index, edge_type) if use_spatial else None


__all__ = ["PotentialNet"]
