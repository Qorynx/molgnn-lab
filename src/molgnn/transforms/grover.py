"""GROVER-specific directed-bond and feature adaptation preparation."""

from __future__ import annotations

import torch

from ..data import MolecularData
from .base import paired_bonds


def add_grover_inputs(data: MolecularData) -> MolecularData:
    """Build directed [source atom, bond] features and molecule-local reverse indices."""

    x, edge_index, edge_attr, reverse = paired_bonds(data)
    transformed = data.clone()
    transformed.grover_f_atoms = x.clone()
    transformed.grover_f_bonds = torch.cat((x[edge_index[0]], edge_attr), dim=-1)
    transformed.grover_reverse_bond = reverse
    return transformed


__all__ = ["add_grover_inputs"]
