"""GraphMVP simple and OGB categorical features for the same 2D graph."""

from __future__ import annotations

from ..data import MolecularData
from .base import TransformError
from .molebert import add_molebert_inputs
from .ogb_categorical import (
    categorical_atom_attrs_from_canonical,
    categorical_bond_attrs_from_canonical,
)


def add_graphmvp_inputs(data: MolecularData) -> MolecularData:
    """Attach GraphMVP's simple and OGB-compatible integer graph views."""

    if not isinstance(data, MolecularData):
        raise TransformError("GraphMVP transform requires MolecularData")
    # Match the simple profile's stereo alignment on explicit-H graphs.
    transformed = add_molebert_inputs(data.clone())
    transformed.graphmvp_simple_atom_attr = transformed.molebert_atom_attr.clone()
    transformed.graphmvp_simple_bond_attr = transformed.molebert_bond_attr.clone()
    transformed.graphmvp_ogb_atom_attr = categorical_atom_attrs_from_canonical(
        transformed
    )
    transformed.graphmvp_ogb_bond_attr = categorical_bond_attrs_from_canonical(
        transformed
    )
    return transformed


__all__ = ["add_graphmvp_inputs"]
