"""Lossless RDKit categories shared by the releases that use these exact tables."""

from rdkit import Chem
from torch import Tensor

from ..data import MolecularData
from .base import TransformError
from .native_features import native_graph
from .ogb_categorical import categorical_atom_attrs_from_mol
from .pretrain_gnns import (
    BOND_TYPE_TO_INDEX,
    CHIRALITY_TO_INDEX,
    atom_attrs_from_mol,
    bond_attrs_from_mol,
)

_OGB_STEREO = (
    "STEREONONE",
    "STEREOZ",
    "STEREOE",
    "STEREOCIS",
    "STEREOTRANS",
    "STEREOANY",
)


def simple_gin_categories(data: MolecularData) -> tuple[Tensor, Tensor]:
    """The legacy loaders list CHI_OTHER, but their embedding has only three rows."""
    mol, _ = native_graph(data)
    atoms = atom_attrs_from_mol(mol)
    if (atoms[:, 1] >= 3).any():
        raise TransformError(
            "The released simple GIN embedding supports three chirality tags"
        )
    bonds = bond_attrs_from_mol(mol, data.edge_index)
    return atoms.to(data.x.device), bonds.to(data.x.device)


def _ogb_bond(bond: Chem.Bond) -> tuple[int, int, int]:
    return (
        BOND_TYPE_TO_INDEX.get(bond.GetBondType(), 4),
        _OGB_STEREO.index(str(bond.GetStereo())),
        int(bond.GetIsConjugated()),
    )


def ogb_131_categories(data: MolecularData) -> tuple[Tensor, Tensor]:
    """OGB 1.3.1 tables with total degree, four chiral tags and radical counts."""
    mol, edges = native_graph(data)
    if any(atom.GetChiralTag() not in CHIRALITY_TO_INDEX for atom in mol.GetAtoms()):
        raise TransformError("OGB 1.3.1 supports four RDKit chirality tags")
    atoms = categorical_atom_attrs_from_mol(mol, total_degree=True)
    bonds = [_ogb_bond(mol.GetBondBetweenAtoms(*pair)) for pair in edges]
    return atoms.to(data.x.device), data.edge_index.new_tensor(bonds).reshape(-1, 3)
