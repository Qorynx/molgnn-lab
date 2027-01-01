"""Shared RDKit fields for the AttentiveFP, ResGAT and HiGNN encodings."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

from rdkit import Chem
from rdkit.Chem.rdchem import BondType, HybridizationType
from torch import Tensor

from ..data import MolecularData
from .native_features import native_feature_tensors

_Category = TypeVar("_Category")


def _last_bucket(value: _Category, vocabulary: Sequence[_Category]) -> list[float]:
    selected = value if value in vocabulary else vocabulary[-1]
    return [float(selected == item) for item in vocabulary]


def cip_flags(atom: Chem.Atom) -> list[float]:
    return (
        _last_bucket(atom.GetProp("_CIPCode"), ("R", "S"))
        if atom.HasProp("_CIPCode")
        else [0.0, 0.0]
    )


def atom_fields(
    atom: Chem.Atom, degree_flags: Sequence[float], *, include_h_count: bool = True
) -> list[float]:
    return [
        *_last_bucket(
            atom.GetSymbol(),
            (
                "B",
                "C",
                "N",
                "O",
                "F",
                "Si",
                "P",
                "S",
                "Cl",
                "As",
                "Se",
                "Br",
                "Te",
                "I",
                "At",
                "other",
            ),
        ),
        *degree_flags,
        float(atom.GetFormalCharge()),
        float(atom.GetNumRadicalElectrons()),
        *_last_bucket(
            atom.GetHybridization(),
            (
                HybridizationType.SP,
                HybridizationType.SP2,
                HybridizationType.SP3,
                HybridizationType.SP3D,
                HybridizationType.SP3D2,
                "other",
            ),
        ),
        float(atom.GetIsAromatic()),
        *(
            _last_bucket(atom.GetTotalNumHs(), (0, 1, 2, 3, 4))
            if include_h_count
            else []
        ),
    ]


def bond_features(bond: Chem.Bond) -> list[float]:
    return [
        *(
            float(bond.GetBondType() == value)
            for value in (
                BondType.SINGLE,
                BondType.DOUBLE,
                BondType.TRIPLE,
                BondType.AROMATIC,
            )
        ),
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
        *_last_bucket(
            str(bond.GetStereo()), ("STEREONONE", "STEREOANY", "STEREOZ", "STEREOE")
        ),
    ]


def ordered_features(
    data: MolecularData, encoder: Callable[[Chem.Atom], Sequence[float]]
) -> tuple[Tensor, Tensor, Tensor]:
    """Return native tensors in the sources' nested (source, destination) order."""
    atoms, bonds = native_feature_tensors(data, encoder, bond_features, 10)
    source, target = data.edge_index
    order = (source * atoms.size(0) + target).argsort()
    return atoms, data.edge_index[:, order], bonds[order]
