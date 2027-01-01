"""Native 39/10 feature encoding from AttentiveFP's legacy Featurizer.py."""

from __future__ import annotations

from rdkit import Chem

from ..data import MolecularData
from ..transforms.attentive_fields import atom_fields, bond_features, cip_flags
from ..transforms.native_features import native_feature_tensors


def atom_features(atom: Chem.Atom) -> list[float]:
    degree = atom.GetDegree()
    if degree not in range(6):
        raise ValueError("AttentiveFP source supports atom degrees 0 through 5")
    degrees = [float(degree == value) for value in range(6)]
    return [
        *atom_fields(atom, degrees),
        *cip_flags(atom),
        float(atom.HasProp("_ChiralityPossible")),
    ]


def add_attentivefp_features(data: MolecularData) -> MolecularData:
    transformed = data.clone()
    transformed.attentivefp_x, transformed.attentivefp_edge_attr = (
        native_feature_tensors(data, atom_features, bond_features, 10)
    )
    return transformed
