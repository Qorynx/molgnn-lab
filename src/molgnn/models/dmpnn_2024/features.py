"""Chemprop 2.2.3 multi-hot feature layouts, including its V1 option."""

from __future__ import annotations

from functools import partial

from rdkit import Chem
from rdkit.Chem.rdchem import BondType, HybridizationType

from ...data import MolecularData
from ...featurizer import one_hot_with_unknown
from ...transforms.directed_edges import add_reverse_edge_index
from ...transforms.native_features import native_feature_tensors

FEATURE_DIMS = {"v1": 133, "v2": 72}
_V1_HYBRIDIZATION = (
    HybridizationType.SP,
    HybridizationType.SP2,
    HybridizationType.SP3,
    HybridizationType.SP3D,
    HybridizationType.SP3D2,
)
_V2_HYBRIDIZATION = (
    HybridizationType.S,
    HybridizationType.SP,
    HybridizationType.SP2,
    HybridizationType.SP2D,
    HybridizationType.SP3,
    HybridizationType.SP3D,
    HybridizationType.SP3D2,
)


def atom_features(atom: Chem.Atom, *, version: str) -> list[float]:
    if version not in FEATURE_DIMS:
        raise ValueError(f"Unknown Chemprop feature version: {version}")
    elements = tuple(range(1, 101)) if version == "v1" else (*range(1, 37), 53)
    hybridizations = _V1_HYBRIDIZATION if version == "v1" else _V2_HYBRIDIZATION
    return [
        *one_hot_with_unknown(atom.GetAtomicNum(), elements),
        *one_hot_with_unknown(atom.GetTotalDegree(), tuple(range(6))),
        *one_hot_with_unknown(atom.GetFormalCharge(), (-1, -2, 1, 2, 0)),
        *one_hot_with_unknown(int(atom.GetChiralTag()), tuple(range(4))),
        *one_hot_with_unknown(int(atom.GetTotalNumHs()), tuple(range(5))),
        *one_hot_with_unknown(atom.GetHybridization(), hybridizations),
        float(atom.GetIsAromatic()),
        0.01 * atom.GetMass(),
    ]


def bond_features(bond: Chem.Bond) -> list[float]:
    return [
        0.0,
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
        *one_hot_with_unknown(int(bond.GetStereo()), tuple(range(6))),
    ]


def add_chemprop_features(data: MolecularData, *, version: str) -> MolecularData:
    transformed = add_reverse_edge_index(data)
    transformed.dmpnn_x, transformed.dmpnn_edge_attr = native_feature_tensors(
        data, partial(atom_features, version=version), bond_features, 14
    )
    return transformed
