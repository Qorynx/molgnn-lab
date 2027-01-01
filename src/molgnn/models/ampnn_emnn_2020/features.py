"""Ordered DeepChem inputs from the supplied EMN and AttentionGGNN loader."""

from rdkit import Chem

from ...data import MolecularData
from ...transforms.directed_edges import add_reverse_edge_index
from ...transforms.drug_features import DRUG_BOND_TYPES, drug_atom_features
from ...transforms.native_features import native_feature_tensors


def _bond(bond: Chem.Bond) -> list[bool]:
    kind = bond.GetBondType()
    if kind not in DRUG_BOND_TYPES:
        kind = DRUG_BOND_TYPES[0]
    return [kind == choice for choice in DRUG_BOND_TYPES]


def add_drug_discovery_inputs(data: MolecularData) -> MolecularData:
    sample = add_reverse_edge_index(data)
    atoms, bonds = native_feature_tensors(
        data, drug_atom_features, _bond, len(DRUG_BOND_TYPES)
    )
    sample.drug_atom_features = atoms
    sample.drug_bond_features = bonds
    sample.ampnn_edge_type = bonds.argmax(dim=1)
    return sample
