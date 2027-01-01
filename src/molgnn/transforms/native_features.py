"""Connectivity validation shared by native atom/bond feature encoders."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

import torch
from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures

from ..data import MolecularData
from .base import TransformError


@lru_cache(maxsize=1)
def _feature_factory():
    return ChemicalFeatures.BuildFeatureFactory(
        str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef")
    )


def base_feature_roles(molecule: Chem.Mol) -> dict[str, set[int]]:
    roles = {"Acceptor": set(), "Donor": set()}
    for feature in _feature_factory().GetFeaturesForMol(molecule):
        if feature.GetFamily() in roles:
            roles[feature.GetFamily()].update(feature.GetAtomIds())
    return roles


def source_molecule(data: MolecularData | None, smiles: str) -> Chem.Mol | None:
    """Use the indexed structure when SMILES traversal could reorder atoms or drop H."""
    source = getattr(data, "source_mol_hex", None)
    if source is not None:
        return Chem.Mol(bytes.fromhex(source))
    return Chem.MolFromSmiles(smiles)


def native_graph(data: MolecularData) -> tuple[Chem.Mol, list[tuple[int, int]]]:
    smiles = getattr(data, "smiles", None)
    if not isinstance(smiles, str):
        raise TransformError("Native features require source SMILES")
    molecule = source_molecule(data, smiles)
    if molecule is None or molecule.GetNumAtoms() != data.num_nodes:
        raise TransformError("Native features require matching SMILES atom indices")
    expected = [
        pair
        for bond in molecule.GetBonds()
        for pair in (
            (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
            (bond.GetEndAtomIdx(), bond.GetBeginAtomIdx()),
        )
    ]
    actual = [tuple(pair) for pair in data.edge_index.t().tolist()]
    if Counter(actual) != Counter(expected):
        raise TransformError(
            "Native features require the source molecular connectivity"
        )
    return molecule, actual


def native_feature_tensors(
    data: MolecularData,
    atom_encoder: Callable[[Chem.Atom], Sequence[float]],
    bond_encoder: Callable[[Chem.Bond], Sequence[float]],
    bond_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    molecule, actual = native_graph(data)
    atoms = torch.tensor(
        [atom_encoder(atom) for atom in molecule.GetAtoms()],
        dtype=torch.float32,
        device=data.x.device,
    )
    bonds = torch.tensor(
        [bond_encoder(molecule.GetBondBetweenAtoms(*pair)) for pair in actual],
        dtype=torch.float32,
        device=data.x.device,
    ).reshape(-1, bond_dim)
    return atoms, bonds
