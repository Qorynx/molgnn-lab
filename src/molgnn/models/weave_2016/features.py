"""DeepChem's default ordered pairs include self and every reachable atom, even beyond seven hops."""

import torch
from rdkit import Chem

from ...data import MolecularData
from ...transforms.drug_features import DRUG_BOND_TYPES, drug_atom_features
from ...transforms.native_features import native_graph


def add_deepchem_weave(data: MolecularData) -> MolecularData:
    mol, _ = native_graph(data)
    device = data.x.device
    distance = torch.as_tensor(Chem.GetDistanceMatrix(mol), device=device)
    source, target = torch.where(distance < mol.GetNumAtoms())
    pairs = torch.zeros((len(source), 14), device=device)
    lookup = torch.full(distance.shape, -1, dtype=torch.long, device=device)
    lookup[source, target] = torch.arange(len(source), device=device)
    for bond in mol.GetBonds():
        first, second = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        features = [bond.GetBondType() == kind for kind in DRUG_BOND_TYPES]
        features.extend((bond.GetIsConjugated(), bond.IsInRing()))
        pairs[lookup[[first, second], [second, first]], :6] = pairs.new_tensor(features)
    for ring in mol.GetRingInfo().AtomRings():
        members = torch.tensor(ring, device=device)
        pairs[lookup[members[:, None], members], 6] = 1
    pairs[source == target, 6] = 0
    hops = distance[source, target].long()
    valid = (hops > 0) & (hops <= 7)
    pairs[valid, 6 + hops[valid]] = 1
    sample = data.clone()
    sample.weave_atom = pairs.new_tensor(
        [drug_atom_features(atom) for atom in mol.GetAtoms()]
    )
    sample.weave_pair_index = torch.stack((source, target))
    sample.weave_pair_attr = pairs
    return sample
