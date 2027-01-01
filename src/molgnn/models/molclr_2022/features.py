"""MolCLR categorical graph with source explicit-hydrogen and index domains."""

from __future__ import annotations

import torch
from rdkit import Chem
from torch import Tensor
from torch_geometric.data import Data

from ...data import MolecularData
from ...transforms.base import TransformError

_CHIRALITY = (
    Chem.ChiralType.CHI_UNSPECIFIED,
    Chem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
)
_BONDS = (
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
)
_DIRECTIONS = (Chem.BondDir.NONE, Chem.BondDir.ENDUPRIGHT, Chem.BondDir.ENDDOWNRIGHT)


class MolCLRData(MolecularData):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "molclr_edge_index":
            return self.molclr_x.shape[0]
        return super().__inc__(key, value, *args, **kwargs)


def source_graph(smiles: str, *, explicit_hydrogens: bool = True) -> Data:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise TransformError("MolCLR requires a nonempty molecular SMILES")
    if explicit_hydrogens:
        molecule = Chem.AddHs(molecule)
    atoms = []
    for atom in molecule.GetAtoms():
        if not 1 <= atom.GetAtomicNum() <= 118 or atom.GetChiralTag() not in _CHIRALITY:
            raise TransformError(
                "MolCLR source embeddings do not support this element/chirality token"
            )
        atoms.append((atom.GetAtomicNum() - 1, _CHIRALITY.index(atom.GetChiralTag())))
    edges, features = [], []
    for bond in molecule.GetBonds():
        if bond.GetBondType() not in _BONDS or bond.GetBondDir() not in _DIRECTIONS:
            raise TransformError(
                "MolCLR source embeddings do not support this bond token"
            )
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend(((start, end), (end, start)))
        feature = (
            _BONDS.index(bond.GetBondType()),
            _DIRECTIONS.index(bond.GetBondDir()),
        )
        features.extend((feature, feature))
    return Data(
        x=torch.tensor(atoms, dtype=torch.long),
        edge_index=torch.tensor(edges, dtype=torch.long)
        .reshape(-1, 2)
        .t()
        .contiguous(),
        edge_attr=torch.tensor(features, dtype=torch.long).reshape(-1, 2),
    )


def add_molclr_features(data: MolecularData) -> MolCLRData:
    graph = source_graph(data.smiles).to(data.x.device)
    transformed = MolCLRData(**data.to_dict())
    transformed.molclr_x = graph.x
    transformed.molclr_edge_index = graph.edge_index
    transformed.molclr_edge_attr = graph.edge_attr
    transformed.molclr_atom_count = torch.tensor(
        [graph.num_nodes], device=data.x.device, dtype=torch.long
    )
    return transformed


def native_graph_batch(batch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    counts = batch.molclr_atom_count
    graph_batch = torch.repeat_interleave(
        torch.arange(counts.numel(), device=counts.device), counts
    )
    if graph_batch.numel() != batch.molclr_x.shape[0]:
        raise ValueError("MolCLR native atom counts do not match the batched graph")
    return batch.molclr_x, batch.molclr_edge_index, batch.molclr_edge_attr, graph_batch
