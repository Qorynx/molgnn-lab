"""The identical 151/165 feature and padding contract used by CD-MVGNN and GROVER."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import torch
from rdkit import Chem
from torch import Tensor
from torch_geometric.data import Batch

from ..data import MolecularData
from ..transforms.base import TransformError
from ..transforms.directed_edges import add_reverse_edge_index
from ..transforms.native_features import native_feature_tensors, source_molecule
from .dmpnn_2024.features import bond_features
from .kpgt_2022.descriptors import compute_rdkit2d_normalized

ATOM_DIM = 151
BOND_DIM = 165
_PATTERNS = (
    (
        "[$([O,S;H1;v2;!$(*-*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),"
        "$([N;v3;!$(N-*=[O,N,P,S])]),n&H0&+0,$([o,s;+0;!$([o,s]:n);!$([o,s]:c:n)])]"
    ),
    "[$([N;!H0;v3,v4&+1]),$([O,S;H1;+0]),n&H1&+0]",
    "[$([C,S](=[O,S,P])-[O;H1,-1])]",
    (
        "[#7;+,$([N;H2&+0][$([C,a]);!$([C,a](=O))]),"
        "$([N;H1&+0]([$([C,a]);!$([C,a](=O))])[$([C,a]);!$([C,a](=O))]),"
        "$([N;H0&+0]([C;!$(C(=O))])([C;!$(C(=O))])[C;!$(C(=O))])]"
    ),
)


def _one_hot(value: int, choices: tuple[int, ...]) -> list[int]:
    encoded = [0] * (len(choices) + 1)
    # The source uses Python negative indexing for formal charge.
    index = (
        value if min(choices) < 0 else choices.index(value) if value in choices else -1
    )
    encoded[index] = 1
    return encoded


def atom_features(atom: Chem.Atom, matches: tuple[set[int], ...]) -> list[float]:
    hybridization = Chem.rdchem.HybridizationType
    index = atom.GetIdx()
    return [
        *_one_hot(atom.GetAtomicNum() - 1, tuple(range(100))),
        *_one_hot(atom.GetTotalDegree(), tuple(range(6))),
        *_one_hot(atom.GetFormalCharge(), (-1, -2, 1, 2, 0)),
        *_one_hot(int(atom.GetChiralTag()), tuple(range(4))),
        *_one_hot(atom.GetTotalNumHs(), tuple(range(5))),
        *_one_hot(
            int(atom.GetHybridization()),
            (
                hybridization.SP,
                hybridization.SP2,
                hybridization.SP3,
                hybridization.SP3D,
                hybridization.SP3D2,
            ),
        ),
        float(atom.GetIsAromatic()),
        0.01 * atom.GetMass(),
        *_one_hot(atom.GetValence(Chem.ValenceType.IMPLICIT), tuple(range(7))),
        *(float(index in matched) for matched in matches),
        *(float(atom.IsInRingSize(size)) for size in range(3, 9)),
    ]


def add_features(
    data: MolecularData, *, namespace: str, descriptors: bool
) -> MolecularData:
    molecule = source_molecule(data, data.smiles)
    if molecule is None:
        raise TransformError("Native 151/165 graphs require valid molecular SMILES")
    matches = tuple(
        {
            index
            for match in molecule.GetSubstructMatches(Chem.MolFromSmarts(pattern))
            for index in match
        }
        for pattern in _PATTERNS
    )
    atoms, bonds = native_feature_tensors(
        data, lambda atom: atom_features(atom, matches), bond_features, 14
    )
    source, target = data.edge_index
    # Source enumerates each undirected atom pair lexically, then both directions.
    key = (
        torch.minimum(source, target) * data.num_nodes + torch.maximum(source, target)
    ) * 2
    order = torch.argsort(key + (source > target).long())
    transformed = data.clone()
    transformed.edge_index = data.edge_index[:, order]
    transformed.edge_attr = data.edge_attr[order]
    transformed = add_reverse_edge_index(transformed)
    setattr(transformed, f"{namespace}_x", atoms)
    setattr(
        transformed,
        f"{namespace}_edge_attr",
        torch.cat((atoms[transformed.edge_index[0]], bonds[order]), dim=1),
    )
    if descriptors:
        setattr(
            transformed,
            f"{namespace}_descriptors",
            torch.tensor(
                [compute_rdkit2d_normalized(molecule)],
                dtype=torch.float32,
                device=data.x.device,
            ),
        )
    return transformed


@dataclass(frozen=True)
class PaddedGraph:
    atoms: Tensor
    bonds: Tensor
    a2b: Tensor
    b2a: Tensor
    b2revb: Tensor
    a2a: Tensor
    scope: tuple[tuple[int, int], ...]


def padded_graph(batch: Batch, *, namespace: str) -> PaddedGraph:
    atoms = getattr(batch, f"{namespace}_x")
    bonds = getattr(batch, f"{namespace}_edge_attr")
    if atoms.shape != (batch.num_nodes, ATOM_DIM) or bonds.shape != (
        batch.num_edges,
        BOND_DIM,
    ):
        raise ValueError(
            "Native 151/165 graphs require native 151 atom and 165 bond features"
        )
    source, target = batch.edge_index + 1
    counts = torch.bincount(target, minlength=atoms.shape[0] + 1)
    width = max(1, int(counts.max()))
    incoming = target.new_zeros((atoms.shape[0] + 1, width))
    order = torch.argsort(target, stable=True)
    starts = counts.cumsum(0) - counts
    slots = torch.arange(target.numel(), device=target.device) - starts[target[order]]
    incoming[target[order], slots] = order + 1
    b2a = torch.cat((source.new_zeros(1), source))
    reverse = torch.cat((source.new_zeros(1), batch.reverse_edge_index + 1))
    pointers = batch.ptr.tolist()
    scope = tuple((start + 1, end - start) for start, end in pairwise(pointers))
    return PaddedGraph(
        torch.cat((atoms.new_zeros(1, ATOM_DIM), atoms)),
        torch.cat((bonds.new_zeros(1, BOND_DIM), bonds)),
        incoming,
        b2a,
        reverse,
        b2a[incoming],
        scope,
    )
