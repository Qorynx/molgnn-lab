"""HimNet loader.py uses 89 atom columns and self-reversing hierarchy rows."""

import torch
from rdkit import Chem

from ...data import MolecularData
from ...transforms.base import TransformError
from ...transforms.himnet import himnet_fingerprints
from ...transforms.source_brics import source_brics_cliques
from .data import HimNetData

_ELEMENTS = (
    1,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    35,
    38,
    39,
    40,
    42,
    43,
    46,
    47,
    48,
    49,
    50,
    51,
    53,
    56,
    57,
    60,
    62,
    63,
    64,
    66,
    70,
    78,
    79,
    80,
    81,
    82,
    83,
    88,
    98,
)
_HYBRIDIZATIONS = tuple(
    getattr(Chem.HybridizationType, kind)
    for kind in ("UNSPECIFIED", "S", "SP", "SP2", "SP3", "SP3D", "SP3D2")
)
_STEREO = (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOE)


def _one_hot(value, choices) -> list[int]:
    if value not in choices:
        raise TransformError(f"HimNet has no category for {value!r} in {choices}")
    return [int(value == item) for item in choices]


def _atom_features(atom: Chem.Atom) -> list[int]:
    return [
        *_one_hot(atom.GetAtomicNum(), _ELEMENTS),
        *_one_hot(atom.GetTotalDegree(), range(7)),
        *_one_hot(atom.GetFormalCharge(), (-1, -2, 1, 2, 3, 0)),
        *_one_hot(int(atom.GetChiralTag()), range(3)),
        *_one_hot(atom.GetTotalNumHs(), range(5)),
        *_one_hot(atom.GetHybridization(), _HYBRIDIZATIONS),
        int(atom.GetIsAromatic()),
    ]


def _bond_features(bond: Chem.Bond) -> list[int]:
    kinds = (
        Chem.BondType.SINGLE,
        Chem.BondType.DOUBLE,
        Chem.BondType.TRIPLE,
        Chem.BondType.AROMATIC,
    )
    return [
        *(int(bond.GetBondType() == kind) for kind in kinds),
        int(bond.GetIsConjugated()),
        int(bond.IsInRing()),
        *_one_hot(bond.GetStereo(), _STEREO),
    ]


def _source_edges(mol, motifs, cuts):
    edges = []
    attributes = []
    for bond in mol.GetBonds():
        first, second = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend(((first, second), (second, first)))
        attributes.extend([_bond_features(bond)] * 2)
    num_atoms = mol.GetNumAtoms()
    membership = {
        atom: index for index, group in enumerate(motifs, num_atoms) for atom in group
    }
    cut_set = set(cuts)
    for index, (first, second) in enumerate(edges.copy()):
        if (first, second) in cut_set:
            left, right = membership[first], membership[second]
            edges.extend(((left, right), (right, left)))
            attributes.extend([attributes[index]] * 2)

    reverse = [index ^ 1 for index in range(len(edges))]
    # Both b2a and a2b reference the same node for the extra rows in HiMolGraph.
    loops = (
        [node for group in motifs for node in group]
        if motifs
        else list(range(num_atoms))
    )
    loops.extend(range(num_atoms, num_atoms + len(motifs)))
    reverse.extend(range(len(edges), len(edges) + len(loops)))
    edges.extend((node, node) for node in loops)
    attributes.extend([[0] * 9] * len(loops))
    return edges, attributes, reverse


def add_himnet_source(data: MolecularData) -> HimNetData:
    smiles = getattr(data, "smiles", None)
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumAtoms() == 0:
        raise TransformError("HimNet requires non-empty SMILES")
    device = data.x.device
    atoms = torch.tensor(
        [_atom_features(atom) for atom in mol.GetAtoms()],
        device=device,
        dtype=torch.float32,
    )
    motifs, cuts = source_brics_cliques(mol)
    rows = [atoms[group].sum(0) for group in motifs]
    nodes = torch.cat((atoms, torch.stack([*rows, atoms.sum(0)])))
    edges, attributes, reverse = _source_edges(mol, motifs, cuts)
    result = HimNetData(**data.clone().to_dict())
    result.himnet_x = nodes
    result.himnet_edge_index = (
        torch.tensor(edges, dtype=torch.long, device=device).t().contiguous()
    )
    result.himnet_edge_attr = torch.tensor(
        attributes, dtype=torch.float32, device=device
    )
    result.himnet_reverse_edge_index = torch.tensor(
        reverse, dtype=torch.long, device=device
    )
    result.himnet_node_batch = torch.zeros(len(nodes), dtype=torch.long, device=device)
    result.himnet_node_type = torch.tensor(
        [0] * len(atoms) + [1] * len(rows) + [2], device=device
    )
    result.himnet_fp = himnet_fingerprints(mol, device=device)
    return result
