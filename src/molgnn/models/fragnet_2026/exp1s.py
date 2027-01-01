"""FragNet EXP1s atom, fragment and two directed line graphs."""

from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations, product

import torch
from rdkit import Chem
from rdkit.Chem import BRICS, rdMolTransforms
from torch import Tensor
from torch_geometric.utils import scatter

from ...data import MolecularData
from ...geometry import explicit_hydrogen_geometry
from ...transforms.base import TransformError
from ...transforms.native_features import native_graph

_BONDS = (
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
)
_DIRECTIONS = (
    Chem.BondDir.BEGINWEDGE,
    Chem.BondDir.BEGINDASH,
    Chem.BondDir.ENDDOWNRIGHT,
    Chem.BondDir.ENDUPRIGHT,
    Chem.BondDir.NONE,
)
_HYBRID = (
    Chem.HybridizationType.S,
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
    Chem.HybridizationType.SP3D,
    Chem.HybridizationType.SP3D2,
    Chem.HybridizationType.UNSPECIFIED,
)
_CHIRAL = (
    Chem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.ChiralType.CHI_UNSPECIFIED,
)
Pair = tuple[int, int]


def _encode(value: object, choices: Sequence[object]) -> list[bool]:
    selected = value if value in choices else choices[-1]
    return [item == selected for item in choices]


def _atom(atom: Chem.Atom) -> list[float]:
    if atom.GetDegree() > 10:
        raise TransformError("FragNet EXP1s supports degree at most ten")
    return [
        *_encode(atom.GetAtomicNum(), range(1, 119)),
        *_encode(atom.GetDegree(), range(11)),
        *_encode(atom.GetImplicitValence(), range(7)),
        *_encode(atom.GetFormalCharge(), range(-5, 6)),
        *_encode(atom.GetNumRadicalElectrons(), range(5)),
        *_encode(atom.GetHybridization(), _HYBRID),
        *_encode(atom.GetIsAromatic(), (False, True)),
        *_encode(atom.IsInRing(), (False, True)),
        *_encode(atom.GetChiralTag(), _CHIRAL),
        atom.GetTotalNumHs(),
    ]


def _bond(bond: Chem.Bond) -> list[bool]:
    return [
        *(bond.GetBondType() == kind for kind in _BONDS),
        *_encode(bond.GetIsConjugated(), (False, True)),
        *_encode(bond.IsInRing(), (False, True)),
        *_encode(
            str(bond.GetStereo()), ("STEREOANY", "STEREOZ", "STEREOE", "STEREONONE")
        ),
        *_encode(bond.GetBondDir(), _DIRECTIONS),
    ]


def _line_graph(pairs: list[Pair], *, connections: bool) -> list[Pair]:
    if connections and len(pairs) == 2:
        return [(0, 1), (1, 0)] if pairs[0] != pairs[1] else []
    incident = defaultdict(set)
    for index, (first, second) in enumerate(pairs):
        incident[first].add(index)
        incident[second].add(index)
    rows = []
    for index, (first, second) in enumerate(pairs):
        for neighbor in sorted(incident[first] | incident[second]):
            if len({first, second}.intersection(pairs[neighbor])) == 1:
                rows.append((index, neighbor))
    return rows


def _bond_graph(
    molecule: Chem.Mol, edges: list[Pair], device: torch.device
) -> tuple[Tensor, Tensor]:
    linked = _line_graph(edges, connections=False)
    conformer = molecule.GetConformer()
    angles = []
    for left, right in linked:
        first, second = edges[left], edges[right]
        (center,) = set(first).intersection(second)
        start, end = set(first).symmetric_difference(second)
        angles.append(rdMolTransforms.GetAngleRad(conformer, start, center, end))
    indices = {pair: index for index, pair in enumerate(edges)}
    for component in Chem.GetMolFrags(molecule):
        if len(component) == 2:
            forward, reverse = indices[component], indices[component[::-1]]
            linked.extend(((forward, reverse), (reverse, forward)))
            angles.extend((0.0, 0.0))
    cosine = (
        torch.tensor(angles, dtype=torch.float64, device=device)
        .cos()
        .float()
        .reshape(-1, 1)
    )
    if not torch.isfinite(cosine).all():
        raise TransformError(
            "FragNet bond angles require finite non-degenerate coordinates"
        )
    return _indices(linked, device), cosine


def _fragments(molecule: Chem.Mol) -> tuple[list[int], list[Pair], list[list[bool]]]:
    cuts = [endpoints for endpoints, _ in BRICS.FindBRICSBonds(molecule)]
    broken = Chem.RWMol(molecule)
    for start, end in cuts:
        broken.RemoveBond(start, end)
    parts = Chem.GetMolFrags(broken)
    assignment = [0] * molecule.GetNumAtoms()
    for fragment, atoms in enumerate(parts):
        for atom in atoms:
            assignment[atom] = fragment
    links = []
    for start, end in cuts:
        bond = molecule.GetBondBetweenAtoms(start, end)
        links.append((assignment[start], assignment[end], bond.GetBondType()))
    if len(parts) == 1:
        links.append((0, 0, "self_cn"))
    groups = [
        sorted({assignment[atom] for atom in group})
        for group in Chem.GetMolFrags(molecule)
    ]
    for first, second in combinations(groups, 2):
        links.extend((left, right, "iso_cn3") for left, right in product(first, second))
    pairs = []
    features = []
    for start, end, kind in links:
        directions = [(start, end)] if len(parts) == 1 else [(start, end), (end, start)]
        pairs.extend(directions)
        features.extend(
            [[kind == value for value in (*_BONDS, "self_cn", "iso_cn3")]]
            * len(directions)
        )
    return assignment, pairs, features


def _indices(rows: list[Pair], device: torch.device) -> Tensor:
    return (
        torch.tensor(rows, device=device, dtype=torch.long)
        .reshape(-1, 2)
        .t()
        .contiguous()
    )


def _with_positions(data: MolecularData) -> tuple[Chem.Mol, Tensor]:
    molecule, _ = native_graph(data)
    molecule, positions = explicit_hydrogen_geometry(data, molecule)
    if not molecule.GetNumBonds():
        raise TransformError("FragNet EXP1s needs a bonded molecule")
    if molecule.GetAtomWithIdx(molecule.GetNumAtoms() - 1).GetDegree() == 0:
        raise TransformError(
            "FragNet EXP1s source omits a molecule whose last atom is isolated"
        )
    molecule.RemoveAllConformers()
    conformer = Chem.Conformer(molecule.GetNumAtoms())
    for index, point in enumerate(positions.tolist()):
        conformer.SetAtomPosition(index, point)
    molecule.AddConformer(conformer)
    Chem.WedgeMolBonds(molecule, molecule.GetConformer())
    return molecule, positions


def add_exp1s(data: MolecularData) -> MolecularData:
    molecule, positions = _with_positions(data)
    result = data.clone()
    device = data.x.device
    result.num_nodes = molecule.GetNumAtoms()
    result.x = positions.new_tensor([_atom(atom) for atom in molecule.GetAtoms()])
    result.pos = positions
    result.atomic_number = torch.tensor(
        [atom.GetAtomicNum() for atom in molecule.GetAtoms()], device=device
    )
    edges = []
    attributes = []
    for bond in molecule.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend(((start, end), (end, start)))
        attributes.extend([_bond(bond)] * 2)
    result.edge_index = _indices(edges, device)
    result.edge_attr = positions.new_tensor(attributes)
    result.edge_index_bonds_graph, result.edge_attr_bonds = _bond_graph(
        molecule, edges, device
    )
    assignment, pairs, features = _fragments(molecule)
    result.atom_to_fragment = torch.tensor(assignment, dtype=torch.long, device=device)
    result.x_frags = scatter(result.x, result.atom_to_fragment, dim=0, reduce="sum")
    result.frag_batch = torch.zeros(
        len(result.x_frags), dtype=torch.long, device=device
    )
    result.frag_index = _indices(pairs, device)
    result.frag_connection_features = positions.new_tensor(features)
    result.edge_index_fbonds = _indices(_line_graph(pairs, connections=True), device)
    left, right = result.edge_index_fbonds
    result.edge_attr_fbonds = (
        result.frag_connection_features[left] + result.frag_connection_features[right]
    )
    return result
