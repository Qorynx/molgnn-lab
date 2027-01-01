"""Separate drug connectivity and QM9 geometric inputs for TrimNet."""

from collections.abc import Sequence

import numpy as np
import torch
from rdkit import Chem
from torch import Tensor

from ...data import MolecularData
from ...geometry import explicit_hydrogen_geometry
from ...transforms.attentive_fields import atom_fields, cip_flags, ordered_features
from ...transforms.base import TransformError, with_shared_geometry
from ...transforms.native_features import base_feature_roles, native_graph


def _drug_atom(atom: Chem.Atom) -> list[float]:
    if atom.GetDegree() > 10:
        raise TransformError("TrimNet drug atom degree must be in [0, 10]")
    degrees = [float(atom.GetDegree() == index) for index in range(11)]
    return [
        *atom_fields(atom, degrees, include_h_count=False),
        *cip_flags(atom),
        float(atom.HasProp("_ChiralityPossible")),
    ]


def add_trimnet_drug(data: MolecularData) -> MolecularData:
    result = data.clone()
    result.trimnet_x, result.trimnet_edge_index, result.trimnet_edge_attr = (
        ordered_features(data, _drug_atom)
    )
    result.trimnet_batch = data.edge_index.new_zeros(result.trimnet_x.size(0))
    return result


def _quantum_nodes(molecule: Chem.Mol, positions: Tensor) -> Tensor:
    roles = base_feature_roles(molecule)
    types = Chem.HybridizationType
    rows = []
    for atom in molecule.GetAtoms():
        rows.append(
            [
                *(
                    atom.GetSymbol() == symbol
                    for symbol in ("H", "C", "N", "O", "F", "Cl", "S")
                ),
                atom.GetAtomicNum(),
                atom.GetIdx() in roles["Acceptor"],
                atom.GetIdx() in roles["Donor"],
                atom.GetIsAromatic(),
                *(
                    atom.GetHybridization() == kind
                    for kind in (types.SP, types.SP2, types.SP3)
                ),
                atom.GetTotalNumHs(includeNeighbors=True),
                atom.GetFormalCharge(),
                atom.GetValence(Chem.ValenceType.EXPLICIT),
                atom.GetValence(Chem.ValenceType.IMPLICIT),
                atom.GetNumExplicitHs(),
                atom.GetNumRadicalElectrons(),
            ]
        )
    return positions.new_tensor(rows)


def _statistics(values: Sequence[float]) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    return max(values), sum(values), sum(values) / len(values)


def _bond_row(
    bond: Chem.Bond, origin: int, target: Chem.Atom, coordinates: np.ndarray
) -> list[float]:
    kinds = Chem.BondType
    first = coordinates[target.GetIdx()] - coordinates[origin]
    distance = np.linalg.norm(first)
    angles = []
    areas = []
    lengths = []
    for atom in target.GetNeighbors():
        if atom.GetIdx() == origin:
            continue
        # Upstream uses vectors i->j and i->k, hence the vertex is i.
        other = coordinates[atom.GetIdx()] - coordinates[origin]
        length = np.linalg.norm(other)
        cosine = first.dot(other) / (distance * length)
        angles.append(np.arccos(np.clip(cosine, -1.0, 1.0)))
        areas.append(0.5 * np.linalg.norm(np.cross(first, other)))
        lengths.append(length)
    return [
        *(
            bond.GetBondType() == kind
            for kind in (kinds.SINGLE, kinds.DOUBLE, kinds.TRIPLE, kinds.AROMATIC)
        ),
        *_statistics(angles),
        *_statistics(areas),
        *_statistics(lengths),
        np.linalg.norm(first, ord=1),
        distance,
    ]


def _quantum_edges(molecule: Chem.Mol, positions: Tensor) -> tuple[Tensor, Tensor]:
    count = molecule.GetNumAtoms()
    nodes = torch.arange(count, device=positions.device)
    pairs = torch.cartesian_prod(nodes, nodes)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    source, target = pairs.t()
    distances = (positions[source] - positions[target]).norm(dim=-1)
    if (distances == 0).any():
        raise TransformError("TrimNet quantum requires distinct atomic coordinates")
    features = positions.new_zeros(count, count, 15)
    coordinates = positions.detach().cpu().double().numpy()
    for bond in molecule.GetBonds():
        begin, end = bond.GetBeginAtom(), bond.GetEndAtom()
        for left, right in ((begin, end), (end, begin)):
            row = _bond_row(bond, left.GetIdx(), right, coordinates)
            features[left.GetIdx(), right.GetIdx()] = positions.new_tensor(row)
    if distances.numel():
        distances = distances / distances.max()
    return pairs.t().contiguous(), torch.cat(
        (features[source, target], distances[:, None]), dim=-1
    )


def add_trimnet_quantum(data: MolecularData) -> MolecularData:
    result = with_shared_geometry(data)
    molecule, _ = native_graph(result)
    molecule, positions = explicit_hydrogen_geometry(result, molecule)
    if Chem.AddHs(molecule).GetNumAtoms() != molecule.GetNumAtoms():
        raise TransformError("TrimNet quantum requires explicit hydrogen coordinates")
    result.trimnet_x = _quantum_nodes(molecule, positions)
    result.trimnet_edge_index, result.trimnet_edge_attr = _quantum_edges(
        molecule, positions
    )
    result.trimnet_batch = data.edge_index.new_zeros(result.trimnet_x.size(0))
    return result
