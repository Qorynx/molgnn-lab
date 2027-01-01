"""Table 10.1 atom features for the two typed MPNN profiles."""

import torch
from rdkit import Chem

from ..data import MolecularData
from .base import TransformError
from .mpnn import add_mpnn_3d_distance_bins_inputs, add_mpnn_edge_types
from .native_features import base_feature_roles, native_graph

_ELEMENTS = (1, 6, 7, 8, 9)
_HYBRIDIZATIONS = (
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
)


def add_mpnn_qm9(data: MolecularData, *, distance: bool) -> MolecularData:
    molecule, _ = native_graph(data)
    roles = base_feature_roles(molecule)
    rows = []
    for atom in molecule.GetAtoms():
        number = atom.GetAtomicNum()
        if number not in _ELEMENTS:
            raise TransformError("MPNN QM9 features support only H, C, N, O and F")
        rows.append(
            [
                *(number == element for element in _ELEMENTS),
                number,
                atom.GetIdx() in roles["Acceptor"],
                atom.GetIdx() in roles["Donor"],
                atom.GetIsAromatic(),
                *(atom.GetHybridization() == kind for kind in _HYBRIDIZATIONS),
                atom.GetTotalNumHs(includeNeighbors=True),
            ]
        )
    result = (
        add_mpnn_3d_distance_bins_inputs(data)
        if distance
        else add_mpnn_edge_types(data)
    )
    result.mpnn_qm9_x = data.x.new_tensor(rows, dtype=torch.float32)
    numbers = getattr(data, "atomic_number", None)
    if (
        distance
        and numbers is not None
        and not torch.equal(numbers, result.mpnn_qm9_x[:, 5].long())
    ):
        raise TransformError("MPNN QM9 positions and atom order disagree")
    return result
