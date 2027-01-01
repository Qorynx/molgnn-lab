"""Competition feature subset from the 28-column PCQM4Mv2 preprocessing."""

from bisect import bisect_left

import numpy as np
import torch
from rdkit import Chem

from ...data import MolecularData
from ...transforms.base import TransformError
from ...transforms.gpspp import add_gpspp_inputs
from ...transforms.native_features import native_graph
from ...transforms.ogb_categorical import categorical_atom_attrs_from_mol

NODE_SIZES = (119, 9, 18, 10, 12, 12, 10, 6, 2, 2, 3)
EDGE_SIZES = (5, 6, 2)
_BOND_TYPES = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "misc")
_STEREO = ("STEREONONE", "STEREOZ", "STEREOE", "STEREOCIS", "STEREOTRANS", "STEREOANY")
_FAMILIES = {
    0: (1, 6, 7, 8, 15, 16, 34),
    1: (3, 11, 19, 37, 55, 87),
    2: (4, 12, 20, 38, 56, 88),
    4: range(57, 72),
    5: range(89, 104),
    6: (13, 31, 49, 50, 81, 82, 83, 84, 113, 114, 115, 166),
    7: (5, 14, 32, 33, 51, 52),
    8: (9, 17, 35, 53, 85, 117),
    9: (2, 10, 18, 36, 54, 86, 118),
}
_FAMILY = {
    number: index for index, elements in _FAMILIES.items() for number in elements
}


def _period_group(number: int) -> tuple[int, int, int]:
    family = _FAMILY.get(number, 3)
    if family in (4, 5):
        return family + 3, 2, family
    row = bisect_left((2, 10, 18, 36, 54, 86, 118), number)
    start = (1, 3, 11, 19, 37, 55, 87, 119)[row]
    column = number - start
    if row == 0 and column == 1:
        column = 17
    elif row in (1, 2) and column > 1:
        column += 10
    elif row >= 5 and column >= 17:
        column -= 14
    return row, column, family


def _chemical_features(molecule: Chem.Mol, data: MolecularData) -> None:
    categories = categorical_atom_attrs_from_mol(molecule, total_degree=True)
    periods = [_period_group(atomic + 1) for atomic in categories[:, 0].tolist()]
    centers = categories.new_zeros((len(categories), 1))
    for index, label in Chem.FindMolChiralCenters(molecule):
        centers[index] = ("R", "S").index(label) + 1
    nodes = torch.cat(
        (
            categories[:, :1],
            categories.new_tensor(periods),
            categories[:, 2:6],
            categories[:, 7:],
            centers,
        ),
        dim=1,
    )
    data.gps_nodes = nodes.to(data.x.device)
    pairs = []
    attributes = []
    for bond in molecule.GetBonds():
        pairs.append((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        attributes.append(
            (
                _BOND_TYPES.index(str(bond.GetBondType())),
                _STEREO.index(str(bond.GetStereo())),
                int(bond.IsInRing()),
            )
        )
    forward = data.edge_index.new_tensor(pairs).reshape(-1, 2).t()
    data.gps_edge_index = torch.cat((forward, forward.flip(0)), dim=1)
    data.gps_edges = data.edge_index.new_tensor(attributes).reshape(-1, 3).repeat(2, 1)


def _spectral(adjacency: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = len(adjacency)
    values = np.zeros((count, 7), dtype=np.float32)
    vectors = np.zeros_like(values)
    if adjacency.any():
        laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
        spectrum, basis = np.linalg.eigh(laplacian.astype(np.float32))
        selected = spectrum.argsort()[1:8]
        values[:, : len(selected)] = np.maximum(spectrum[selected], 0.0)
        columns = basis[:, selected]
        vectors[:, : len(selected)] = columns / np.linalg.norm(columns, axis=0).clip(
            min=1e-12
        )
    return values, vectors


def _walk_features(adjacency: np.ndarray) -> np.ndarray:
    transition = adjacency / adjacency.sum(axis=1, keepdims=True).clip(min=1)
    power = transition
    features = []
    for _ in range(16):
        features.append(power.diagonal())
        power = power @ transition
    return np.stack(features, axis=1)


def add_pcq_features(data: MolecularData) -> MolecularData:
    molecule, _ = native_graph(data)
    graph = add_gpspp_inputs(data)
    _chemical_features(molecule, graph)
    graph.gpspp_spd = graph.gpspp_spd + 1
    if graph.gpspp_spd.max() > 100:
        raise TransformError(
            "GPS++ shortest path plus one exceeds its 101-entry embedding"
        )
    adjacency = np.zeros((data.num_nodes, data.num_nodes), dtype=np.int32)
    sender, receiver = graph.gps_edge_index.cpu().numpy()
    adjacency[sender, receiver] = 1
    values, vectors = _spectral(adjacency)
    graph.gps_lap_values = data.x.new_tensor(values)
    graph.gps_lap_vectors = data.x.new_tensor(vectors)
    graph.gps_walks = data.x.new_tensor(_walk_features(adjacency))
    graph.gps_centrality = (
        torch.bincount(graph.gps_edge_index[1], minlength=data.num_nodes) + 1
    )
    return graph
