"""2D Transformer-M features with one-based bond types and hop distances."""

import torch

from ..data import MolecularData, sample_id_of
from ..featurizer import ATOM_FEATURE_BLOCKS
from ..models.transformer_m_2023.constants import BOND_TYPE_COUNT, UNREACHABLE_SPD
from .base import ordered_pairs, paired_bonds
from .graphormer import categorical_features, shortest_path_records


def add_transformer_m_inputs(data: MolecularData) -> MolecularData:
    x, edge_index, edge_attr, _ = paired_bonds(data)
    sample = sample_id_of(data)
    node_count = x.size(0)
    bond_types = categorical_features(
        edge_attr, (("bond_type", BOND_TYPE_COUNT),), sample, "bond type"
    ).squeeze(1)
    distances, pairs, steps, edges = shortest_path_records(
        edge_index, node_count, sort_neighbors=False
    )
    spatial_pos = (distances + 1).clamp_max(UNREACHABLE_SPD - 1)

    graph = data.clone()
    graph.transformer_m_x = categorical_features(x, ATOM_FEATURE_BLOCKS, sample, "atom")
    graph.transformer_m_in_degree = torch.bincount(edge_index[1], minlength=node_count)
    graph.transformer_m_out_degree = torch.bincount(edge_index[0], minlength=node_count)
    graph.transformer_m_pair_index = ordered_pairs(node_count, x.device)
    graph.transformer_m_spatial_pos = spatial_pos.masked_fill(
        distances < 0, UNREACHABLE_SPD
    )
    graph.transformer_m_path_index = pairs
    graph.transformer_m_path_step = steps
    graph.transformer_m_path_type = bond_types[edges] + 1
    return graph


__all__ = ["add_transformer_m_inputs"]
