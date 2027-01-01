"""CD-MVGNN binding of its shared source-native 151/165 graph contract."""

from functools import partial

from ..chemprop_151 import ATOM_DIM, BOND_DIM, PaddedGraph, atom_features
from ..chemprop_151 import add_features as _add_features
from ..chemprop_151 import padded_graph as _padded_graph

add_mvgnn_features = partial(_add_features, namespace="mvgnn")
padded_graph = partial(_padded_graph, namespace="mvgnn")

__all__ = [
    "ATOM_DIM",
    "BOND_DIM",
    "PaddedGraph",
    "add_mvgnn_features",
    "atom_features",
    "padded_graph",
]
