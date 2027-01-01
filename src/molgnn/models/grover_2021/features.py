"""GROVER binding of its source-native 151/165 graph and descriptor contract."""

from functools import partial

from ..chemprop_151 import ATOM_DIM, BOND_DIM, PaddedGraph
from ..chemprop_151 import add_features as _add_features
from ..chemprop_151 import padded_graph as _padded_graph

add_grover_features = partial(_add_features, namespace="grover")
padded_graph = partial(_padded_graph, namespace="grover")

__all__ = ["ATOM_DIM", "BOND_DIM", "PaddedGraph", "add_grover_features", "padded_graph"]
