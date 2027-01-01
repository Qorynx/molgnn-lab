"""Execute pinned legacy computations without importing their training stacks.

Chemprop classes are compiled verbatim; only dependency names and Lightning's
metadata-only save_hyperparameters are supplied. AttentiveFP changes its three
CUDA FloatTensor casts to CPU, leaving its mathematical operations intact.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from abc import abstractmethod
from collections.abc import Sized
from pathlib import Path
from types import SimpleNamespace
from typing import Generic, TypeVar

import numpy as np
import pytest
import torch
from rdkit import Chem
from torch import nn


class MetadataMixin:
    def save_hyperparameters(self, **kwargs):
        self.hparams = {}


class Registration:
    def register(self, name):
        return lambda implementation: implementation


def legacy_root() -> Path:
    configured = os.environ.get("MOLGNN_LEGACY_ROOT")
    if configured is None:
        pytest.skip(
            "Set MOLGNN_LEGACY_ROOT to execute the pinned original-source oracle"
        )
    root = Path(configured)
    if not root.is_dir():
        pytest.fail(f"Missing explicitly requested legacy root: {root}")
    return root


def assert_source_hashes(root, profile):
    for relative, expected in profile.source_files.items():
        path = root / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, relative


def _classes(path: Path, names, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in names
    ]
    assert {node.name for node in selected} == set(names)
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[future, *selected], type_ignores=[])
    )
    exec(compile(module, str(path), "exec"), namespace)


def chemprop_namespace(root: Path):
    namespace = {
        "torch": torch,
        "Tensor": torch.Tensor,
        "nn": nn,
        "np": np,
        "abstractmethod": abstractmethod,
        "Generic": Generic,
        "Sized": Sized,
        "S": TypeVar("S"),
        "T": TypeVar("T"),
        "Atom": Chem.Atom,
        "Bond": Chem.Bond,
        "HybridizationType": Chem.rdchem.HybridizationType,
        "BondType": Chem.rdchem.BondType,
        "HasHParams": type("HasHParams", (), {}),
        "HyperparametersMixin": MetadataMixin,
        "Activation": SimpleNamespace(RELU="relu"),
        "get_activation_function": lambda value: nn.ReLU(),
        "DEFAULT_ATOM_FDIM": 72,
        "DEFAULT_BOND_FDIM": 14,
        "DEFAULT_HIDDEN_DIM": 300,
        "AggregationRegistry": Registration(),
    }
    for relative, names in (
        ("featurizers/base.py", ("Featurizer", "VectorFeaturizer")),
        ("featurizers/atom.py", ("MultiHotAtomFeaturizer",)),
        ("featurizers/bond.py", ("MultiHotBondFeaturizer",)),
        ("nn/message_passing/proto.py", ("MessagePassing",)),
        ("nn/message_passing/mixins.py", ("_BondMessagePassingMixin",)),
        ("nn/message_passing/base.py", ("_MessagePassingBase", "BondMessagePassing")),
        ("nn/ffn.py", ("FFN", "MLP")),
        ("nn/agg.py", ("Aggregation", "SumAggregation", "NormAggregation")),
    ):
        _classes(root / "chemprop" / relative, names, namespace)
    return namespace


def attentivefp_namespace(root: Path):
    namespace = {}
    feature_path = root / "code/AttentiveFP/Featurizer.py"
    exec(
        compile(feature_path.read_text(encoding="utf-8"), str(feature_path), "exec"),
        namespace,
    )
    layer_path = root / "code/AttentiveFP/AttentiveLayers.py"
    source = layer_path.read_text(encoding="utf-8")
    assert source.count("torch.cuda.FloatTensor") == 3
    source = source.replace("torch.cuda.FloatTensor", "torch.FloatTensor")
    exec(compile(source, str(layer_path), "exec"), namespace)
    return namespace


def attentivefp_parameter_mapping(model):
    prefixes = {
        "atom_projection": "atom_fc",
        "neighbor_projection": "neighbor_fc",
        "atom_align": "align",
        "atom_attend": "attend",
        "atom_gru": "GRUCell",
        "molecule_align": "mol_align",
        "molecule_attend": "mol_attend",
        "molecule_gru": "mol_GRUCell",
        "predictor": "output",
    }
    return {
        name: prefixes[name.split(".")[0]] + "." + name.split(".", 1)[1]
        for name in model.state_dict()
    }


def attentivefp_notebook_train(path: Path, namespace):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    source = next(
        "".join(cell["source"])
        for cell in cells
        if "def train(" in "".join(cell["source"])
    )
    function = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "train"
    )
    # Only the notebook's explicit CUDA index construction is moved to CPU.
    adapted = ast.unparse(function).replace("torch.cuda.LongTensor", "torch.LongTensor")
    exec(compile(adapted, str(path), "exec"), namespace)
    return namespace["train"]


def attentivefp_padded_inputs(graphs):
    atom_count = max(graph.num_nodes for graph in graphs) + 1
    bond_count = max(graph.num_edges for graph in graphs) + 1
    degree = max(
        1,
        max(
            int(torch.bincount(graph.edge_index[1], minlength=graph.num_nodes).max())
            for graph in graphs
        ),
    )
    atoms = torch.zeros(len(graphs), atom_count, 39)
    bonds = torch.zeros(len(graphs), bond_count, 10)
    neighbors = torch.full(
        (len(graphs), atom_count, degree), atom_count - 1, dtype=torch.long
    )
    bond_neighbors = torch.full_like(neighbors, bond_count - 1)
    mask = torch.zeros(len(graphs), atom_count)
    for index, graph in enumerate(graphs):
        atoms[index, : graph.num_nodes] = graph.attentivefp_x
        bonds[index, : graph.num_edges] = graph.attentivefp_edge_attr
        mask[index, : graph.num_nodes] = 1
        for node in range(graph.num_nodes):
            incoming = (graph.edge_index[1] == node).nonzero().flatten()
            neighbors[index, node, : len(incoming)] = graph.edge_index[0, incoming]
            bond_neighbors[index, node, : len(incoming)] = incoming
    return atoms, bonds, neighbors, bond_neighbors, mask
