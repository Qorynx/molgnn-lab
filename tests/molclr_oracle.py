"""Execute pinned MolCLR source definitions on the dense PyG CPU path."""

from __future__ import annotations

import ast
import hashlib
import math
import random
from copy import deepcopy
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.rdchem import BondType as BT
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data, Dataset
from torch_geometric.nn import (
    MessagePassing,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)
from torch_geometric.utils import add_self_loops, scatter
from torch_geometric.utils.num_nodes import maybe_num_nodes

from molgnn.models.molclr_2022.source import SOURCE_FILES

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/refactor_fidelity_20261104/remote/yuyangw__MolCLR"
ARTIFACTS = ROOT / "artifacts/molclr_migration_20261105/source"


def source_path(relative: str) -> Path:
    path = (
        ARTIFACTS if relative.startswith(("config", "ckpt/")) else SOURCE
    ) / relative
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_FILES[relative], (
        relative
    )
    return path


def source_namespace(relative: str) -> dict:
    path = source_path(relative)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Assign))
    ]
    namespace = {
        "__name__": __name__,
        "torch": torch,
        "nn": nn,
        "Parameter": nn.Parameter,
        "F": F,
        "math": math,
        "np": np,
        "random": random,
        "nx": nx,
        "deepcopy": deepcopy,
        "Chem": Chem,
        "BT": BT,
        "Data": Data,
        "Dataset": Dataset,
        "MessagePassing": MessagePassing,
        "add_self_loops": add_self_loops,
        "global_mean_pool": global_mean_pool,
        "global_add_pool": global_add_pool,
        "global_max_pool": global_max_pool,
        "scatter_add": scatter,
        "maybe_num_nodes": maybe_num_nodes,
    }
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[future, *nodes], type_ignores=[])
    )
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


def source_model(variant: str, *, pretrain: bool = False, **parameters) -> nn.Module:
    stem = "ginet" if variant == "gin" else "gcn"
    suffix = "molclr" if pretrain else "finetune"
    namespace = source_namespace(f"models/{stem}_{suffix}.py")
    return namespace["GINet" if variant == "gin" else "GCN"](**parameters)


def source_dataset(smiles, *, augmentation: str | None = None):
    filename = {
        None: "dataset_test",
        "node": "dataset",
        "subgraph": "dataset_subgraph",
        "mix": "dataset_mix",
    }
    namespace = source_namespace(f"dataset/{filename[augmentation]}.py")
    cls = namespace["MolTestDataset" if augmentation is None else "MoleculeDataset"]
    dataset = object.__new__(cls)
    dataset.smiles_data = list(smiles)
    dataset.task = "regression"
    dataset.labels = [0.0] * len(smiles)
    dataset.conversion = 1.0
    return dataset
