"""Pinned author definitions; the scalar NumPy compatibility adapter is explicit."""

import argparse
import ast
import hashlib
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from rdkit import Chem
from scipy import stats
from torch import nn
from torch.nn import functional as F
from torch.optim.lr_scheduler import _LRScheduler

from molgnn.models.grover_2021.source import SOURCE_FILES

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    Path(os.environ.get("MOLGNN_LEGACY_ROOT", r"E:\VsCodeProject\legacy code"))
    / "grover"
)
CHECKPOINT = ROOT / "artifacts/grover_migration_20261105/source/grover_base.pt"


def source_path(name):
    path = SOURCE / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_FILES[name]
    return path


def _execute(name, namespace, selected=None):
    path = source_path(name)
    nodes = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if (
            isinstance(node, (ast.ClassDef, ast.FunctionDef))
            and (selected is None or node.name in selected)
            or isinstance(node, ast.Assign)
            and selected is None
        ):
            nodes.append(node)
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    tree = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    exec(compile(tree, str(path), "exec"), namespace)


def _scalar_truncnorm(*args, **kwargs):
    distribution = stats.truncnorm(*args, **kwargs)
    return SimpleNamespace(rvs=lambda size: distribution.rvs(size).item())


def source_namespace(*, scalar_numpy_compat=True):
    namespace = {
        "torch": torch,
        "nn": nn,
        "F": F,
        "LayerNorm": nn.LayerNorm,
        "numpy": np,
        "np": np,
        "math": math,
        "Chem": Chem,
        "Namespace": argparse.Namespace,
        "ArgumentParser": argparse.ArgumentParser,
        "_LRScheduler": _LRScheduler,
        "stats": SimpleNamespace(truncnorm=_scalar_truncnorm)
        if scalar_numpy_compat
        else stats,
        "get_available_features_generators": lambda: ("rdkit_2d_normalized",),
    }
    for name in (
        "grover/data/molgraph.py",
        "grover/util/nn_utils.py",
        "grover/model/layers.py",
        "grover/model/models.py",
        "grover/util/scheduler.py",
    ):
        _execute(name, namespace)
    _execute(
        "grover/util/utils.py",
        namespace,
        {
            "get_model_args",
            "build_model",
            "get_ffn_layer_id",
            "build_optimizer",
            "build_lr_scheduler",
        },
    )
    _execute(
        "grover/util/parsing.py", namespace, {"add_common_args", "add_finetune_args"}
    )
    return namespace


def source_args(**overrides):
    return argparse.Namespace(
        **{
            "hidden_size": 16,
            "depth": 6,
            "num_attn_head": 4,
            "num_mt_block": 1,
            "dropout": 0.0,
            "activation": "PReLU",
            "bias": False,
            "dense": False,
            "undirected": False,
            "ffn_hidden_size": 12,
            "ffn_num_layers": 2,
            "self_attention": False,
            "attn_hidden": 4,
            "attn_out": 3,
            "features_dim": 0,
            "features_only": False,
            "features_size": 0,
            "dataset_type": "classification",
            "output_size": 2,
            "num_tasks": 2,
            "cuda": False,
            "backbone": "gtrans",
            "embedding_output_type": "both",
            "parser_name": "finetune",
            "bond_drop_rate": 0,
            "dist_coff": 0.1,
            "fine_tune_coff": 1,
            "init_lr": 1.5e-4,
            "max_lr": 1e-3,
            "final_lr": 1e-4,
            "weight_decay": 1e-7,
            "warmup_epochs": 2,
            "epochs": 10,
            "train_data_size": 100,
            "batch_size": 32,
            **overrides,
        }
    )


def source_graph(namespace, smiles):
    args = source_args()
    graphs = [namespace["MolGraph"](value, args) for value in smiles]
    return namespace["BatchMolGraph"](graphs, args).get_components()
