"""Run hash-verified author code without its unrelated training dependencies."""

from __future__ import annotations

import argparse
import ast
import hashlib
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import stats
from torch import nn
from torch.optim.lr_scheduler import _LRScheduler

from molgnn.models.mvgnn_2020.source import SOURCE_FILES

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/refactor_fidelity_20261104/remote/uta-smile__CD-MVGNN"
SCRIPTS = ROOT / "artifacts/mvgnn_migration_20261105/source"


def source_path(relative: str) -> Path:
    path = (
        SCRIPTS / Path(relative).name
        if relative.startswith("scripts/")
        else SOURCE / relative
    )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SOURCE_FILES[relative], (
        relative
    )
    return path


def execute_nodes(relative: str, names: tuple[str, ...], namespace: dict) -> None:
    path = source_path(relative)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = []
    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
        ) or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in names for t in node.targets)
        ):
            nodes.append(node)
    assert len(nodes) == len(names)
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[future, *nodes], type_ignores=[])
    )
    exec(compile(module, str(path), "exec"), namespace)


def source_namespace() -> dict:
    for path in SOURCE_FILES:
        source_path(path)
    namespace = {
        "torch": torch,
        "nn": nn,
        "np": np,
        "Chem": Chem,
        "_LRScheduler": _LRScheduler,
        "ArgumentParser": argparse.ArgumentParser,
        "logging": logging,
        "get_available_features_generators": lambda: ("rdkit_2d_normalized",),
    }
    for relative, names in (
        (
            "dglt/data/featurization/mol2graph.py",
            (
                "MAX_ATOMIC_NUM",
                "ATOM_FEATURES",
                "ATOM_FDIM",
                "BOND_FDIM",
                "onek_encoding_unk",
                "get_atom_fdim",
                "get_bond_fdim",
                "MolGraph",
                "BatchMolGraph",
            ),
        ),
        (
            "dglt/models/nn_utils.py",
            (
                "index_select_ND",
                "concat_input_features",
                "get_activation_function",
                "initialize_weights",
                "NoamLR",
            ),
        ),
        ("dglt/models/layers.py", ("MPNPlusEncoder", "Readout", "Attention")),
        ("dglt/models/modules.py", ("DualMPNPlus",)),
        ("dglt/models/zoo/mpnn.py", ("DualMPNNPlus",)),
        ("dglt/utils.py", ("build_optimizer", "build_lr_scheduler")),
        ("dglt/parsing.py", ("add_train_args",)),
    ):
        execute_nodes(relative, names, namespace)
    return namespace


def source_args(
    namespace: dict, script: str | None, classification: bool = False
) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    namespace["add_train_args"](parser)
    # Paths in the released templates contain unquoted placeholders with spaces.
    tokens = [
        "--data_path",
        "unused.csv",
        "--dataset_type",
        "classification" if classification else "regression",
    ]
    if script:
        import re

        text = source_path(f"scripts/{script}.sh").read_text()
        for flag, value in re.findall(r"--([a-z_]+)(?:[ \t]+([^-\s][^\s]*))?", text):
            if flag in {"data_path", "features_path", "save_dir"}:
                continue
            tokens.append(f"--{flag}")
            if value and value != "\\":
                tokens.append(value)
    args = parser.parse_args(tokens)
    args.ffn_hidden_size = args.ffn_hidden_size or args.hidden_size
    args.coord = False
    args.cuda = False
    args.use_input_features = bool(script)
    args.features_dim = 200 if script else 0
    args.output_size = 3
    return args


def reference_model(namespace: dict, args: argparse.Namespace) -> nn.Module:
    model = namespace["DualMPNNPlus"](args)
    namespace["initialize_weights"](model)
    namespace["initialize_weights"](model.ffn)
    return model


def descriptor_reference():
    namespace = {"inf": math.inf, "logging": logging}
    execute_nodes(
        "third_party/descriptastorus/descriptors/dists.py", ("dists",), namespace
    )
    execute_nodes(
        "third_party/descriptastorus/descriptors/rdDescriptors.py",
        ("RDKIT_PROPS", "applyFunc"),
        namespace,
    )
    namespace["FUNCS"] = dict(Descriptors.descList)
    source_descriptors = SimpleNamespace(
        FUNCS=namespace["FUNCS"], applyFunc=namespace["applyFunc"]
    )
    # scipy renamed gilbrat to gibrat; the distribution itself is unchanged.
    distributions = SimpleNamespace(
        **{name: getattr(stats, name) for name in dir(stats)}, gilbrat=stats.gibrat
    )
    cdf_namespace = {
        "np": np,
        "st": distributions,
        "dists": SimpleNamespace(dists=namespace["dists"]),
        "rdDescriptors": source_descriptors,
        "logging": logging,
    }
    path = source_path(
        "third_party/descriptastorus/descriptors/rdNormalizedDescriptors.py"
    )
    tree = ast.parse(path.read_text())
    nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.For, ast.FunctionDef))
    ]
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"),
        cdf_namespace,
    )
    return (
        namespace["dists"],
        namespace["RDKIT_PROPS"]["1.0.0"],
        cdf_namespace["applyNormalizedFunc"],
    )
