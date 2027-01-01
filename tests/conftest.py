"""Import local source snapshots only after validating the profile's pins."""

import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest


@pytest.fixture
def ogb_131(tmp_path, monkeypatch, source_module):
    wheel = os.environ.get("MOLGNN_OGB_131_WHEEL")
    if not wheel:
        pytest.skip("Supply the pinned OGB 1.3.1 wheel via MOLGNN_OGB_131_WHEEL")
    assert hashlib.sha256(Path(wheel).read_bytes()).hexdigest() == (
        "e830eaac716929520e6cbe49cabcf2708d4424c342abfc679532b7cba1d2e7f0"
    )
    with ZipFile(wheel) as archive:
        for name in ("ogb/utils/features.py", "ogb/graphproppred/mol_encoder.py"):
            archive.extract(name, tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    features = source_module(tmp_path / "ogb/utils/features.py", "ogb.utils.features")
    source_module(
        tmp_path / "ogb/graphproppred/mol_encoder.py", "ogb.graphproppred.mol_encoder"
    )
    return features


@pytest.fixture(scope="module")
def tf_snapshot():
    def run(script, root, work):
        isolated = os.environ.get("MOLGNN_TF215")
        if not isolated:
            pytest.skip(
                "Set MOLGNN_TF215 to an isolated TensorFlow 2.15 package directory"
            )
        subprocess.run(
            [sys.executable, str(script), str(root), str(work)],
            env={
                **os.environ,
                "PYTHONPATH": str(Path(isolated).resolve()),
                "TF_ENABLE_ONEDNN_OPTS": "0",
                "TF_NUM_INTRAOP_THREADS": "1",
                "TF_NUM_INTEROP_THREADS": "1",
            },
            check=True,
            timeout=300,
        )

    return run


@pytest.fixture
def dgl_reference(monkeypatch):
    isolated = os.environ.get("MOLGNN_DGL_112")
    if not isolated:
        pytest.skip("Set MOLGNN_DGL_112 to the DGL 1.1.2 CPU package directory")
    monkeypatch.syspath_prepend(str(Path(isolated).resolve()))
    monkeypatch.setenv("DGLBACKEND", "pytorch")
    import dgl

    assert dgl.__version__ == "1.1.2"
    return dgl


@pytest.fixture
def source_module(monkeypatch):
    """Load a verified source file under a test-local module name."""

    def load(path, name="legacy_module"):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    return load


@pytest.fixture
def pyg_extensions(monkeypatch):
    import torch
    import torch_geometric.typing

    directory = os.environ.get("MOLGNN_PYG212")
    if not directory:
        pytest.skip(
            "Set MOLGNN_PYG212 to the PyG CPU extensions directory matching PyTorch"
        )
    monkeypatch.syspath_prepend(directory)
    import pyg_lib
    import torch_scatter
    import torch_sparse

    assert hasattr(pyg_lib, "ops") and hasattr(torch.ops.pyg, "radius")
    monkeypatch.setattr(torch_geometric.typing, "WITH_RADIUS", True)
    return torch_scatter, torch_sparse


@pytest.fixture
def scatter_compat(monkeypatch):
    from types import SimpleNamespace

    from torch_geometric.utils import scatter

    def scatter_add(src, index, dim=-1, out=None, dim_size=None):
        assert out is None
        return scatter(src, index, dim=dim, dim_size=dim_size, reduce="sum")

    monkeypatch.setitem(
        sys.modules, "torch_scatter", SimpleNamespace(scatter_add=scatter_add)
    )


@pytest.fixture
def legacy_source(monkeypatch):
    import torch

    initial_modules = set(sys.modules)
    roots = []

    def load(folder, profile):
        parent = os.environ.get("MOLGNN_LEGACY_ROOT")
        if not parent:
            pytest.skip("Set MOLGNN_LEGACY_ROOT to run against pinned legacy snapshots")
        root = Path(parent) / folder
        for file, digest in profile.source_files.items():
            assert hashlib.sha256((root / file).read_bytes()).hexdigest() == digest, (
                file
            )
        monkeypatch.syspath_prepend(str(root))
        roots.append(root)
        return root

    with torch.random.fork_rng(devices=[]):
        yield load
    for key in set(sys.modules) - initial_modules:
        name = getattr(sys.modules.get(key), "__file__", None)
        if name and any(Path(name).is_relative_to(root) for root in roots):
            sys.modules.pop(key)
