import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rdkit import Chem
from torch_geometric.data import Batch

from molgnn.featurizer import featurize_smiles
from molgnn.models.molecular_graph_embedding_2017.profiles import MGE_PROFILES
from molgnn.tasks import BinaryClassificationTaskAdapter, RegressionTaskAdapter
from molgnn.transforms.coley_2017 import add_coley_2017_features

SMILES = ("CC(=O)O", "c1ccccc1", "[NH3+]CCO", "C#N", "C[SiH3]")


@pytest.fixture
def upstream(monkeypatch, source_module):
    directory = os.environ.get("MOLGNN_COLEY")
    if not directory:
        pytest.skip("Set MOLGNN_COLEY to the pinned conv_qsar_fast checkout")
    root = Path(directory)
    for path, digest in MGE_PROFILES[0].source_files.items():
        if path.startswith(("main/", "utils/")):
            assert hashlib.sha256((root / path).read_bytes()).hexdigest() == digest
    monkeypatch.setitem(sys.modules, "theano.gof.type", SimpleNamespace(Generic=object))
    monkeypatch.setitem(sys.modules, "keras", SimpleNamespace(backend=None))
    monkeypatch.setitem(sys.modules, "keras.backend", SimpleNamespace())
    original = source_module(root / "utils/neural_fp.py", "coley_features")
    return root, original


def _source_matrices(original):
    arrays = {}
    samples = []
    for row, smiles in enumerate(SMILES):
        matrices = original.molToGraph(
            Chem.MolFromSmiles(smiles), molecular_attributes=True
        ).dump_as_matrices()
        data = featurize_smiles(
            smiles, targets=[0.0], target_mask=[True], sample_id=row
        )
        sample = add_coley_2017_features(data)
        np.testing.assert_array_equal(sample.mge_x.numpy(), matrices[0])
        bonds = torch.zeros(len(sample.x), 8).index_add_(
            0, sample.edge_index[1], sample.mge_edge_attr
        )
        np.testing.assert_array_equal(bonds.numpy(), matrices[2])
        for key, matrix in zip(("x", "adj", "bonds"), matrices, strict=True):
            arrays[f"{key}{row}"] = matrix
        samples.append(sample)
    return Batch.from_data_list(samples), arrays


def _layers(model):
    for index, projection in enumerate(model.fingerprint_projections):
        yield projection
        if index < model.depth:
            yield model.convolutions[index].atom_linear
            yield model.convolutions[index].bond_linear
    yield model.hidden
    if model.second_hidden is not None:
        yield model.second_hidden
    yield model.predictor


def _snapshot(profile, batch, arrays, work, classification):
    model = profile.factory(
        num_targets=12 if classification else 1, **profile.parameters
    ).eval()
    with torch.no_grad():
        for conv in model.convolutions:
            conv.atom_linear.bias.uniform_(-0.1, 0.1)
    output = model.forward_training(batch)
    prediction = output.prediction
    mask = torch.ones_like(prediction, dtype=torch.bool)
    targets = torch.randn_like(prediction)
    adapter = RegressionTaskAdapter()
    tag = "reg"
    if classification:
        adapter = BinaryClassificationTaskAdapter()
        targets = (targets > 0.0).float()
        mask[::2, ::3] = False
        targets[~mask] = torch.nan
        prediction = prediction.sigmoid()
        tag = "cls"
    loss = profile.objective.fit({})(output, targets, mask, adapter).loss
    loss.backward()
    weights = {}
    gradients = []
    for layer in _layers(model):
        for param in layer.parameters():
            array = param.detach().numpy()
            weights[f"w{len(weights)}"] = array.T
            gradients.append(param.grad.numpy().T)
    np.savez(work / f"{tag}_inputs.npz", targets=targets.numpy(), **arrays, **weights)
    return tag, prediction.detach().numpy(), loss.item(), gradients


def test_dense_builder_identical_gradients(upstream, tf_snapshot, tmp_path):
    root, original = upstream
    batch, arrays = _source_matrices(original)
    torch.manual_seed(141)
    results = [
        _snapshot(profile, batch, arrays, tmp_path, index == 1)
        for index, profile in enumerate(MGE_PROFILES)
    ]
    tf_snapshot(Path(__file__).with_name("coley_oracle.py"), root, tmp_path)
    for tag, prediction, loss, gradients in results:
        with np.load(tmp_path / f"{tag}_expected.npz") as expected:
            np.testing.assert_allclose(prediction, expected["prediction"], atol=2e-6)
            np.testing.assert_allclose(loss, expected["loss"], atol=2e-6)
            for index, gradient in enumerate(gradients):
                np.testing.assert_allclose(
                    gradient, expected[f"g{index}"], atol=3e-6, rtol=1e-4
                )
