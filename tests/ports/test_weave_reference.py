"""Exercise the supplied wrapper with its real DeepChem layers, loss functions and WeaveFeaturizer."""

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rdkit import Chem
from release_components import definitions
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch

from molgnn.featurizer import featurize_smiles
from molgnn.models.weave_2016.features import add_deepchem_weave
from molgnn.models.weave_2016.profiles import WEAVE_PROFILES
from molgnn.tasks import BinaryClassificationTaskAdapter, RegressionTaskAdapter


@pytest.fixture
def reference():
    keys = ["MOLGNN_DEEPCHEM", "MOLGNN_DEEPCHEM_MODEL", "MOLGNN_LEGACY_ROOT"]
    if any(not os.environ.get(key) for key in keys):
        pytest.skip("Set DeepChem source directories and legacy root to compare Weave")
    library, model, legacy = (Path(os.environ[key]) for key in keys)
    wrapper = legacy / "weavemodel_pytorch.py"
    for path, digest in WEAVE_PROFILES[0].source_files.items():
        source = (library / path) if (library / path).is_file() else model / path
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    assert (
        wrapper.read_bytes()
        == (model / "deepchem/models/torch_models/weavemodel_pytorch.py").read_bytes()
    )
    mol = definitions(library / "deepchem/feat/mol_graphs.py", "WeaveMol")
    feat = definitions(
        library / "deepchem/feat/graph_features.py",
        "one_of_k_encoding one_of_k_encoding_unk get_intervals GraphConvConstants atom_features "
        "bond_features max_pair_distance_pairs pair_features find_distance WeaveFeaturizer",
        np=np,
        MolecularFeaturizer=object,
        WeaveMol=mol.WeaveMol,
    )
    deps = {
        "nn": nn,
        "torch": torch,
        "np": np,
        "F": F,
        "get_activation": lambda name: getattr(F, name),
    }
    layers = definitions(
        model / "deepchem/models/torch_models/layers.py",
        "WeaveLayer WeaveGather",
        initializers=nn.init,
        **deps,
    )
    source = definitions(
        wrapper,
        "Weave WeaveModel",
        torch_layers=layers,
        SequenceCollection=Sequence,
        TorchModel=object,
        **deps,
    )
    losses = definitions(
        library / "deepchem/models/losses.py",
        "Loss L2Loss SoftmaxCrossEntropy _make_pytorch_shapes_consistent",
        torch=torch,
    )
    outer = definitions(
        library / "deepchem/models/torch_models/torch_model.py",
        "_StandardLoss",
        torch=torch,
    )
    with torch.random.fork_rng(devices=[]):
        yield source, feat.WeaveFeaturizer(), losses, outer


def _batch(source, featurizer):
    smiles = ("CCO", "c1ccccc1", "CCCCCCCCCC", "C.CC", "[Na+]", "C[SiH3]", "N#CC=O")
    graphs = [featurizer._featurize(Chem.MolFromSmiles(value)) for value in smiles]
    original = source.WeaveModel.compute_features_on_batch(None, graphs)
    samples = [
        add_deepchem_weave(
            featurize_smiles(value, targets=[1.0], target_mask=[True], sample_id=index)
        )
        for index, value in enumerate(smiles)
    ]
    batch = Batch.from_data_list(samples)
    tensors = (
        batch.weave_atom,
        batch.weave_pair_attr,
        batch.weave_pair_index[0],
        batch.batch,
        batch.weave_pair_index.T,
    )
    for tensor, expected in zip(tensors, original, strict=True):
        np.testing.assert_array_equal(tensor.numpy(), expected)
    return original, batch


def _states(module, rows):
    def capture(layer, inputs, output):
        rows.append(output)

    return module.register_forward_hook(capture)


@pytest.mark.parametrize("classification", [False, True])
def test_inference_and_training_reachability(reference, classification):
    source, featurizer, losses, outer = reference
    inputs, batch = _batch(source, featurizer)
    literal, repaired = WEAVE_PROFILES[2:] if classification else WEAVE_PROFILES[:2]
    upstream = source.Weave(
        3, mode="classification" if classification else "regression"
    )
    activations = []
    for layer in [*upstream.layers, upstream.weave_gather]:
        _states(layer, activations)
    upstream.train()
    predictions = upstream(inputs)
    expected = predictions[0]
    labels = torch.randn(len(expected), 3)
    mask = torch.ones_like(labels, dtype=torch.bool)
    mask[1::3, 1:] = False
    if classification:
        labels = (labels > 0).float()
        source_labels = F.one_hot(labels.long(), 2).float()
        expected = expected[:, :, 1]
        criterion = losses.SoftmaxCrossEntropy()
        adapter = BinaryClassificationTaskAdapter()
    else:
        source_labels = labels
        criterion = losses.L2Loss()
        adapter = RegressionTaskAdapter()
    source_loss = outer._StandardLoss(
        SimpleNamespace(regularization_loss=None), criterion
    )([predictions[-1]], [source_labels], [mask.float()])
    source_loss.backward()
    assert upstream.dense1.weight.grad is None
    assert not upstream.layers[0].W_AA.requires_grad
    for profile in (literal, repaired):
        torch.manual_seed(22)
        model = profile.factory(num_targets=3, **profile.parameters).train()
        actual = []
        for layer in [*model.weave_modules, model.readout]:
            _states(layer, actual)
        result = model.forward_training(batch)
        for index in (0, 1):
            torch.testing.assert_close(tuple(actual[index]), tuple(activations[index]))
        torch.testing.assert_close(actual[2], activations[2])
        prediction = (
            result.prediction.sigmoid() if classification else result.prediction
        )
        torch.testing.assert_close(prediction, expected)
        target = labels.masked_fill(~mask, torch.nan)
        loss = profile.objective.fit({})(result, target, mask, adapter).loss
        torch.testing.assert_close(loss, source_loss)
        loss.backward()
        torch.testing.assert_close(
            model.predictor.weight.grad, upstream.layer_2.weight.grad
        )
        torch.testing.assert_close(
            model.hidden[0][0].weight.grad, upstream.layers2[0].weight.grad
        )
        if profile is literal:
            assert model.projection.weight.grad is None
            assert model.weave_modules[0].atom_to_atom.weight.grad is None
            assert profile.comparison_exclusions
        else:
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    assert (
                        parameter.grad is not None and parameter.grad.isfinite().all()
                    ), name
            first = model.weave_modules[0]
            for layer in (
                first.atom_to_atom,
                first.pair_to_atom,
                first.atom_to_pair,
                first.pair_to_pair,
            ):
                assert layer.weight.grad.abs().sum() > 0
            before = first.atom_to_pair.weight.detach().clone()
            torch.optim.Adam(model.parameters(), lr=0.001).step()
            assert not torch.equal(before, first.atom_to_pair.weight)
