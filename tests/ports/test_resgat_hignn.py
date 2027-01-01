"""Compare source graph tensors and mapped weights with both native encoders."""

import importlib
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rdkit import Chem
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from molgnn.featurizer import featurize_smiles
from molgnn.methods import fit_method_objective, select_method_profile
from molgnn.models.hignn_2023.features import add_hignn_features
from molgnn.models.hignn_2023.profiles import HIGNN_PROFILES
from molgnn.models.registration import register_builtin_models
from molgnn.models.resgat_2024.profiles import RESGAT_PROFILE, add_resgat_features
from molgnn.registry import BuildContext, build_model, get_model_spec
from molgnn.tasks import BinaryClassificationTaskAdapter, RegressionTaskAdapter


def _sample(smiles):
    return featurize_smiles(
        smiles, targets=[1.0, 0.0], target_mask=[True, True], sample_id=0
    )


def _model(name, profile):
    register_builtin_models()
    spec = select_method_profile(get_model_spec(name), profile.name)
    model = build_model(spec, {}, BuildContext(153, 14, 2))
    support = {
        "one": {"negative_train_labels": 3, "positive_train_labels": 1},
        "two": {"negative_train_labels": 2, "positive_train_labels": 5},
    }
    return model, fit_method_objective(spec, support)


def test_atom_width_and_native_batch_offsets():
    smiles = ["F[C@H](Br)I", "CCOc1ccccc1", "[Na+]"]
    for kind, width, transform in (
        ("resgat", 41, add_resgat_features),
        ("hignn", 46, add_hignn_features),
    ):
        samples = [transform(_sample(value)) for value in smiles]
        batch = Batch.from_data_list(samples)
        assert getattr(batch, kind + "_x").size(1) == width
        assert getattr(samples[2], kind + "_edge_attr").shape == (0, 10)
        source, target = getattr(batch, kind + "_edge_index")
        assert torch.equal(batch.batch[source], batch.batch[target])
        assert set(batch.batch[source].tolist()) == {0, 1}
        assert samples[0].x.shape[1] != width
    assert samples[0].hignn_x[1, 37:40].sum() == 2
    assert add_resgat_features(_sample(smiles[0])).resgat_x[1, -3:].sum() == 2


def _resgat_reference(regression, monkeypatch):
    source = importlib.import_module("models.graph_residual_nw")
    random_state = random.getstate()
    numpy_state = np.random.get_state()
    monkeypatch.setenv("PYTHONHASHSEED", "1234")
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    try:
        return source.ResGAT(
            41, 10, 128, [3, 2, 2, 1], 2, [64, 128, 64, 64], regression
        )
    finally:
        random.setstate(random_state)
        np.random.set_state(numpy_state)


def _resgat_names(key):
    return (
        key.replace("backbone.conv1.", "input_conv.")
        .replace("backbone.blocks.", "block_sets.")
        .replace("backbone.ds.", "shortcut_gats.")
        .replace("task1_fc1_c0.", "task_heads.0.")
        .replace("task2_fc1_c0.", "task_heads.1.")
        .replace("fc_g1.", "fc1.")
        .replace("fc_g2.", "fc2.")
    )


def _compare_gradients(model, mapped, source_loss, local_loss):
    torch.testing.assert_close(local_loss, source_loss)
    local_loss.backward()
    source_loss.backward()
    for name, value in model.named_parameters():
        reference = mapped[name].grad
        if name.endswith(("node_projection.weight", "edge_projection.weight")):
            reference = reference.T
        torch.testing.assert_close(value.grad, reference, atol=3.0e-6, rtol=1.0e-4)


@pytest.mark.parametrize("regression", [False, True])
def test_resgat_author_head_shortcut_features_and_loss(
    regression, legacy_source, monkeypatch
):
    legacy_source("2023-ResGAT-main", RESGAT_PROFILE)
    utils = importlib.import_module("data.utils")
    with pytest.raises(ValueError):
        utils.atom_attr(Chem.MolFromSmiles("F[C@H](Br)I"))
    values = ["CCOc1ccccc1", "F/C=C/F", "N#CCC(=O)O"]
    source_batch = Batch.from_data_list(
        [utils.mol2graph(Chem.MolFromSmiles(value)) for value in values]
    )
    batch = Batch.from_data_list(
        [add_resgat_features(_sample(value)) for value in values]
    )
    for key in ("x", "edge_index", "edge_attr"):
        torch.testing.assert_close(
            getattr(batch, "resgat_" + key), getattr(source_batch, key)
        )
    model, objective = _model("resgat", RESGAT_PROFILE)
    source = _resgat_reference(regression, monkeypatch)
    mapped = {_resgat_names(key): value for key, value in source.named_parameters()}
    model.load_state_dict(mapped, strict=True)
    assert model.shortcut_gats[0].negative_slope == 0.01
    expected = source(source_batch)
    result = model.forward_training(batch)
    actual = result.prediction if regression else result.prediction.sigmoid()
    torch.testing.assert_close(actual, torch.stack(expected, 1))
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, float("nan")]])
    mask = targets.isfinite()
    if regression:
        error = torch.stack(expected, 1)[mask] - targets[mask]
        loss = (error.square().mean() + 1e-6).sqrt()
        adapter = RegressionTaskAdapter()
    else:
        author = importlib.import_module("train_func_multitask")
        loss = author.get_loss_task(torch.nn.BCELoss(), 2, expected, targets, "cpu")
        adapter = BinaryClassificationTaskAdapter()
    calculated = objective(result, targets, mask, adapter)
    _compare_gradients(model, mapped, loss, calculated.loss)


def _hignn_key(key):
    names = {
        "lin_a": "atom_projection",
        "lin_b": "bond_projection",
        "lin_gate": "gate",
        "atom_convs": "convolutions",
        "weight_node": "node_projection.weight",
        "weight_edge": "edge_projection.weight",
        "linear": "block",
        "feature_att": "feature_attention",
        "cross_att": "fragment_to_molecule",
        "out": "predictor",
    }
    return ".".join(names.get(name, name) for name in key.split("."))


def _hignn_source_batch(dataset, values):
    sources = []
    fragments = 0
    for value in values:
        molecule = Chem.MolFromSmiles(value)
        nodes = dataset.atom_attr(molecule)
        edges, attributes = dataset.bond_attr(molecule)
        frag_edges, frag_attr, cluster = dataset.bond_break(molecule)
        indices = torch.as_tensor(cluster, dtype=torch.long)
        sources.append(
            dataset.Data(
                x=torch.tensor(nodes, dtype=torch.float32),
                edge_index=torch.tensor(edges, dtype=torch.long).T,
                edge_attr=torch.tensor(attributes, dtype=torch.float32),
                fra_edge_index=torch.tensor(frag_edges, dtype=torch.long).T,
                fra_edge_attr=torch.tensor(frag_attr, dtype=torch.float32),
                cluster_ids=indices + fragments,
            )
        )
        fragments += int(indices.max()) + 1
    batch = Batch.from_data_list(sources)
    batch.cluster_index = batch.cluster_ids
    return batch


@pytest.mark.parametrize("classification", [False, True])
def test_hignn_graph_attention_logits_loss_and_gradients(
    classification, legacy_source, monkeypatch
):
    profile = HIGNN_PROFILES[int(classification)]
    root = legacy_source("hignn-main", profile)
    monkeypatch.syspath_prepend(str(root / "source"))
    monkeypatch.setitem(sys.modules, "torch_scatter", SimpleNamespace(scatter=scatter))
    monkeypatch.setitem(sys.modules, "utils", SimpleNamespace(get_task_names=None))
    dataset = importlib.import_module("dataset")
    source_module = importlib.import_module("model")
    values = ["CCOc1ccc(C(=O)O)cc1", "F[C@H](Br)I", "NC(=O)CNC(=O)OC"]
    batch = Batch.from_data_list(
        [add_hignn_features(_sample(value)) for value in values]
    )
    source_batch = _hignn_source_batch(dataset, values)
    for field in ("x", "edge_index", "edge_attr"):
        torch.testing.assert_close(
            getattr(batch, "hignn_" + field), getattr(source_batch, field)
        )
    torch.testing.assert_close(batch.brics_edge_attr, source_batch.fra_edge_attr)
    torch.testing.assert_close(batch.brics_edge_index, source_batch.fra_edge_index)
    torch.testing.assert_close(batch.atom_to_fragment, source_batch.cluster_index)
    model, objective = _model("hignn", profile)
    source = source_module.HiGNN(
        46, 64, 4 if classification else 2, 10, 3, 2, 0.2, f_att=True
    )
    mapped = {_hignn_key(key): value for key, value in source.named_parameters()}
    model.load_state_dict(
        {
            key: value.T
            if key.endswith(("node_projection.weight", "edge_projection.weight"))
            else value
            for key, value in mapped.items()
        },
        strict=True,
    )
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, float("nan")]])
    mask = targets.isfinite()
    torch.manual_seed(23)
    expected = source(source_batch)
    torch.manual_seed(23)
    actual = model.forward_training(batch)
    if classification:
        torch.testing.assert_close(
            actual.components["class_logits"].flatten(1), expected
        )
        torch.testing.assert_close(
            actual.prediction.sigmoid(), expected.view(3, 2, 2).softmax(-1)[:, :, 1]
        )
        loss = F.cross_entropy(
            expected[:, :2], targets[:, 0].long(), weight=torch.tensor([4 / 3, 4.0])
        )
        loss += F.cross_entropy(
            expected[:2, 2:], targets[:2, 1].long(), weight=torch.tensor([7 / 2, 7 / 5])
        )
        adapter = BinaryClassificationTaskAdapter()
    else:
        torch.testing.assert_close(actual.prediction, expected)
        loss = F.mse_loss(expected[:, 0], targets[:, 0]) + F.mse_loss(
            expected[:2, 1], targets[:2, 1]
        )
        adapter = RegressionTaskAdapter()
    result = objective(actual, targets, mask, adapter)
    _compare_gradients(model, mapped, loss, result.loss)
