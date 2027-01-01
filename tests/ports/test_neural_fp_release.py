import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from molgnn.featurizer import featurize_smiles
from molgnn.models.neural_fingerprint_2015.profiles import NEURAL_FP_PROFILE
from molgnn.tasks import RegressionTaskAdapter
from molgnn.transforms.neural_fingerprint import add_neural_fingerprint_inputs


def _modules(legacy_source, source_module, monkeypatch, tmp_path):
    isolated = os.environ.get("MOLGNN_AUTOGRAD")
    if not isolated:
        pytest.skip("Point MOLGNN_AUTOGRAD to the autograd 1.8 distribution")
    monkeypatch.syspath_prepend(str(Path(isolated).resolve()))
    from lib2to3.refactor import RefactoringTool

    source = (
        legacy_source("neural-fingerprint", NEURAL_FP_PROFILE) / "neuralfingerprint"
    )
    refactor = RefactoringTool(
        ["lib2to3.fixes.fix_" + fix for fix in ("print", "map", "xrange", "dict")]
    )
    modules = {}
    for name in (
        "util",
        "features",
        "mol_graph",
        "rdkit_utils",
        "build_vanilla_net",
        "build_convnet",
        "optimizers",
    ):
        path = source / (name + ".py")
        code = str(
            refactor.refactor_string(path.read_text(encoding="utf-8") + "\n", name)
        )
        code = code.replace("autograd.scipy.misc", "autograd.scipy.special")
        converted = tmp_path / path.name
        converted.write_text(code, encoding="utf-8")
        modules[name] = source_module(converted, name)
    return modules


def _batch(smiles):
    return Batch.from_data_list(
        [
            add_neural_fingerprint_inputs(
                featurize_smiles(
                    text, targets=[0.0], target_mask=[True], sample_id=index
                )
            )
            for index, text in enumerate(smiles)
        ]
    )


def _flat_parameters(model, *, gradients=False):
    def value(parameter):
        return parameter.grad if gradients else parameter

    weights = []
    for layer in model.out_linears:
        weights.extend([value(layer.weight).T, value(layer.bias)])
    for layer in model.convs:
        weights.extend([value(layer.bias), value(layer.self_linear.weight).T])
        weights.extend(value(proj.weight).T for proj in layer.degree_linears)
    for layer in (model.predictor_fc1, model.predictor_fc2):
        weights.extend([value(layer.weight).T, value(layer.bias)])
    return weights


def _vector(model):
    return (
        torch.cat([value.flatten() for value in _flat_parameters(model)])
        .detach()
        .numpy()
    )


def test_delaney_against_autograd(legacy_source, source_module, monkeypatch, tmp_path):
    modules = _modules(legacy_source, source_module, monkeypatch, tmp_path)
    import autograd

    source = modules["build_convnet"]
    smiles = (
        "CCO",
        "N#CC",
        "COC",
        "CC(=O)O",
        "C(F)(F)(F)F",
        "c1ccccc1",
        "P(F)(F)(F)(F)F",
    )
    batch = _batch(smiles)
    batch.neural_fp_x = batch.neural_fp_x.double()
    batch.neural_fp_edge_attr = batch.neural_fp_edge_attr.double()
    model = NEURAL_FP_PROFILE.factory(1).double()
    conv_config = {"num_hidden_features": [20] * 4, "fp_length": 50, "normalize": True}
    head = {
        "layer_sizes": [50, 100],
        "normalize": True,
        "L2_reg": math.exp(-2),
        "nll_func": modules["util"].rmse,
    }
    loss, predict, parser = source.build_conv_deep_net(conv_config, head, math.exp(-2))
    original = np.random.RandomState(5).randn(len(parser)) * math.exp(-4)
    params = _flat_parameters(model)
    assert len(original) == sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        for part, value in zip(
            torch.from_numpy(original).split([p.numel() for p in params]),
            params,
            strict=True,
        ):
            value.copy_(part.reshape(value.shape))
    conv, _, activations = source.build_convnet_fingerprint_fun(
        **conv_config, return_atom_activations=True
    )
    weights = parser.get(original, "fingerprint weights")
    contributions, arrays = activations(weights, smiles)
    permutation = np.concatenate(arrays["atom_list"])
    np.testing.assert_array_equal(
        batch.neural_fp_x.numpy(), arrays["atom_features"][permutation]
    )
    assert len(contributions) == 5
    np.testing.assert_allclose(
        model.fingerprint(batch).detach().numpy(), conv(weights, smiles), atol=1e-12
    )
    output = model.forward_training(batch)
    np.testing.assert_allclose(
        output.prediction.detach().numpy().ravel(),
        predict(original, smiles),
        atol=1e-12,
    )
    truth = torch.linspace(-2.0, 1.0, len(smiles), dtype=torch.float64).reshape(-1, 1)
    objective = NEURAL_FP_PROFILE.objective.fit({})
    actual = objective(
        output, truth, torch.ones_like(truth, dtype=torch.bool), RegressionTaskAdapter()
    ).loss
    targets = truth.numpy().ravel()
    assert actual.item() == pytest.approx(loss(original, smiles, targets), abs=1e-12)
    expected_gradient = autograd.grad(loss)(original, smiles, targets)
    actual.backward()
    for param in model.parameters():
        assert param.grad is not None and param.grad.isfinite().all()
    grads = [grad.reshape(-1) for grad in _flat_parameters(model, gradients=True)]
    np.testing.assert_allclose(torch.cat(grads).numpy(), expected_gradient, atol=1e-11)
    modules["optimizers"].adam(
        lambda weights, i: expected_gradient,
        original,
        num_iters=1,
        step_size=math.exp(-6),
    )
    torch.optim.Adam(model.parameters(), lr=math.exp(-6)).step()
    np.testing.assert_allclose(_vector(model), original, atol=1e-10)


def test_batch_dependence_and_supported_degree():
    torch.manual_seed(119)
    model = NEURAL_FP_PROFILE.factory(1).eval()
    assert NEURAL_FP_PROFILE.batch_dependent
    singleton = model(_batch(["CCO"]))
    torch.testing.assert_close(singleton, model(_batch(["C"])))
    assert not torch.allclose(singleton, model(_batch(["CCO", "c1ccccc1"]))[:1])
    with pytest.raises(ValueError, match="degree"):
        model(_batch(["FS(F)(F)(F)(F)F"]))
