import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch, Data

from molgnn.models.schnet_2017.profiles import SCHNET_PROFILES, add_schnet_tf
from molgnn.tasks import RegressionTaskAdapter


def _data():
    graphs = []
    for numbers, positions in (
        (
            [1, 6, 7, 8, 9],
            [
                [0, 0, 0],
                [1.2, 0.4, 0.3],
                [2.0, -0.1, 0.5],
                [20.45, 0.0, 0.0],
                [21.0, 0.0, 0.0],
            ],
        ),
        ([8, 1, 1], [[1.0, 1.0, 0.1], [2.0, 0.4, 0.5], [0.4, 1.0, 0.1]]),
    ):
        graph = Data(
            pos=torch.tensor(positions, dtype=torch.float32),
            atomic_number=torch.tensor(numbers),
        )
        graph.y_mask = torch.tensor([[True]])
        graphs.append(add_schnet_tf(graph))
    return graphs


def _mapped_parameters(model, *, gradients=False):
    def tensor(parameter):
        return parameter.grad if gradients else parameter

    yield tensor(model.atom_embedding.weight)
    for block in model.interactions:
        conv = block.cfconv
        yield tensor(conv.input_projection.weight).T
        for layer in (
            conv.filter_network[0],
            conv.filter_network[2],
            conv.output_projection,
            block.atomwise,
        ):
            yield tensor(layer.weight).T
            yield tensor(layer.bias)
    for layer in (model.output_network[0], model.output_network[-1]):
        yield tensor(layer.weight).T
        yield tensor(layer.bias)
    yield tensor(model.atomref.weight)


def _snapshot(profile, work):
    torch.manual_seed(81)
    model = profile.factory(
        num_targets=1,
        **{
            **profile.parameters,
            "hidden_dim": 24,
            "num_filters": 16,
            "num_interactions": 3,
        },
    )
    assert model.rbf.num_rbf == 200
    assert torch.count_nonzero(model.output_network[-1].weight) == 0
    with torch.no_grad():
        model.output_network[-1].weight.normal_(0.0, 0.15)
    graphs = _data()
    batch = Batch.from_data_list(graphs)
    batch.pos.requires_grad_()
    labels = torch.tensor([[-1.2], [-2.1]])
    use_ref = profile.parameters["qm9_atomref"]
    if use_ref:
        labels += torch.stack(
            [model.initial_reference[row.atomic_number].sum(0) for row in graphs]
        )
    model.fit_training_statistics(
        (row, y.reshape(1, 1)) for row, y in zip(graphs, labels, strict=True)
    )
    captured = {}
    deltas = []

    def radial_hook(module, inputs, output):
        captured["radial"] = output

    def update_hook(module, inputs, output):
        captured["states"] = output
        deltas.append(output - inputs[0])

    model.rbf.register_forward_hook(radial_hook)
    for layer in model.interactions:
        layer.register_forward_hook(update_hook)
    output = model.forward_training(batch)
    captured["atoms"] = model._atom_outputs(captured["states"], batch.atomic_number)
    captured["delta"] = torch.stack(deltas)
    loss = profile.objective.fit({})(
        output, labels, batch.y_mask, RegressionTaskAdapter()
    ).loss
    initial = {
        f"w{i}": p.detach().numpy() for i, p in enumerate(_mapped_parameters(model))
    }
    loss.backward()
    assert len(list(model.parameters())) == len(initial)
    assert all(parameter.grad is not None for parameter in model.parameters())
    np.savez(
        work / f"inputs-{use_ref}.npz",
        positions=batch.pos.detach().numpy(),
        numbers=batch.atomic_number.numpy(),
        labels=labels.numpy(),
        batch=batch.batch.numpy(),
        split=batch.ptr[1:-1].numpy(),
        ref=model.initial_reference.numpy(),
        **initial,
    )
    result = {
        "loss": loss,
        "output": output.prediction,
        "edges": batch.schnet_edge_index,
        "mean": model.mean_per_atom,
        "std": model.std_per_atom,
        "g0": batch.pos.grad,
        **captured,
    }
    result.update(
        {
            f"g{i}": value
            for i, value in enumerate(_mapped_parameters(model, gradients=True), 1)
        }
    )
    return {key: value.detach().numpy() for key, value in result.items()}


def test_schnet_energy_graph_gradients_and_trainable_reference(
    legacy_source, tf_snapshot, tmp_path
):
    if not os.environ.get("MOLGNN_ASE"):
        pytest.skip("Set MOLGNN_ASE to the ASE 3.22.1 source directory")
    root = legacy_source("SchNet", SCHNET_PROFILES[1])
    results = {
        profile.parameters["qm9_atomref"]: _snapshot(profile, tmp_path)
        for profile in SCHNET_PROFILES
    }
    tf_snapshot(Path(__file__).with_name("schnet_oracle.py"), root, tmp_path)
    for variant, actual in results.items():
        with np.load(tmp_path / f"tf-{variant}.npz") as expected:
            assert set(expected.files) == set(actual)
            np.testing.assert_array_equal(actual["edges"], expected["edges"])
            for key, value in actual.items():
                np.testing.assert_allclose(
                    value, expected[key], atol=4e-6, rtol=2e-5, err_msg=key
                )
