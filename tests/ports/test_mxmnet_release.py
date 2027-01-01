"""Execute the MXMNet release with sparse row/radius equivalents on small CPU graphs."""

import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from molgnn.data import MolecularData
from molgnn.models.mxmnet_2020.profiles import MXMNET_PROFILES
from molgnn.recipes import _fractional_exponential
from molgnn.transforms.mxmnet import add_mxmnet_inputs


class SparseRows:
    def __init__(self, *, row, col, value, sparse_sizes):
        self.matrix = torch.full(sparse_sizes, -1, dtype=torch.long)
        self.matrix[row, col] = value

    def __getitem__(self, indices):
        dense = self.matrix[indices]
        row, col = (dense >= 0).nonzero().T
        return SimpleNamespace(
            storage=SimpleNamespace(
                row=lambda: row, col=lambda: col, value=lambda: dense[row, col]
            ),
            set_value=lambda _: dense >= 0,
        )


def _radius(first, second, cutoff, first_batch, second_batch, max_num_neighbors):
    assert max_num_neighbors == 500
    inside = torch.cdist(second, first) < cutoff
    return (inside & (second_batch[:, None] == first_batch[None, :])).nonzero().T


def _source(source_module, root, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "torch_sparse",
        SimpleNamespace(SparseTensor=SparseRows, coalesce=None),
    )
    monkeypatch.setitem(sys.modules, "torch_scatter", SimpleNamespace(scatter=scatter))
    source_module(root / "utils.py", "utils")
    source_module(root / "layers.py", "layers")
    implementation = source_module(root / "model.py")
    monkeypatch.setattr(implementation, "radius", _radius)
    return implementation.MXMNet(
        implementation.Config(dim=16, n_layer=2, cutoff=5),
        num_spherical=3,
        num_radial=4,
    )


def _transfer(local, source):
    with torch.no_grad():
        local.atom_embedding.weight.copy_(source.embeddings)
        local.local_radial_basis.frequencies.copy_(source.rbf_l.freq)
        local.global_radial_basis.frequencies.copy_(source.rbf_g.freq)
    mlps = (
        (local.global_radial_projection, source.rbf_g_mlp),
        (local.local_radial_projection, source.rbf_l_mlp),
        (local.two_hop_spherical_projection, source.sbf_1_mlp),
        (local.one_hop_spherical_projection, source.sbf_2_mlp),
    )
    for target, original in mlps:
        _copy_linear(target, original)
    global_names = {
        "cross_layer": "h_mlp",
        "residual1": "res1",
        "residual2": "res2",
        "residual3": "res3",
        "update": "mlp",
    }
    local_names = {
        **global_names,
        "edge_incoming": "mlp_kj",
        "edge_target1": "mlp_ji_1",
        "edge_target2": "mlp_ji_2",
        "edge_sibling": "mlp_jj",
        "spherical1": "mlp_sbf1",
        "spherical2": "mlp_sbf2",
        "radial1": "lin_rbf1",
        "radial2": "lin_rbf2",
        "radial_output": "lin_rbf_out",
        "output_mlp": "y_mlp",
        "output_linear": "y_W",
    }
    global_names.update(edge_mlp="x_edge_mlp", radial_linear="linear")
    for family, names in (
        ("global_layers", global_names),
        ("local_layers", local_names),
    ):
        for target, original in zip(
            getattr(local, family), getattr(source, family), strict=True
        ):
            for target_name, legacy_name in names.items():
                _copy_linear(
                    getattr(target, target_name), getattr(original, legacy_name)
                )


def _copy_linear(target, original):
    def linear(module):
        return [
            child for child in module.modules() if isinstance(child, torch.nn.Linear)
        ]

    for actual, reference in zip(linear(target), linear(original), strict=True):
        actual.load_state_dict(reference.state_dict())


def _sample():
    return MolecularData(
        x=torch.tensor([1, 3, 2, 0]),
        atomic_number=torch.tensor([6, 8, 7, 1]),
        edge_index=torch.tensor([[0, 0, 1, 1, 2, 3], [1, 2, 0, 3, 0, 1]]),
        pos=torch.tensor(
            [[0.0, 0.0, 0.0], [1.3, 0.3, 0.0], [0.1, 1.5, 0.2], [2.8, 0.6, 0.2]]
        ),
    )


def _record(model, outputs):
    def capture(module, args, result):
        if isinstance(result, tuple):
            outputs.extend(result)
        else:
            outputs.append(result)

    for layer in (*model.global_layers, *model.local_layers):
        layer.register_forward_hook(capture)


def test_mxmnet_graph_updates_prediction_gradients(
    legacy_source, source_module, monkeypatch
):
    torch.manual_seed(42)
    profile = MXMNET_PROFILES[0]
    root = legacy_source("MXMNet", profile)
    monkeypatch.setattr(np, "math", math, raising=False)
    # Legacy initializers use torch.arange(out=parameter) before the first forward.
    with torch.no_grad():
        source = _source(source_module, root, monkeypatch)
    actual = profile.factory(
        num_targets=1,
        **{
            **profile.parameters,
            "hidden_dim": 16,
            "num_layers": 2,
            "num_spherical": 3,
            "spherical_num_radial": 4,
        },
    )
    _transfer(actual, source)
    data = [_sample(), _sample()]
    data[1].pos[3, 0] = 5.0
    reference_batch = Batch.from_data_list(data)
    batch = Batch.from_data_list(
        [add_mxmnet_inputs(item, release=True) for item in data]
    )
    reference_batch.pos.requires_grad_()
    batch.pos.requires_grad_()
    indices = source.indices(reference_batch.edge_index, reference_batch.num_nodes)
    torch.testing.assert_close(
        batch.mxmnet_two_hop_edge_index, torch.stack(indices[3:5])
    )
    torch.testing.assert_close(
        batch.mxmnet_one_hop_edge_index, torch.stack(indices[-2:])
    )
    expected_layers, local_layers = [], []
    _record(source, expected_layers)
    _record(actual, local_layers)
    expected = source(reference_batch)
    predictions = actual(batch).squeeze(-1)
    assert len(expected_layers) == 6
    for value, target in zip(local_layers, expected_layers, strict=True):
        torch.testing.assert_close(value, target, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(predictions, expected)
    predictions.abs().mean().backward()
    expected.abs().mean().backward()
    torch.testing.assert_close(
        actual.atom_embedding.weight.grad, source.embeddings.grad, atol=2e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        batch.pos.grad, reference_batch.pos.grad, atol=2e-5, rtol=1e-5
    )


def test_release_pairs_cap_and_vocabulary():
    profile = MXMNET_PROFILES[0]
    model = profile.factory(
        num_targets=1, **{**profile.parameters, "hidden_dim": 8, "num_layers": 1}
    )
    sample = _sample()
    sample.pos[3] = torch.tensor([5.0, 0.0, 0.0])
    batch = Batch.from_data_list([add_mxmnet_inputs(sample, release=True)])
    assert [0, 3] not in batch.mxmnet_global_edge_index.T.tolist()
    batch.atomic_number[0] = 3
    with pytest.raises(ValueError, match="only H"):
        model(batch)
    batch.atomic_number[0] = 6
    batch.mxmnet_one_hop_edge_index = batch.mxmnet_one_hop_edge_index[:, :-1]
    with pytest.raises(ValueError, match="base edge"):
        model(batch)
    data = MolecularData(
        x=torch.zeros(502, 1),
        edge_index=torch.empty(2, 0, dtype=torch.long),
        atomic_number=torch.ones(502, dtype=torch.long),
        pos=torch.rand(502, 3),
    )
    transformed = add_mxmnet_inputs(data, release=True)
    assert (
        torch.bincount(transformed.mxmnet_global_edge_index[1]).tolist() == [499] * 502
    )


def test_mxmnet_fractional_warmup():
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(2))], lr=1.0)
    config = SimpleNamespace(batch_size=2, scheduler_parameters={"gamma": 0.8})
    scheduler = _fractional_exponential(optimizer, config, 3, 5)
    for expected in [0, 0, 0.4, 0.8, 1.0, 1.0, 0.8**0.8, 0.8]:
        assert optimizer.param_groups[0]["lr"] == pytest.approx(expected)
        optimizer.step()
        scheduler.step()
