"""Alchemy regression parity against the pinned DGL-LifeSci predictor."""

import sys
from types import ModuleType

import pytest
import torch
from torch_geometric.data import Batch, Data

from molgnn.models.mgcn_2019.profiles import MGCN_ALCHEMY, AlchemyMGCN
from molgnn.transforms.mgcn import add_mgcn_inputs


def _graph(elements):
    return add_mgcn_inputs(
        Data(
            atomic_number=torch.tensor(elements),
            num_nodes=len(elements),
            pos=torch.arange(3 * len(elements)).reshape(-1, 3).float() / 2,
        )
    )


def test_alchemy_domain_and_batched_singletons():
    model = AlchemyMGCN(2, hidden_dim=8)
    batch = Batch.from_data_list([_graph([6]), _graph([8])])
    assert model(batch).shape == (2, 2)
    with pytest.raises(ValueError, match="3000-entry"):
        model(Batch.from_data_list([_graph([56, 56])]))


def _predictor(source, source_module, monkeypatch):
    for name in ("_life", "_life.gnn", "_life.model_zoo"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    source_module(source / "gnn/schnet.py", "_life.gnn.schnet")
    layers = source_module(source / "gnn/mgcn.py", "_life.gnn.mgcn")
    sys.modules["_life.gnn"].MGCNGNN = layers.MGCNGNN
    source_module(source / "readout/mlp_readout.py", "_life.readout")
    return source_module(
        source / "model_zoo/mgcn_predictor.py", "_life.model_zoo.predictor"
    ).MGCNPredictor


def test_dgl_numeric(legacy_source, dgl_reference, source_module, monkeypatch):
    root = legacy_source("dgl-lifesci", MGCN_ALCHEMY) / "python" / "dgllife" / "model"
    predictor = _predictor(root, source_module, monkeypatch)
    torch.manual_seed(165)
    oracle = predictor(n_tasks=12)
    torch.manual_seed(165)
    model = AlchemyMGCN(12, **MGCN_ALCHEMY.parameters)
    samples = [_graph([6, 8, 1, 1]), _graph([7, 6, 16])]
    batch = Batch.from_data_list(samples)
    batch.pos.requires_grad_()
    coords = batch.pos.detach().clone().requires_grad_()
    graphs = []
    for sample in samples:
        source, target = torch.where(~torch.eye(sample.num_nodes, dtype=torch.bool))
        graphs.append(dgl_reference.graph((source, target), num_nodes=sample.num_nodes))
    graph = dgl_reference.batch(graphs)
    source, target = graph.edges()
    torch.testing.assert_close(torch.stack((source, target)), batch.mgcn_edge_index)
    distances = torch.linalg.vector_norm(
        coords[source] - coords[target], dim=1, keepdim=True
    )
    assert distances.max() > 5
    reference_layers = []
    local_layers = []
    for layers, values in (
        (oracle.gnn.gnn_layers, reference_layers),
        (model.interactions, local_layers),
    ):
        for layer in layers:
            layer.register_forward_hook(
                lambda module, inputs, output, cache=values: cache.append(output)
            )
    expected = oracle(graph, batch.atomic_number, distances)
    actual = model(batch)
    for left, right in zip(reference_layers, local_layers, strict=True):
        torch.testing.assert_close(left, right)
    torch.testing.assert_close(expected, actual)
    labels = torch.randn_like(actual)
    (actual - labels).square().mean().backward()
    (expected - labels).square().mean().backward()
    torch.testing.assert_close(batch.pos.grad, coords.grad)
    parameters = [
        parameter for parameter in oracle.parameters() if parameter.requires_grad
    ]
    for original, ported in zip(parameters, model.parameters(), strict=True):
        torch.testing.assert_close(original, ported, atol=0, rtol=0)
        torch.testing.assert_close(original.grad, ported.grad)
    for network in (model, oracle):
        torch.optim.Adam(network.parameters(), lr=1e-4).step()
    torch.testing.assert_close(
        model(batch),
        oracle(graph, batch.atomic_number, distances),
        atol=1e-5,
        rtol=1e-5,
    )
