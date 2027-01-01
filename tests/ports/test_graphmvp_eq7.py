"""GraphMVP archive profile against the pinned training branch."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from molgnn.featurizer import featurize_smiles
from molgnn.models.graphmvp_2022 import Eq7Pretrainer, cyclic_ebm_nce, eq7_subgraph_pair
from molgnn.models.graphmvp_2022.profiles import GRAPHMVP_PROFILES, add_graphmvp_simple
from molgnn.models.graphmvp_2022.source_pretraining import (
    Eq7SchNet,
    Eq7VAE,
    eq7_radius_graph,
)


@pytest.fixture
def source(legacy_source, monkeypatch):
    root = legacy_source("GraphMVP", GRAPHMVP_PROFILES[0])
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(
            graph_data_obj_to_nx_simple=None, nx_to_graph_data_obj_simple=None
        ),
    )
    return root / "src_classification"


@pytest.mark.parametrize(("batch_size", "count"), [(4, 1), (4, 2), (3, 3), (1, 1)])
def test_cyclic_loss_and_gradients(source, source_module, batch_size, count):
    reference = source_module(source / "util.py")
    args = SimpleNamespace(
        normalize=True, CL_similarity_metric="EBM_dot_prod", T=0.2, CL_neg_samples=count
    )
    inputs = [torch.randn(batch_size, 8, requires_grad=True) for _ in range(2)]
    expected, acc = reference.dual_CL(*inputs, args)
    actual, accuracy = cyclic_ebm_nce(*inputs, negative_count=count)
    torch.testing.assert_close(actual, expected)
    assert float(accuracy) == pytest.approx(acc)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs), torch.autograd.grad(expected, inputs)
    )


def test_vae_extreme_log_var_and_detach(source, source_module):
    reference = source_module(source / "models/auto_encoder.py").VariationalAutoEncoder(
        emb_dim=8, loss="l2", detach_target=True, beta=2
    )
    model = Eq7VAE(8, beta=2)
    with torch.no_grad():
        reference.fc_var.bias[0] = 21
        reference.fc_var.bias[1] = -33
    model.load_state_dict(reference.state_dict())
    first, second = [torch.randn(5, 8, requires_grad=True) for _ in range(2)]
    torch.manual_seed(19)
    expected = reference(first, second)
    torch.manual_seed(19)
    actual = model(first, second)
    torch.testing.assert_close(actual, expected)
    expected.backward()
    actual.backward()
    assert second.grad is None
    for name, param in reference.named_parameters():
        torch.testing.assert_close(model.get_parameter(name).grad, param.grad)


def _graph(smiles):
    data = featurize_smiles(smiles, targets=[0.0], target_mask=[True], sample_id=0)
    data.positions = torch.randn(data.num_nodes, 3)
    return add_graphmvp_simple(data)


@pytest.mark.parametrize("smiles", ["CCOC(=O)NCC", "CC.CC.[Na+].[Cl-]"])
def test_molecular_pair(source, source_module, smiles):
    reference = source_module(source / "datasets/molecule_3D_masking_dataset.py")
    graph = _graph(smiles)
    state = np.random.get_state()
    try:
        np.random.seed(23)
        expected = reference.Molecule3DMaskingDataset.subgraph(
            SimpleNamespace(mask_ratio=0.5), graph.clone()
        )
    finally:
        np.random.set_state(state)
    views = eq7_subgraph_pair(graph, mask_ratio=0.5, rng=np.random.RandomState(23))
    for view in views:
        assert view.num_nodes == graph.num_nodes // 2 + 1
        for field in ("x", "edge_index", "edge_attr", "positions"):
            torch.testing.assert_close(view[field], expected[field])
        assert view.graphmvp_simple_bond_attr.shape == (view.num_edges, 2)


def _edges(pos, r, batch):
    source, target = torch.where((pos[:, None] - pos[None, :]).norm(dim=-1) < r)
    mask = (source != target) & (batch[source] == batch[target])
    return torch.stack((source[mask], target[mask]))


def test_schnet_filter_and_force_gradients(source, source_module, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "ase",
        SimpleNamespace(data=SimpleNamespace(atomic_masses=np.zeros(119))),
    )
    monkeypatch.setitem(sys.modules, "torch_scatter", SimpleNamespace(scatter=scatter))
    module = source_module(source / "models/schnet.py")
    monkeypatch.setattr(module, "radius_graph", _edges)
    reference = module.SchNet(hidden_channels=16, num_interactions=2, num_gaussians=51)
    model = Eq7SchNet(hidden_dim=16, num_interactions=2, num_gaussians=51)
    mapped = {
        key.replace("conv.filter_network", "mlp"): value
        for key, value in model.state_dict().items()
    }
    model.load_state_dict(
        {
            key: reference.state_dict()[key.replace("conv.filter_network", "mlp")]
            for key in model.state_dict()
        }
    )
    assert all(key in reference.state_dict() for key in mapped)
    z = torch.tensor([5, 6, 7, 8, 9, 11])
    batch = torch.tensor([0, 0, 0, 1, 1, 1])
    pos = torch.randn(6, 3, requires_grad=True)
    expected = reference(z, pos, batch)
    actual = model(z, pos, batch)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), pos), torch.autograd.grad(expected.sum(), pos)
    )


def test_radius_cap_and_one_step():
    points = torch.zeros(37, 3)
    points[-1, 0] = 10.0
    edge_index = eq7_radius_graph(points, torch.zeros(37, dtype=torch.long), 10.0)
    assert edge_index[1].bincount().tolist() == [32] * 36
    assert (edge_index[0] != edge_index[1]).all()
    model = Eq7Pretrainer(hidden_dim=16, num_layers=2)
    batch = Batch.from_data_list([_graph(value) for value in ("CCO", "CCF", "NCCCO")])
    loss = model(batch)
    optimizer = model.optimizer()
    assert [group["lr"] for group in optimizer.param_groups] == [1e-3, 1e-4, 1e-3, 1e-4]
    loss.backward()
    assert all(
        param.grad is not None and param.grad.isfinite().all()
        for param in model.parameters()
    )
    optimizer.step()
    assert loss.isfinite()
