from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from molgnn.config import TrainingConfig
from molgnn.featurizer import featurize_smiles
from molgnn.models.base import ModelTrainingOutput
from molgnn.models.gpspp_2023.pcq_features import add_pcq_features
from molgnn.models.gpspp_2023.profiles import GPSPP_PROFILES
from molgnn.recipes import build_optimizer, build_scheduler
from molgnn.tasks import RegressionTaskAdapter
from molgnn.trainer import _clip_gradients

PROFILE = GPSPP_PROFILES[1]
SHAPE = {
    "node_dim": 16,
    "edge_dim": 8,
    "global_dim": 4,
    "num_heads": 4,
    "depth": 2,
    "kernels": 12,
    "embedding_dim": 8,
    "encoder_dim": 4,
}


def _model():
    return PROFILE.factory(num_targets=1, **{**PROFILE.parameters, **SHAPE})


def _graph(smiles, index):
    sample = featurize_smiles(
        smiles, targets=[0.5], target_mask=[True], sample_id=index
    )
    return add_pcq_features(sample)


def _check_spectrum(local, source):
    for value in torch.unique(local.gps_lap_values):
        selected = local.gps_lap_values[0] == value
        left = local.gps_lap_vectors[:, selected]
        right = torch.tensor(source)[:, selected]
        # LAPACK can rotate repeated eigenspaces or reverse an eigenvector's sign.
        torch.testing.assert_close(left @ left.T, right @ right.T, atol=3e-6, rtol=1e-5)


def _input_graphs(data):
    graphs = []
    for index, smiles in enumerate(data["smiles"]):
        graph = _graph(str(smiles), index)
        for key, src in (
            ("gps_nodes", "node_feat"),
            ("gps_edges", "edge_feat"),
            ("gps_walks", "random_walk_landing_probs"),
            ("gps_centrality", "centrality_encoding"),
            ("gpspp_spd", "shortest_path_distances"),
            ("gps_lap_values", "lap_eig_vals"),
        ):
            expected = (
                torch.tensor(data[src][index]).to(graph[key]).reshape_as(graph[key])
            )
            torch.testing.assert_close(graph[key], expected)
        indices = torch.tensor(
            np.stack((data["senders"][index], data["receivers"][index]))
        )
        torch.testing.assert_close(graph.gps_edge_index, indices)
        _check_spectrum(graph, data["lap_eig_vecs"][index])
        graph.gps_lap_vectors = torch.tensor(data["lap_eig_vecs"][index])
        graph.pos = torch.tensor(data["positions"][index])
        graphs.append(graph)
    return Batch.from_data_list(graphs)


def _check_intermediates(model, batch, oracle):
    nodes, edges, globals_, bias = model.encoder(batch, torch.arange(3))
    torch.testing.assert_close(
        bias, oracle["bias"].reshape_as(bias), atol=2e-6, rtol=1e-5
    )
    for index, block in enumerate([None, *model.blocks]):
        if block is not None:
            state = block(
                nodes,
                edges,
                globals_,
                batch.gps_edge_index,
                batch.batch,
                batch.gpspp_pair_index,
                batch.gpspp_spd,
                pair_bias=bias,
            )
            nodes, edges, globals_ = state.nodes, state.edges, state.globals
        for value, key in ((nodes, "nodes"), (edges, "edges"), (globals_, "global")):
            reference = oracle[key + str(index)].reshape_as(value)
            torch.testing.assert_close(value, reference, atol=1e-5, rtol=1e-5)


def _compare(graphs, oracle):
    model = _model().eval()
    model.load_state_dict(
        {name[6:]: value for name, value in oracle.items() if name.startswith("param_")}
    )
    batch = _input_graphs(graphs)
    _check_intermediates(model, batch, oracle)
    prediction, nodes, edges = model.encode(batch, modes=torch.arange(3))
    output = ModelTrainingOutput(
        prediction,
        components={
            "node_labels": batch.gps_nodes,
            "nodes": model.node_aux(nodes),
            "edge_labels": batch.gps_edges,
            "edges": model.edge_aux(edges),
        },
    )
    torch.testing.assert_close(prediction, oracle["prediction"][:, 0])
    for domain in ("node", "edge"):
        logits = output.components[domain + "s"]
        torch.testing.assert_close(
            logits, oracle[domain + "_logits"].reshape_as(logits)
        )
    adapter = RegressionTaskAdapter(loss_name="mae")
    loss = PROFILE.objective.fit({})(
        output, oracle["target"][:, 0], batch.y_mask, adapter
    ).loss
    torch.testing.assert_close(loss, oracle["loss"])
    loss.backward()
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(
            parameter.grad, oracle["grad_" + name], atol=1e-5, rtol=2e-4, msg=name
        )


def test_gpspp_tf_inference_masks_and_training_objective(
    tf_snapshot, legacy_source, tmp_path
):
    root = legacy_source("ogb-lsc-pcqm4mv2", PROFILE)
    tf_snapshot(Path(__file__).with_name("gpspp_oracle.py"), root, tmp_path)
    with (
        np.load(tmp_path / "graphs.npz") as graphs,
        np.load(tmp_path / "oracle.npz") as values,
    ):
        _compare(graphs, {key: torch.tensor(value) for key, value in values.items()})


def test_gpspp_pcq_locality_geometry_and_optimization():
    torch.manual_seed(439)
    model = _model().eval()
    graph = _graph("F/C=C/F", 0)
    isolated = _graph("[Cl-].[Na+]", 1)
    assert isolated.gpspp_spd.tolist() == [1, 0, 0, 1]
    batch = Batch.from_data_list([graph, isolated])
    expected = model(batch)
    torch.testing.assert_close(expected[:1], model(Batch.from_data_list([graph])))
    with pytest.raises(ValueError, match="coordinates"):
        model.train().forward_training(batch)
    batch.pos = torch.randn(batch.num_nodes, 3)
    torch.testing.assert_close(model.eval()(batch), expected)
    for mode in (0, 1, 2):
        modes = torch.full((2,), mode)
        combined = model.encode(batch, modes)[0]
        isolated_batch = Batch.from_data_list([graph])
        isolated_batch.pos = batch.pos[: graph.num_nodes]
        torch.testing.assert_close(
            model.encode(isolated_batch, modes[:1])[0], combined[:1]
        )
        modified = batch.clone()
        modified.pos *= 2
        same = torch.allclose(model.encode(modified, modes)[0], combined)
        assert same == (mode == 0)
    training = TrainingConfig(
        monitor="val_loss",
        monitor_mode="min",
        device="cpu",
        num_workers=0,
        **PROFILE.training,
    )
    optimizer = build_optimizer(model, training)
    scheduler = build_scheduler(optimizer, training, 1)
    assert optimizer.param_groups[0]["lr"] == 0.0
    optimizer.step()
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(4e-5)
    before = model.encoder.bonds.project.linear1.weight.detach().clone()
    actual = model.train().forward_training(batch)
    loss = PROFILE.objective.fit({})(
        actual, batch.y, batch.y_mask, RegressionTaskAdapter(loss_name="mae")
    ).loss
    loss.backward()
    _clip_gradients(model, training.max_grad_norm, training.grad_norm_scope)
    optimizer.step()
    assert not torch.equal(before, model.encoder.bonds.project.linear1.weight)
    assert torch.isfinite(loss)
    assert model.blocks[-1].local_mpnn.global_model is None


def test_per_variable_norm_clipping():
    layer = torch.nn.Linear(2, 1)
    layer.weight.grad = torch.tensor([[30.0, 40.0]])
    layer.bias.grad = torch.tensor([4.0])
    _clip_gradients(layer, 5.0, "parameter")
    torch.testing.assert_close(layer.weight.grad, torch.tensor([[3.0, 4.0]]))
    torch.testing.assert_close(layer.bias.grad, torch.tensor([4.0]))
