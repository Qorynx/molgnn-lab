"""Order-specific statistics, source equations and HMGNN training behavior."""

import importlib
import sys
from itertools import combinations, combinations_with_replacement
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch

from molgnn.data import MolecularData
from molgnn.models.hmgnn_2020.profiles import HMGNN_PROFILES, QM9HMGNN
from molgnn.transforms import add_hmgnn_inputs


def _graph(elements, target):
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.2, 0.0], [0.0, 1.0, 0.4], [0.2, 0.1, 1.4]]
    )
    graph = MolecularData(
        x=torch.zeros(len(elements), 1),
        pos=pos[: len(elements)],
        atomic_number=torch.tensor(elements),
        y=torch.tensor([target], dtype=torch.float32),
    )
    graph.y_mask = graph.y.isfinite()
    return add_hmgnn_inputs(graph)


def test_statistics_weight_each_order_by_its_own_size_and_mask():
    model = HMGNN_PROFILES[1].factory(2, hidden_dim=8, num_interactions=1)
    samples = [_graph([6, 6], [6, 7]), _graph([7, 6, 8, 9], [8, float("nan")])]
    model.fit_training_statistics((sample, sample.y) for sample in samples)
    atom_values = torch.tensor([3.0, 3.0, 2.0, 2.0, 2.0, 2.0])
    pair_values = torch.tensor([6.0] + [8 / 6] * 6)
    for head, values, second in [
        (model.atom_output, atom_values, 3.5),
        (model.body_output, pair_values, 7.0),
    ]:
        torch.testing.assert_close(head.mean, torch.tensor([values.mean(), second]))
        torch.testing.assert_close(
            head.std, torch.tensor([values.std(unbiased=False), 0.0])
        )
    output = model.forward_components(Batch.from_data_list(samples))
    torch.testing.assert_close(
        output.order_predictions[:, 0],
        torch.tensor([[2.0], [4.0]]) * model.atom_output.mean,
    )
    torch.testing.assert_close(
        output.order_predictions[:, 1],
        torch.tensor([[1.0], [6.0]]) * model.body_output.mean,
    )
    with torch.no_grad():
        model.body_output.std.fill_(-1.0)
        model.atom_output.std.fill_(-1.0)
    model.project_parameters()
    assert all((head.std == 0).all() for head in (model.atom_output, model.body_output))


def test_qm9_pair_enumeration_and_vocabulary():
    model = QM9HMGNN(1, hidden_dim=8, num_interactions=1)
    atoms = model._atom_type(torch.tensor([1, 6, 7, 8, 9]))
    assert atoms.tolist() == list(range(5))
    pairs = torch.tensor(list(combinations_with_replacement(range(5), 2))).T
    assert model._pair_type(pairs.flip(0)).tolist() == list(range(15))
    with pytest.raises(ValueError, match="atomic numbers"):
        model._atom_type(torch.tensor([1, 2, 6]))


def _segment_sum(features, index, count, dim):
    return features.new_zeros((count, features.shape[1])).index_add(
        dim, index, features
    )


class _Relations:
    """Provide only the two legacy DGL segment operations used by HoConv."""

    def __init__(self, batch):
        self.batch_size = batch.num_graphs
        bodies = batch.hmgnn_body_atom_index
        self.assignments = {"atom": batch.batch, "bond": batch.batch[bodies[0]]}
        self.nodes = {key: SimpleNamespace(data={}) for key in self.assignments}
        endpoints = bodies.T.flatten()
        pair_ids = torch.arange(bodies.size(1)).repeat_interleave(2)
        self.indices = {
            "a2a": batch.hmgnn_atom_edge_index,
            "b2b": batch.hmgnn_body_edge_index,
            "a2b": (endpoints, pair_ids),
            "b2a": (pair_ids, endpoints),
        }
        self.edges = {key: SimpleNamespace(data={}) for key in self.indices}

    def batch_num_nodes(self, key):
        return self.assignments[key].bincount().numpy()

    def __getitem__(self, relation):
        return self

    def update_all(self, message_func, reduce_func, etype):
        types = {"a": "atom", "b": "bond"}
        start, end = self.indices[etype]
        target = types[etype[-1]]
        hidden = self.nodes[types[etype[0]]].data["h"][start]
        if message_func == "mul":
            hidden = hidden * self.edges[etype].data["eh"]
        count = self.assignments[target].numel()
        self.nodes[target].data[reduce_func] = _segment_sum(hidden, end, count, 0)


def _legacy(monkeypatch):
    dgl = ModuleType("dgl")
    dgl.backend = SimpleNamespace(unsorted_1d_segment_sum=_segment_sum)
    dgl.function = SimpleNamespace(
        u_mul_e=lambda *args: "mul",
        copy_src=lambda *args: "copy",
        sum=lambda msg, out: out,
    )
    for name, module in (
        ("dgl", dgl),
        ("dgl.backend", dgl.backend),
        ("dgl.function", dgl.function),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    source = importlib.import_module("Model")
    activation = importlib.import_module("Model.torch_layers").shifted_softplus
    return source.HMGNN(
        2, 5, 15, 1, 1, 1, 1, 7, 5.0, 0.5, -0.2, 1.2, 1.6, 8, activation, 0.0
    )


def _mapped_weights(local, source):
    modules = [
        (local.fusion_norm, source.fussion_layer.batch_norm),
        (local.fusion_hidden.linear, source.fussion_layer.fc_layer.fc),
        (local.fusion_attention, source.fussion_layer.attn_layer),
    ]
    parameters = []
    for kind, prefix in (("atom", "dg"), ("body", "lg")):
        source_input = getattr(source, prefix + "_input_module")
        source_head = getattr(source, prefix + "_output_module")
        head = getattr(local, kind + "_output")
        source_head.node_out_scale.weight.data.uniform_(-1.0, 1.0)
        modules.extend(
            [
                (
                    getattr(
                        local, "atom_embedding" if kind == "atom" else "pair_embedding"
                    ),
                    source_input.node_embedding_layer,
                ),
                (
                    getattr(local, kind + "_input").linear,
                    source_input.node_input_layer.fc,
                ),
                (
                    getattr(local, kind + "_edge_input").linear,
                    source_input.edge_input_layer.fc,
                ),
                (head.raw_output.linear, source_head.node_out_layer),
                (head.scale, source_head.node_out_scale),
                (head.shift, source_head.node_out_bias),
            ]
        )
        parameters.extend([(head.mean, source_head.mean), (head.std, source_head.std)])
        for block, conv in zip(
            local.interactions,
            getattr(source, prefix + "_interaction_layer"),
            strict=True,
        ):
            interaction = getattr(block, kind + "_interaction")
            modules.extend(
                [
                    (interaction.edge_gate.linear, conv.G),
                    (interaction.source_projection.linear, conv.fc_src_domestic.fc),
                    (interaction.destination_projection.linear, conv.fc_dst.fc),
                    (interaction.foreign_projection.linear, conv.fc_src_foreign.fc),
                    (interaction.mixing.linear, conv.fc_node_update.fc),
                ]
            )
            for residual, reference in (
                (
                    interaction.interaction_residuals[0],
                    conv.interaction_residual_layer[0],
                ),
                (interaction.output_residuals[0], conv.atom_residual_layer[0]),
            ):
                modules.extend(
                    [
                        (residual.layers[0].linear, reference.fc1),
                        (residual.layers[1].linear, reference.fc2),
                    ]
                )
    for module, reference in modules:
        module.load_state_dict(reference.state_dict())
        parameters.extend(zip(module.parameters(), reference.parameters(), strict=True))
    with torch.no_grad():
        for actual, expected in parameters:
            actual.copy_(expected)
    assert len(parameters) == len(list(local.parameters()))
    return parameters


def _angle(pos, left, right):
    (center,) = set(left) & set(right)
    first, second = set(left) ^ set(right)
    a, b, c = [
        np.linalg.norm(pos[i] - pos[j])
        for i, j in ((first, center), (second, center), (first, second))
    ]
    return np.arccos((a * a + b * b - c * c) / (2 * a * b))


def test_legacy_interactions_heads_fusion_and_gradients(legacy_source, monkeypatch):
    legacy_source("HMGNN", HMGNN_PROFILES[0])
    torch.manual_seed(14)
    source = _legacy(monkeypatch)
    model = QM9HMGNN(1, hidden_dim=8, num_radial=7, num_angular=7, num_interactions=2)
    pairs = _mapped_weights(model, source)
    graphs = [_graph([6, 7, 8], [2]), _graph([1, 6, 9, 7], [3])]
    batch = Batch.from_data_list(graphs)
    assert graphs[1].hmgnn_body_atom_index.T.tolist() == [
        list(edge) for edge in combinations(range(4), 2)
    ]
    atoms = [model.elements.index(z) for z in batch.atomic_number.tolist()]
    types = list(combinations_with_replacement(range(5), 2))
    bodies = batch.hmgnn_body_atom_index.T.tolist()
    indices = [types.index(tuple(sorted((atoms[i], atoms[j])))) for i, j in bodies]
    positions = batch.pos.double().numpy()
    angles = [
        _angle(positions, bodies[i], bodies[j])
        for i, j in batch.hmgnn_body_edge_index.T.tolist()
    ]
    distances = torch.cdist(batch.pos, batch.pos)
    atom, body, fused, attention = source(
        _Relations(batch),
        torch.tensor(atoms),
        distances[tuple(batch.hmgnn_body_atom_index)][:, None],
        torch.tensor(indices),
        distances[tuple(batch.hmgnn_atom_edge_index)][:, None],
        torch.tensor(angles).float()[:, None],
    )
    local = model.forward_components(batch)
    torch.testing.assert_close(
        local.order_predictions, torch.stack([atom, body], 1), atol=3e-5, rtol=2e-5
    )
    torch.testing.assert_close(local.attention[:, 0], attention, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(local.prediction[:, 0], fused, atol=3e-5, rtol=2e-5)
    expected = [atom, body, fused[:, None]]
    actual = [*local.order_predictions.unbind(1), local.prediction]
    for outputs in (actual, expected):
        torch.stack([F.l1_loss(head, batch.y) for head in outputs]).mean().backward()
    for left, right in pairs:
        assert left.grad is not None
        torch.testing.assert_close(left.grad, right.grad, atol=1e-4, rtol=3e-4)
