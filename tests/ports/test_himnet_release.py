"""Padded source graph, batch composition, optimizer and contrastive-loss checks."""

import io
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Batch

from molgnn.featurizer import featurize_smiles
from molgnn.methods import describe_method, select_method_profile
from molgnn.models.himnet_2026.profiles import (
    HIMNET_PROFILES,
    HimNetObjective,
    contrastive_loss,
)
from molgnn.models.himnet_2026.source import _incoming_rows
from molgnn.models.registration import register_builtin_models
from molgnn.registry import BuildContext, build_model, get_model_spec
from molgnn.tasks import RegressionTaskAdapter
from molgnn.trainer import train_one_epoch
from molgnn.transforms import get_graph_transform, register_builtin_transforms

SMILES = ("CCOC(=O)NCC", "c1ccccc1", "C", "F/C=C\\F", "CC(C)N.CC")


def _local(smiles):
    register_builtin_models()
    register_builtin_transforms()
    spec = select_method_profile(get_model_spec("himnet"), HIMNET_PROFILES[1].name)
    assert describe_method(spec)["batch_dependent"]
    model = build_model(spec, {"hidden_dim": 16, "depth": 3}, BuildContext(153, 14, 1))
    transform = get_graph_transform(spec.graph_transform_name)
    graphs = [
        transform(
            featurize_smiles(s, targets=[float(i)], target_mask=[True], sample_id=i)
        )
        for i, s in enumerate(smiles)
    ]
    return model, Batch.from_data_list(graphs)


@pytest.fixture
def source(legacy_source, source_module, monkeypatch):
    root = legacy_source("HimNet", HIMNET_PROFILES[1])
    features = source_module(root / "dataset/featurization.py", "dataset")
    loader = source_module(root / "dataset/loader.py", "himnet_loader")
    monkeypatch.syspath_prepend(str(root / "model"))
    reference = source_module(root / "model/HimNet.py", "himnet_reference")
    graphs = {s: loader.HiMolGraph(s) for s in SMILES}
    monkeypatch.setattr(features, "open", lambda *_: io.BytesIO(), raising=False)
    monkeypatch.setattr(features, "pickle", SimpleNamespace(load=lambda _: graphs))
    return features, reference


def _source_key(key):
    for kind, short in (("query", "q"), ("key", "k"), ("value", "v")):
        key = key.replace("raw_node_attention." + kind, "W_atom_" + short)
        key = key.replace("edge_attention." + kind, "W_" + short)
        key = key.replace(
            "cross_attention." + kind, "cross_attention." + short + "_proj"
        )
    for local, author in (
        ("directed_encoder.", "encoder.mpnn_encoder."),
        ("interaction_encoder.atom_projection.", "encoder.atom_proj."),
        ("interaction_encoder.layer_norm.", "encoder.cross_attention.layer_norm."),
        ("interaction_encoder.cross_attention.", "encoder.cross_attention."),
        ("output_layer.", "encoder.output_layer."),
        ("fingerprint_encoder.", "fp_encoder."),
        ("fp_projection.", "fp_encoder.projection_head."),
        ("graph_projection.", "graph_proj_head."),
        ("feature_fusion.", "feature_fusion.attn_fusion."),
        ("predictor.", "mlp."),
    ):
        if key.startswith(local):
            return author + key[len(local) :].replace(
                "raw_node_norm", "layer_norm_atom"
            )
    raise AssertionError(key)


def test_native_graph_and_scope_padding(source):
    features, _ = source
    _, batch = _local(SMILES)
    ref = features.BatchMolGraph([[s] for s in SMILES], 89, 98, 6338, "fixture")
    first, second = batch.himnet_edge_index
    assert torch.equal(batch.himnet_x, ref.f_atoms[1:])
    assert torch.equal(batch.himnet_fp, ref.fp_x)
    assert torch.equal(first + 1, ref.b2a[1:])
    assert torch.equal(batch.himnet_reverse_edge_index + 1, ref.b2revb[1:])
    rows = _incoming_rows(second + 1, len(batch.himnet_x))
    assert torch.equal(rows, ref.a2b)
    edges = torch.cat((batch.himnet_x[first], batch.himnet_edge_attr), dim=1)
    assert torch.equal(edges, ref.f_bonds[1:])


def test_coupled_logits_and_projection_gradients(source):
    _, reference = source
    torch.manual_seed(14)
    model, batch = _local(SMILES)
    ref = reference.HimNet(
        "fixture", 89, 98, 6338, hidden_size=16, depth=3, out_dim=1
    ).eval()
    model.load_state_dict(
        {_key: ref.state_dict()[_source_key(_key)] for _key in model.state_dict()}
    )
    model.eval()
    expected = ref(SimpleNamespace(smi=[[s] for s in SMILES]), training=True)
    actual = model.forward_training(batch)
    torch.testing.assert_close(actual.prediction, expected)
    torch.testing.assert_close(model(batch), expected)
    auxiliary = contrastive_loss(actual.components)
    torch.testing.assert_close(auxiliary, ref.compute_contrastive_loss())
    result = HimNetObjective()(actual, batch.y, batch.y_mask, RegressionTaskAdapter())
    loss = (expected - batch.y.double()).square().sum() / len(
        batch.y
    ) + 0.2 * ref.compute_contrastive_loss()
    torch.testing.assert_close(result.loss, loss)
    loss.backward()
    result.loss.backward()
    for key, param in model.named_parameters():
        reference_parameter = ref.get_parameter(_source_key(key))
        torch.testing.assert_close(
            param.grad, reference_parameter.grad, rtol=1e-4, atol=2e-6
        )
    other = Batch.from_data_list([batch[0], batch[2]])
    other_expected = ref(SimpleNamespace(smi=[[SMILES[0]], [SMILES[2]]]))
    torch.testing.assert_close(model(other), other_expected)
    assert not torch.allclose(expected[0], other_expected[0], atol=1e-7, rtol=1e-6)


def test_train_singleton_and_max_norm():
    torch.manual_seed(5)
    model, batch = _local(SMILES)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    result = train_one_epoch(
        model,
        [batch, Batch.from_data_list([batch[0]])],
        optimizer,
        RegressionTaskAdapter(),
        "cpu",
        objective=HimNetObjective(),
        max_grad_norm=0.1,
    )
    assert result.valid_target_count == 6
    assert model.predictor.norms[0].training
    assert model.graph_projection[0].weight in optimizer.state
    gradients = [p.grad.norm() for p in model.parameters() if p.grad is not None]
    assert torch.stack(gradients).norm().item() <= 0.100001
