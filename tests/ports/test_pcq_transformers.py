import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fairseq_oracle import compiled_paths, model_oracle, roots
from torch_geometric.data import Batch

from molgnn.featurizer import featurize_smiles
from molgnn.models.graphormer_2021.profiles import PCQGraphormer
from molgnn.models.graphormer_2021.source_data import add_token_paths, token_batch
from molgnn.models.graphormer_2021.source_weights import (
    fairseq_name,
    load_fairseq_graph,
)
from molgnn.models.transformer_m_2023.source_geometry import molecular_batch
from molgnn.models.transformer_m_2023.source_model import (
    JointPCQObjective,
    ReleasedTransformerM,
    add_pcq_tokens,
    add_qm9_tokens,
)
from molgnn.recipes import polynomial_updates
from molgnn.tasks import RegressionTaskAdapter
from molgnn.transforms.source_categories import ogb_131_categories

SMILES = ("C1=COC1", "C(N)(F)C", "C=CCOCCCN", "O.C=N", "[Na+]")
SHAPE = {"width": 24, "ffn_dim": 32, "heads": 4, "layers": 3}


def _samples(smiles=SMILES):
    samples = []
    for index, value in enumerate(smiles):
        data = featurize_smiles(
            value, targets=[float(index)], target_mask=[True], sample_id=index
        )
        data.pos = torch.randn(data.num_nodes, 3)
        data.idx = index
        samples.append(data)
    return samples


@pytest.mark.parametrize("variant", ["graphormer", "transformer_m"])
def test_compiled_ogb_paths(
    variant, legacy_source, source_module, tmp_path, monkeypatch
):
    _, path = roots(variant, legacy_source)
    preprocess, collate = compiled_paths(
        variant, path, tmp_path, monkeypatch, source_module
    )
    samples = _samples()
    originals = []
    for item in samples:
        raw = item.clone()
        raw.x, raw.edge_attr = ogb_131_categories(item)
        originals.append(preprocess(raw))
    expected = collate(
        originals, max_node=128, multi_hop_max_dist=5, spatial_pos_max=1024
    )
    if variant == "graphormer":
        result = token_batch(
            Batch.from_data_list([add_token_paths(item) for item in samples])
        )
    else:
        result = molecular_batch(
            Batch.from_data_list([add_pcq_tokens(item) for item in samples])
        )
    for name, value in result.items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0, msg=name)


def _batch(variant):
    transforms = {
        "graphormer": add_token_paths,
        "transformer_m": add_pcq_tokens,
        "qm9": add_qm9_tokens,
    }
    batch = Batch.from_data_list([transforms[variant](item) for item in _samples()])
    data = token_batch(batch) if variant == "graphormer" else molecular_batch(batch)
    data["attn_edge_type"] = None
    return batch, data


def _check_update(original, local, loss, expected):
    torch.testing.assert_close(loss, expected)
    expected.backward()
    loss.backward()
    reference = dict(original.named_parameters())
    for name, value in local.named_parameters():
        torch.testing.assert_close(
            value.grad,
            reference[fairseq_name(name)].grad,
            msg=name,
            atol=2e-6,
            rtol=2e-5,
        )
    for model in (original, local):
        torch.optim.Adam(model.parameters(), lr=2e-4).step()
    for name, value in local.named_parameters():
        torch.testing.assert_close(
            value, reference[fairseq_name(name)], msg=name, atol=2e-6, rtol=2e-5
        )


def _compare_layers(source, target):
    observations = []
    for block in source.layers:
        block.register_forward_hook(
            lambda layer, inputs, result: observations.append(result[0])
        )
    for block in target.layers:
        block.register_forward_hook(
            lambda layer, inputs, result: torch.testing.assert_close(
                result, observations.pop(0)
            )
        )


def test_graphormer_full_oracle(legacy_source, source_module, tmp_path, monkeypatch):
    root, _ = roots("graphormer", legacy_source)
    original, _ = model_oracle("graphormer", root, monkeypatch, source_module)
    path = tmp_path / "graphormer.pt"
    torch.save({"model": original.state_dict()}, path)
    local = PCQGraphormer(1, pretrained_checkpoint=path, **SHAPE)
    batch, data = _batch("graphormer")
    _compare_layers(original.encoder.graph_encoder, local.graph_encoder)
    expected_bias = original.encoder.graph_encoder.graph_attn_bias(data)
    actual_bias = local.graph_encoder.graph_attn_bias(data)
    torch.testing.assert_close(actual_bias, expected_bias)
    assert actual_bias[:, :, 0, 0].count_nonzero() == len(SMILES) * SHAPE["heads"]
    torch.manual_seed(30)
    expected = original(data)[:, 0]
    torch.manual_seed(30)
    result = local(batch)
    torch.testing.assert_close(result, expected)
    _check_update(
        original,
        local,
        (result - batch.y).abs().mean(),
        (expected - batch.y).abs().mean(),
    )


@pytest.mark.parametrize(
    "modes", [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.2, 0.2, 0.6)]
)
def test_joint_training_criterion(
    modes, legacy_source, source_module, tmp_path, monkeypatch
):
    root, _ = roots("transformer_m", legacy_source)
    original, criteria = model_oracle(
        "transformer_m",
        root,
        monkeypatch,
        source_module,
        modes=",".join(map(str, modes)),
    )
    criterion = criteria.GraphPredictionLoss(
        SimpleNamespace(tpu=False),
        SimpleNamespace(cfg=SimpleNamespace(noise_scale=0.2)),
    )
    path = tmp_path / "transformer_m.pt"
    torch.save(original.state_dict(), path)
    local = ReleasedTransformerM(
        1,
        kernels=12,
        mode_prob=modes,
        pretrained_checkpoint=path,
        initialization="pretrained",
        **SHAPE,
    )
    batch, data = _batch("transformer_m")
    _compare_layers(original.encoder.molecule_encoder, local.molecule_encoder)
    original.eval()
    local.eval()
    expected, vectors, _ = original(data)
    actual, actual_vectors = local.predict_tokens(data)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_vectors, vectors)
    original.train()
    local.train()
    sample = {
        "net_input": {"batched_data": data},
        "target": batch.y,
        "nsamples": batch.num_graphs,
    }
    np.random.seed(19)
    torch.manual_seed(302)
    loss, count, terms = criterion(original, sample)
    np.random.seed(19)
    torch.manual_seed(302)
    output = local.forward_training(batch)
    result = JointPCQObjective()(
        output, batch.y, batch.y_mask, RegressionTaskAdapter(loss_name="mae")
    )
    torch.testing.assert_close(
        output.components["direction"], terms["node_output_loss"]
    )
    _check_update(original, local, result.loss, loss / count)


def test_qm9_repair_and_std_logits(legacy_source, source_module, tmp_path, monkeypatch):
    root, _ = roots("qm9", legacy_source)
    original, criteria = model_oracle("qm9", root, monkeypatch, source_module)
    cfg = SimpleNamespace(loss_type="L2", std_type="std_logits", readout_type="cls")
    criterion = criteria.GraphPredictionLossQM9(
        SimpleNamespace(tpu=False), SimpleNamespace(cfg=cfg)
    )
    batch, data = _batch("qm9")
    with pytest.raises(NameError, match="atom_output"):
        original(data)
    encoder = sys.modules[original.encoder.molecule_encoder.__class__.__module__]
    monkeypatch.setattr(encoder, "atom_output", None, raising=False)
    local = ReleasedTransformerM(1, kernels=12, qm9=True, drop_path=0.0, **SHAPE)
    path = tmp_path / "qm9.pt"
    pretrained, _ = model_oracle("transformer_m", root, monkeypatch, source_module)
    torch.save(pretrained.state_dict(), path)
    load_fairseq_graph(local, path, qm9=True)
    original.encoder.molecule_encoder.load_state_dict(
        local.molecule_encoder.state_dict()
    )
    local.proj_out.load_state_dict(original.encoder.proj_out.state_dict())
    local.fit_training_statistics((sample, sample.y) for sample in batch.to_data_list())
    data.update(mean=batch.y.mean(), std=batch.y.std(), type="train")
    sample = {
        "net_input": {"batched_data": data},
        "target": batch.y,
        "nsamples": batch.num_graphs,
    }
    _compare_layers(original.encoder.molecule_encoder, local.molecule_encoder)
    torch.manual_seed(23)
    loss, count, _ = criterion(original, sample)
    torch.manual_seed(23)
    predicted = local(batch)
    _check_update(original, local, (predicted - batch.y).square().mean(), loss / count)


def test_midpoint_zero_singleton_and_lr():
    sample = _samples(["C(N)F"])[0]
    original = add_token_paths(sample)
    older = add_pcq_tokens(sample)
    torch.testing.assert_close(original.token_distance, older.token_distance)
    assert original.token_paths[5, :2].min() >= 3
    assert older.token_paths[5, 0].tolist() == [1, 1, 1]
    assert older.token_paths[5, 1].count_nonzero() == 0
    singleton = Batch.from_data_list([add_token_paths(_samples(["O"])[0])])
    model = PCQGraphormer(1, **SHAPE)
    assert torch.isfinite(model(singleton)).all()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = polynomial_updates(optimizer, steps=5, warmup_steps=2, end_lr=0.001)
    for expected in [0.0, 0.005, 0.01, 0.007, 0.004, 0.001, 0.001]:
        assert optimizer.param_groups[0]["lr"] == pytest.approx(expected)
        optimizer.step()
        scheduler.step()
