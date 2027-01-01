"""EGNN property profile compared with the actual masked dense reference."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Batch

from molgnn.data import MolecularData
from molgnn.models.egnn_2021.profiles import EGNN_PROFILES, MeanDeviationObjective
from molgnn.tasks import RegressionTaskAdapter
from molgnn.transforms.base import TransformError
from molgnn.transforms.egnn import add_egnn_qm9_inputs

_ROOT = (
    Path(__file__).resolve().parents[2]
    / "artifacts/refactor_fidelity_20261104/remote/vgsatorras__egnn"
)


def _data():
    samples = []
    for atoms, pos, y in [
        ([6, 7, 1], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], 1.0),
        ([8, 9], [[0.0, 0.0, 0.0], [1.0, 0.2, -1.1]], 3.0),
        ([1], [[1.0, 1.0, 1.0]], 8.0),
    ]:
        samples.append(
            add_egnn_qm9_inputs(
                MolecularData(
                    x=torch.rand(len(atoms), 153),
                    atomic_number=torch.tensor(atoms),
                    pos=torch.tensor(pos),
                    y=torch.tensor([[y]]),
                    y_mask=torch.tensor([[True]]),
                )
            )
        )
    return samples


def _reference(source_module, monkeypatch):
    if not _ROOT.exists():
        pytest.skip("Requires the pinned vgsatorras/egnn source snapshot")
    for name, digest in EGNN_PROFILES[0].source_files.items():
        assert hashlib.sha256((_ROOT / name).read_bytes()).hexdigest() == digest
    import sys

    monkeypatch.setitem(sys.modules, "models", SimpleNamespace())
    source_module(_ROOT / "models" / "gcl.py", "models.gcl")
    return source_module(_ROOT / "qm9" / "models.py", "qm9_models"), source_module(
        _ROOT / "qm9" / "utils.py", "qm9_utils"
    )


@pytest.mark.parametrize("node_attr", [False, True])
def test_property_output_and_gradient_matches_padding_and_masks(
    node_attr, source_module, monkeypatch
):
    models, utils = _reference(source_module, monkeypatch)
    source = models.EGNN(15, 0, 16, n_layers=3, attention=True, node_attr=node_attr)
    model = EGNN_PROFILES[0].factory(
        num_targets=1, hidden_dim=16, n_layers=3, node_attr=node_attr
    )
    model.load_state_dict({**model.state_dict(), **source.state_dict()}, strict=True)
    assert set(dict(model.named_parameters())) == set(dict(source.named_parameters()))
    assert not any("coord_mlp" in key for key in model.state_dict())
    graphs = _data()
    batch = Batch.from_data_list(graphs)
    model.fit_training_statistics((sample, sample.y) for sample in graphs)
    labels = batch.y
    mean = labels.mean()
    mad = (labels - mean).abs().mean()
    torch.testing.assert_close(model.mean, mean.view(1))
    torch.testing.assert_close(model.mad, mad.view(1))

    numbers = torch.nn.utils.rnn.pad_sequence(
        [item.atomic_number for item in graphs], batch_first=True
    )
    pos = torch.nn.utils.rnn.pad_sequence(
        [item.pos for item in graphs], batch_first=True
    )
    mask = numbers != 0
    categories = (numbers[:, :, None] == torch.tensor([1, 6, 7, 8, 9])).float()
    features = utils.preprocess_input(categories, numbers.float(), 2, 9, "cpu")
    torch.testing.assert_close(batch.egnn_features, features[mask])
    edges = utils.get_adj_matrix(3, 3, "cpu")
    included = mask[:, :, None] & mask[:, None, :] & ~torch.eye(3, dtype=torch.bool)
    prediction = source(
        features.flatten(0, 1),
        pos.flatten(0, 1),
        edges,
        None,
        mask.reshape(-1, 1),
        included.reshape(-1, 1),
        3,
    )
    training = model.forward_training(batch)
    torch.testing.assert_close(training.prediction, mean + mad * prediction[:, None])
    expected = (prediction[:, None] - (labels - mean) / mad).abs().mean()
    actual = MeanDeviationObjective()(
        training, labels, batch.y_mask, RegressionTaskAdapter()
    )
    torch.testing.assert_close(actual.loss, expected)
    expected.backward()
    actual.loss.backward()
    for name, value in model.named_parameters():
        torch.testing.assert_close(
            value.grad, dict(source.named_parameters())[name].grad
        )
    reflected = batch.clone()
    reflected.pos = batch.pos.flip(-1) + torch.tensor([5.0, -1.0, 2.0])
    torch.testing.assert_close(model(reflected), training.prediction)
    assert torch.equal(batch.pos, pos[mask])


def test_qm9_rejects_unknown_elements_and_degenerate_training_scale():
    samples = _data()
    model = EGNN_PROFILES[0].factory(num_targets=1, hidden_dim=8, n_layers=1)
    with pytest.raises(ValueError, match="deviation"):
        model.fit_training_statistics([(samples[0], samples[0].y)])
    samples[0].atomic_number[0] = 17
    with pytest.raises(TransformError, match="only H"):
        add_egnn_qm9_inputs(samples[0])
