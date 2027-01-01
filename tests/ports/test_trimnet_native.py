import pytest
import torch
from rdkit import Chem
from torch_geometric.data import Batch
from torch_geometric.transforms import Distance

from molgnn.featurizer import featurize_smiles
from molgnn.geometry import ensure_sample_geometry, explicit_hydrogen_geometry
from molgnn.models.trimnet_2020.features import add_trimnet_drug, add_trimnet_quantum
from molgnn.models.trimnet_2020.profiles import TRIMNET_PROFILES
from molgnn.tasks import BinaryClassificationTaskAdapter


def _sample(smiles, index=1):
    return featurize_smiles(smiles, targets=[0.0], target_mask=[True], sample_id=index)


def _reference(legacy_source, source_module, quantum):
    root = legacy_source("TrimNet-master", TRIMNET_PROFILES[int(quantum)])
    path = root / ("trimnet_quantum/src" if quantum else "trimnet_drug/source")
    utils = source_module(path / "utils.py", "utils")
    dataset = source_module(path / "dataset.py", "trimnet_data")
    model = source_module(path / "model.py", "trimnet_model")
    return utils, dataset, model


def _original_graph(data, utils, dataset, quantum):
    molecule = Chem.MolFromSmiles(data.smiles)
    if not quantum:
        return dataset.MultiDataset.mol2graph(None, molecule)
    geometry, _ = ensure_sample_geometry(data)
    molecule, positions = explicit_hydrogen_geometry(geometry, molecule)
    conformer = Chem.Conformer(len(positions))
    for index, row in enumerate(positions.tolist()):
        conformer.SetAtomPosition(index, row)
    molecule.AddConformer(conformer)
    reader = dataset.QM9Dataset.__new__(dataset.QM9Dataset)
    source = reader.mol2graph(molecule)
    return Distance(norm=True)(utils.Complete()(source))


def _drug_loss(source, output, profile):
    labels = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    mask = torch.tensor([[True, True], [True, False], [True, True]])
    counts = [(7, 3), (5, 8)]
    support = {
        str(index): {"negative_train_labels": neg, "positive_train_labels": pos}
        for index, (neg, pos) in enumerate(counts)
    }
    result = profile.objective.fit(support)(
        output, labels, mask, BinaryClassificationTaskAdapter()
    )
    paired = source.view(-1, 2, 2)
    torch.testing.assert_close(output.components["class_logits"], paired)
    torch.testing.assert_close(output.prediction.sigmoid(), paired.softmax(-1)[:, :, 1])
    expected = 0.0
    for index, (neg, pos) in enumerate(counts):
        weights = torch.tensor([(neg + pos) / neg, (neg + pos) / pos])
        observed = mask[:, index]
        expected += torch.nn.CrossEntropyLoss(weight=weights)(
            paired[observed, index], labels[observed, index].long()
        )
    return expected, result.loss


@pytest.mark.parametrize("quantum", [False, True])
def test_upstream_graph_model_gradient_and_update(
    quantum, legacy_source, source_module
):
    utils, dataset, model = _reference(legacy_source, source_module, quantum)
    profile = TRIMNET_PROFILES[int(quantum)]
    transform = add_trimnet_quantum if quantum else add_trimnet_drug
    samples = [
        _sample(smiles, index)
        for index, smiles in enumerate(("C[C@@H](F)O", "c1ccccc1", "C/C=C/C"))
    ]
    expected = Batch.from_data_list(
        [_original_graph(data, utils, dataset, quantum) for data in samples]
    )
    actual = Batch.from_data_list([transform(data) for data in samples])
    for name in ("x", "edge_index", "edge_attr", "batch"):
        torch.testing.assert_close(actual["trimnet_" + name], expected[name])
    torch.manual_seed(47)
    original = (
        model.TrimNet(20, 16)
        if quantum
        else model.TrimNet(39, 10, dropout=0.2, outdim=4)
    )
    torch.manual_seed(47)
    local = profile.factory(1 if quantum else 2, **profile.parameters)
    parameters = list(zip(original.parameters(), local.parameters(), strict=True))
    for ref, param in parameters:
        torch.testing.assert_close(ref, param, rtol=0.0, atol=0.0)
    torch.manual_seed(124)
    source = original(expected)
    torch.manual_seed(124)
    output = local.forward_training(actual)
    if quantum:
        torch.testing.assert_close(output.prediction[:, 0], source)
        loss, ours = source.abs().mean(), output.prediction.abs().mean()
    else:
        loss, ours = _drug_loss(source, output, profile)
    torch.testing.assert_close(loss, ours)
    loss.backward()
    ours.backward()
    for ref, param in parameters:
        assert ref.grad is not None
        torch.testing.assert_close(ref.grad, param.grad, atol=1e-5, rtol=1e-4)
    for instance in (original, local):
        torch.optim.Adam(
            instance.parameters(),
            lr=0.001,
            weight_decay=profile.training["weight_decay"],
        ).step()
    for ref, param in parameters:
        torch.testing.assert_close(ref, param, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("smiles", ["CCO", "C", "[Na+]"])
def test_shared_geometry_preserves_origin_and_expanded_offsets(smiles):
    data, record = ensure_sample_geometry(_sample(smiles))
    again, repeated = ensure_sample_geometry(data)
    assert repeated == record and again.geometry_is_proxy.item()
    first = add_trimnet_quantum(again)
    second = add_trimnet_quantum(_sample("CC", 2))
    batch = Batch.from_data_list([first, second])
    count = first.trimnet_x.size(0)
    assert first.trimnet_edge_index.size(1) == count * (count - 1)
    source, target = batch.trimnet_edge_index
    assert torch.equal(batch.trimnet_batch[source], batch.trimnet_batch[target])
    model = TRIMNET_PROFILES[1].factory(1)
    assert model(batch).isfinite().all()
