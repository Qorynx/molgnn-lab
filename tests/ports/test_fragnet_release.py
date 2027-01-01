"""Four graph and checkpoint oracles for EXP1s."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from rdkit import Chem
from torch_geometric.data import Batch
from torch_geometric.utils import softmax

from molgnn.featurizer import featurize_smiles
from molgnn.geometry import ensure_sample_geometry
from molgnn.models.fragnet_2026.exp1s import add_exp1s
from molgnn.models.fragnet_2026.pretraining import ExpPretraining, geometry_targets
from molgnn.models.fragnet_2026.profiles import (
    FRAGNET_PROFILES,
    ExpFineTune,
    load_exp1s_state,
)
from molgnn.transforms.base import TransformError

_PRETRAINED = "fragnet/exps/pt/unimol_exp1s4/pt.pt"
_LIPO = "fragnet/exps/ft/lipo/fragnet_hpdl_exp1s_pt4_30/ft_100.pt"
_EXAMPLES = (
    "CC",
    "CCOC",
    "CCOC(=O)NCC",
    "CC.[Na+]",
    "F/C=C/F",
    "C[C@@H](O)N",
    "[H][H]",
)


@pytest.fixture
def legacy(legacy_source, source_module, monkeypatch, scatter_compat):
    parent = legacy_source("FragNet-master", FRAGNET_PROFILES[0])
    root = parent / "fragnet"
    monkeypatch.setattr(
        sys.modules["torch_scatter"], "scatter_softmax", softmax, raising=False
    )
    # lmdb only serves dataset storage, outside the graph construction call.
    monkeypatch.setitem(sys.modules, "lmdb", ModuleType("lmdb"))
    for module in ("fragnet", "fragnet.dataset", "fragnet.model", "fragnet.model.gat"):
        monkeypatch.setitem(sys.modules, module, ModuleType(module))
    for name in ("feature_utils", "features", "utils", "fragments", "data"):
        data = source_module(root / "dataset" / f"{name}.py", f"fragnet.dataset.{name}")
    network = source_module(root / "model/gat/gat2.py", "fragnet.model.gat.gat2")
    pretrain = source_module(
        root / "model/gat/pretrain_heads.py", "fragnet.model.gat.pretrain_heads"
    )
    train = source_module(
        root / "train/pretrain/pretrain_utils.py", "fragnet.pretrainer"
    )
    return SimpleNamespace(
        parent=parent, data=data, network=network, pretrain=pretrain, train=train
    )


def _sample(smiles, index=0):
    canonical = featurize_smiles(
        smiles, targets=[float(index)], target_mask=[True], sample_id=index
    )
    geometry, _ = ensure_sample_geometry(canonical)
    return add_exp1s(geometry)


def _oracle_sample(builder, sample):
    molecule = Chem.AddHs(Chem.MolFromSmiles(sample.smiles))
    conformer = Chem.Conformer(molecule.GetNumAtoms())
    for index, point in enumerate(sample.pos.tolist()):
        conformer.SetAtomPosition(index, point)
    molecule.AddConformer(conformer)
    return builder.create_data_point(
        (
            sample.smiles,
            sample.y.flatten().tolist(),
            molecule,
            molecule.GetConformer(),
            "brics",
        )
    )


def _batches(legacy):
    builder = legacy.data.CreateData("exp1s", add_dhangles=True)
    samples = [_sample(smiles, index) for index, smiles in enumerate(_EXAMPLES)]
    reference = [_oracle_sample(builder, sample) for sample in samples]
    return Batch.from_data_list(samples), legacy.data.collate_fn_pt(reference)


def test_directed_and_virtual_connections():
    singleton = _sample("CC")
    assert singleton.frag_connection_features.tolist() == [[0, 0, 0, 0, 1, 0]]
    assert singleton.edge_index_fbonds.tolist() == [[0], [0]]
    single_cut = _sample("CCOC")
    assert single_cut.frag_index.size(1) == 2
    assert single_cut.edge_index_fbonds.tolist() == [[0, 1], [1, 0]]
    salt = _sample("CC.[Na+]")
    assert salt.frag_connection_features[:, 5].all()
    with pytest.raises(TransformError, match="bonded"):
        _sample("[Na+]")


def test_source_graphs(legacy):
    batch, oracle = _batches(legacy)
    names = {
        "x_atoms": "x",
        "atom_to_frag_ids": "atom_to_fragment",
        "node_features_bonds": "edge_attr",
        "node_features_fbonds": "frag_connection_features",
        "cnx_attr": "frag_connection_features",
    }
    for key, expected in oracle.items():
        if key not in {"y", "bnd_lngth", "bnd_angl", "dh_angl"}:
            actual = getattr(batch, names.get(key, key))
            torch.testing.assert_close(actual, expected, msg=key)
    for actual, key in zip(
        geometry_targets(batch), ("bnd_lngth", "bnd_angl", "dh_angl"), strict=True
    ):
        torch.testing.assert_close(actual, oracle[key])
    wrong = batch.clone()
    wrong.edge_index_fbonds[1, 0] = wrong.frag_connection_features.size(0) - 1
    with pytest.raises(ValueError, match="graph"):
        ExpFineTune(1)(wrong)


def _active_gradients(model, reference):
    parameters = dict(reference.named_parameters())
    for key, value in model.named_parameters():
        original = (
            "pretrain." + key
            if key.startswith("layers.")
            else key.replace("head_predictor.", "fthead.predictor.")
        )
        torch.testing.assert_close(
            value.grad, parameters[original].grad, rtol=2e-4, atol=2e-5, msg=original
        )


def test_lipo_release(legacy):
    batch, oracle = _batches(legacy)
    checkpoint = legacy.parent / _LIPO
    import hashlib

    assert (
        hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        == "ef5122e77540312226c4b44832c7adb5b47f8232b67797b7da8d7080c5c517f1"
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    reference = legacy.network.FragNetFineTune(
        h1=640, h2=1408, h3=1472, h4=1792, act="relu", drop_ratio=0.0
    ).eval()
    reference.load_state_dict(state, strict=True)
    model = ExpFineTune(1, **FRAGNET_PROFILES[3].parameters).eval()
    assert load_exp1s_state(model, state) == len(model.state_dict())
    for original, ported in zip(
        reference.pretrain(oracle), model.encode(batch)[:4], strict=True
    ):
        torch.testing.assert_close(original, ported, atol=2e-5, rtol=3e-5)
    result = model(batch)
    expected = reference(oracle)
    torch.testing.assert_close(result, expected)
    (expected.flatten() - oracle["y"]).square().mean().backward()
    (result - batch.y).square().mean().backward()
    _active_gradients(model, reference)
    with pytest.raises(ValueError, match="Invalid"):
        load_exp1s_state(
            model, {**state, "fthead.predictor.4.bias": torch.tensor([float("nan")])}
        )


def test_pretrained_transfer_and_training_step(legacy):
    batch, oracle = _batches(legacy)
    checkpoint = legacy.parent / _PRETRAINED
    reference = legacy.pretrain.FragNetPreTrain(edge_features=17, drop_ratio=0.2).eval()
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    reference.load_state_dict(state, strict=True)
    model = ExpPretraining().eval()
    load_exp1s_state(model, state)
    torch.testing.assert_close(model(batch), reference(oracle), atol=2e-5, rtol=2e-4)
    finetune = ExpFineTune(
        1, pretrained_checkpoint=checkpoint, **FRAGNET_PROFILES[0].parameters
    ).eval()
    torch.testing.assert_close(
        finetune.encode(batch)[:4], reference.pretrain(oracle), atol=2e-5, rtol=2e-4
    )
    trainer = legacy.train.Trainer(torch.nn.MSELoss())

    class OneBatch(list):
        dataset = (None,)

    torch.manual_seed(123)
    expected = trainer.train(
        reference,
        OneBatch([oracle]),
        torch.optim.Adam(reference.parameters(), lr=1e-4),
        "cpu",
    )
    torch.manual_seed(123)
    model.train()
    loss = model.source_loss(batch, batch.y.flatten())
    torch.testing.assert_close(loss, torch.tensor(expected), atol=2e-5, rtol=2e-5)
    loss.backward()
    assert model.head.bl_reduce_layer.weight.grad is None
    _active_gradients(model, reference)
    torch.optim.Adam(model.parameters(), lr=1e-4).step()
    torch.testing.assert_close(
        model.eval()(batch), reference.eval()(oracle), atol=1e-4, rtol=2e-4
    )
