"""Compare the public GEM profiles with both released Paddle encoders and GeoPred."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from molgnn.config import TrainingConfig
from molgnn.dataset import DatasetError, PreparedDataset, build_dataloaders
from molgnn.featurizer import featurize_smiles
from molgnn.methods import select_method_profile
from molgnn.models.base import ModelTrainingOutput
from molgnn.models.chemrl_gem_2022 import (
    ChemRLGEM,
    ChemRLGEMPretrainer,
    prepare_pretraining_batch,
)
from molgnn.models.chemrl_gem_2022.checkpoint import _read_paddle_state
from molgnn.models.chemrl_gem_2022.profiles import GEM_PROFILES
from molgnn.models.registration import register_builtin_models
from molgnn.recipes import build_optimizer
from molgnn.registry import (
    BuildContext,
    RegistryError,
    build_model,
    get_model_spec,
    resolve_initialization,
)
from molgnn.splits import SplitIndices
from molgnn.tasks import (
    BinaryClassificationTaskAdapter,
    RegressionTaskAdapter,
    TargetScalerState,
)
from molgnn.transforms import get_graph_transform, register_builtin_transforms

_SMILES = (
    "CCO",
    "C[C@H](N)C(=O)O",
    "F/C=C/F",
    "c1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "C",
)
_LABELS = torch.tensor(
    [[1.0, -1.0], [-1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 1.0], [1.0, -1.0]]
)
_SCALE = TargetScalerState(torch.tensor([0.12, -0.25]), torch.tensor([0.5, 1.6]))
_CONTEXT = BuildContext(153, 14, 2)


def _spec(index):
    register_builtin_models()
    register_builtin_transforms()
    return select_method_profile(get_model_spec("chemrl_gem"), GEM_PROFILES[index].name)


def _samples(smiles=_SMILES):
    transform = get_graph_transform(_spec(0).graph_transform_name)
    return [
        transform(
            featurize_smiles(smi, targets=[0.0], target_mask=[True], sample_id=index)
        )
        for index, smi in enumerate(smiles)
    ]


def test_geometry_targets_and_masks_do_not_mutate_inputs():
    samples = _samples()
    batch = Batch.from_data_list(samples)
    angles = batch.chemrl_gem_bond_angle.clone()
    nodes = batch.ptr[:-1]
    original, masked, targets = prepare_pretraining_batch(batch, target_nodes=nodes)
    assert targets["Fg_label"].shape == (len(samples), 494)
    assert samples[2].chemrl_gem_bond_attr[0, 0] != 1
    assert samples[0].chemrl_gem_atom_attr[0, 2] == 2
    assert torch.equal(batch.chemrl_gem_bond_angle, angles)
    assert torch.equal(original.chemrl_gem_bond_angle, masked.chemrl_gem_bond_angle)
    assert not torch.equal(original.chemrl_gem_bond_angle, angles)
    assert not masked.chemrl_gem_atom_attr[:2].any()
    assert masked.chemrl_gem_atom_attr[2].all()
    assert not (targets["Ba_node_i"] == targets["Ba_node_k"]).any()
    assert targets["Ad_node_i"].numel() == sum(
        sample.num_nodes**2 for sample in samples
    )
    model = ChemRLGEMPretrainer(embed_dim=8, layer_num=2, hidden_size=16)
    for data in [batch, Batch.from_data_list(samples[-1:])]:
        parts = model(data, generator=torch.Generator().manual_seed(33))
        assert torch.isfinite(parts["loss"]) and len(parts) == 6
        parts["loss"].backward()


def test_profiles_and_partial_batch_rule():
    assert [p.training["batch_size"] for p in GEM_PROFILES] == [32, 128, 32, 30, 256]
    for index, profile in enumerate(GEM_PROFILES):
        assert profile.training["min_batch_fraction"] == 0.5
        assert (
            profile.training["epochs"] == 100 and profile.training["patience"] is None
        )
        assert (
            profile.parameters["dropout"]
            == profile.parameters["head_dropout"]
            == (0.2 if index < 2 else 0.1)
        )
        assert profile.training["learning_rate_overrides"]["encoder."] == 0.001
        with pytest.raises(RegistryError, match="requires pretrained_variant"):
            build_model(_spec(index), {"pretrained_variant": "none"}, _CONTEXT)
    samples = _samples(["C"])
    for n, expected in ((1, 0), (2, 1), (4, 1), (5, 1), (6, 2)):
        dataset = PreparedDataset(tuple(samples * (n + 2)))
        splits = SplitIndices(tuple(range(n)), (n,), (n + 1,))
        if not expected:
            with pytest.raises(DatasetError, match="leaves no minibatch"):
                build_dataloaders(dataset, splits, 4, 0, min_batch_fraction=0.5)
            continue
        loaders = build_dataloaders(dataset, splits, 4, 0, min_batch_fraction=0.5)
        assert len(list(loaders.train)) == expected
        assert sum(x.num_graphs for x in loaders.train_eval) == n
        assert len(loaders.validation) == len(loaders.test) == 1


@pytest.fixture(scope="module")
def snapshots(tmp_path_factory):
    packages = os.environ.get("MOLGNN_GEM_ORACLE")
    root = os.environ.get("MOLGNN_LEGACY_ROOT")
    if not packages or not root:
        pytest.skip(
            "Supply MOLGNN_GEM_ORACLE and MOLGNN_LEGACY_ROOT for the Paddle 2.6.2 reference"
        )
    import hashlib

    source = Path(root).resolve() / "PaddleHelix"
    for name, digest in GEM_PROFILES[0].source_files.items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == digest, name
    work = tmp_path_factory.mktemp("gem")
    samples = _samples()
    np.savez(
        work / "inputs.npz",
        smiles=np.array(_SMILES),
        labels=_LABELS.numpy(),
        mean=_SCALE.mean.numpy(),
        std=_SCALE.scale.numpy(),
        **{f"pos_{index}": sample.pos.numpy() for index, sample in enumerate(samples)},
    )
    for key, index in (("class", 0), ("regr", 2)):
        spec = _spec(index)
        info = resolve_initialization(spec, spec.default_parameters)
        assert info["pretrained_weights_verified"]
        raw = _read_paddle_state(Path(info["requested_checkpoint"]))
        assert len(raw) == 164
        np.savez(work / (key + ".npz"), **raw)
    script = Path(__file__).with_name("gem_paddle.py")
    subprocess.run(
        [sys.executable, script, Path(packages).resolve(), source, work],
        check=True,
        timeout=210,
    )
    return work, Batch.from_data_list(samples)


def _assert_graph(batch, ref, prefix=""):
    for name in ChemRLGEM.required_batch_fields[:-1]:
        target = ref[prefix + name.removeprefix("chemrl_gem_")]
        actual = getattr(batch, name).numpy()
        if target.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, target, atol=3.0e-7, rtol=1.0e-7, err_msg=name
            )
        else:
            np.testing.assert_array_equal(actual, target, err_msg=name)


def _reference(model, ref, group):
    state = {}
    for key, value in model.named_parameters():
        name = group + "_" + key.replace("encoder.", "compound_encoder.", 1)
        if name in ref:
            param = torch.from_numpy(ref[name])
            if value.ndim == 2 and "embed_list" not in key:
                param = param.t()
            state[key] = param
    return state


def _head(model, ref):
    head = _reference(model, ref, "head")
    assert head.keys() == {
        name for name, _ in model.named_parameters() if not name.startswith("encoder.")
    }
    model.load_state_dict({**model.state_dict(), **head})


def _check_gradients(model, ref):
    expected = _reference(model, ref, "grad")
    actual = {
        name: p.grad for name, p in model.named_parameters() if p.grad is not None
    }
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        torch.testing.assert_close(
            value,
            expected[name],
            rtol=2e-3,
            atol=8e-6,
            msg=lambda msg, name=name: name + " " + msg,
        )


@pytest.mark.parametrize("variant,index", [("class", 0), ("regr", 2)])
def test_checkpoint_states_objective_and_step(snapshots, variant, index):
    work, batch = snapshots
    spec = _spec(index)
    params = {"head_layers": 3} if index else {}
    model = build_model(spec, params, _CONTEXT).eval()
    assert model.checkpoint_info["tensor_count"] == 164
    training = TrainingConfig(
        monitor="val_loss",
        monitor_mode="min",
        device="cpu",
        num_workers=0,
        **GEM_PROFILES[index].training,
    )
    if index:
        training = replace(
            training, learning_rate=0.004, learning_rate_overrides={"encoder.": 0.0004}
        )
    optimizer = build_optimizer(model, training)
    with np.load(work / (variant + "_out.npz"), allow_pickle=False) as ref:
        _assert_graph(batch, ref)
        _head(model, ref)
        states = model.encoder(
            *(getattr(batch, name) for name in ChemRLGEM.required_batch_fields)
        )
        for n, value in enumerate(states):
            torch.testing.assert_close(
                value, torch.from_numpy(ref[f"state_{n}"]), rtol=3e-4, atol=4.0e-5
            )
        output = model(batch)
        prediction = output if index else output.sigmoid()
        torch.testing.assert_close(
            prediction, torch.from_numpy(ref["prediction"]), rtol=1e-4, atol=2.0e-6
        )
        labels = _LABELS if index else (_LABELS + 1) / 2
        mask = torch.ones_like(labels, dtype=torch.bool) if index else _LABELS != 0
        adapter = (
            RegressionTaskAdapter(_SCALE, loss_name="mae")
            if index
            else BinaryClassificationTaskAdapter()
        )
        objective = GEM_PROFILES[index].objective.fit({})
        loss = objective(ModelTrainingOutput(output), labels, mask, adapter).loss
        torch.testing.assert_close(
            loss, torch.from_numpy(ref["loss"]), rtol=1e-5, atol=1.0e-6
        )
        loss.backward()
        _check_gradients(model, ref)
        # Isolate Adam's epsilon and parameter groups from float32 differences
        # in gradients as small as 1e-9, whose sign can change in a reduction.
        for name, gradient in _reference(model, ref, "grad").items():
            model.get_parameter(name).grad = gradient.contiguous()
        optimizer.step()
        updated = _reference(model, ref, "updated")
        assert set(updated) == set(model.state_dict())
        for name, value in model.named_parameters():
            torch.testing.assert_close(
                value,
                updated[name],
                rtol=1e-6,
                atol=2.0e-7,
                msg=lambda msg, name=name: name + " " + msg,
            )


def test_pretraining_two_views_five_objectives(snapshots):
    work, batch = snapshots
    model = ChemRLGEMPretrainer().eval()
    model.encoder.load_state_dict(
        build_model(_spec(0), {}, _CONTEXT).encoder.state_dict()
    )
    with np.load(work / "pretrain_out.npz", allow_pickle=False) as ref:
        original, masked, targets = prepare_pretraining_batch(
            batch, target_nodes=torch.from_numpy(ref["Cm_node_i"])
        )
        _assert_graph(original, ref)
        _assert_graph(masked, ref, "masked_")
        for name, value in targets.items():
            np.testing.assert_allclose(
                value.numpy(), ref[name], atol=1e-6, rtol=1.0e-6, err_msg=name
            )
        _head(model, ref)
        losses = model(original, targets, masked_batch=masked)
        for name, value in losses.items():
            torch.testing.assert_close(
                value, torch.from_numpy(ref[name]), rtol=1e-5, atol=2.0e-6
            )
        losses["loss"].backward()
        _check_gradients(model, ref)
