"""Author preset, tensor-product layout and gradients across e3nn 0.4.4 and the local runtime."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from molgnn.config import TrainingConfig
from molgnn.data import MolecularData
from molgnn.models.equiformer_2023.profiles import EQUIFORMER_PROFILES
from molgnn.recipes import build_optimizer, build_scheduler
from molgnn.transforms.equiformer import add_equiformer_inputs

pytest.importorskip("e3nn")


def _snapshot(profile, version, work):
    for key in (
        "MOLGNN_E3_044",
        "MOLGNN_PYG212",
        "MOLGNN_EQUIFORMER",
        "MOLGNN_LEGACY_ROOT",
    ):
        if not os.environ.get(key):
            pytest.skip(f"Set {key} for Equiformer source parity")
    parent = Path(os.environ["MOLGNN_LEGACY_ROOT"]) / "equiformer"
    roots = {
        "timm": Path(os.environ["MOLGNN_E3_044"]),
        "ocpmodels": Path(os.environ["MOLGNN_EQUIFORMER"]),
    }
    for filename, digest in profile.source_files.items():
        directory = roots.get(filename.split("/")[0], parent)
        assert (
            hashlib.sha256((directory / filename).read_bytes()).hexdigest() == digest
        ), filename
    script = Path(__file__).with_name("equiformer_snapshot.py")
    target = work / "reference.pt"
    subprocess.run(
        [
            sys.executable,
            "-W",
            "ignore:The TorchScript type system:UserWarning",
            str(script),
            version,
            str(target),
        ],
        timeout=300,
        check=True,
    )
    return torch.load(target, map_location="cpu", weights_only=True)


def _source_key(name):
    key = name.removeprefix("core.")
    names = (
        ("atom_embedding", "atom_embed.atom_type_lin"),
        ("edge_degree_embedding.expand", "edge_deg_embed.exp"),
        ("edge_degree_embedding.radial", "edge_deg_embed.rad"),
        ("edge_degree_embedding.project", "edge_deg_embed.proj"),
        ("norm_attention.", "norm_1.affine_"),
        ("norm_ffn.", "norm_2.affine_"),
        ("attention.", "ga."),
        ("ga.message.radial", "ga.sep_act.dtp_rad"),
        ("ga.message.linear", "ga.sep_act.lin"),
        ("ga.alpha_projection", "ga.sep_alpha"),
        ("ga.value.linear", "ga.sep_value.lin"),
        ("ga.value.dtp", "ga.sep_value.dtp"),
        ("ga.projection", "ga.proj"),
        ("ffn.first", "ffn.fctp_1"),
        ("ffn.second", "ffn.fctp_2"),
        (".shortcut.", ".ffn_shortcut."),
        ("head_first", "head.0"),
        ("head_last", "head.2"),
        ("final_norm.", "norm.affine_"),
        ("rbf.frequencies", "rbf.rbf.frequencies"),
        (".tp.tp.", ".tp."),
        (".tp.bias.", ".bias."),
    )
    for old, new in names:
        key = key.replace(old, new)
    return key


def _input(state):
    graphs = []
    for index in range(2):
        selection = state["batch"] == index
        sample = MolecularData(
            x=torch.ones(int(selection.sum()), 1),
            atomic_number=state["numbers"][selection],
            pos=state["pos"][selection],
        )
        graphs.append(add_equiformer_inputs(sample, qm9=True))
    batch = Batch.from_data_list(graphs)
    torch.testing.assert_close(batch.equiformer_edge_index, state["edges"])
    batch.pos.requires_grad_()
    return batch


def _capture(core):
    states = {}

    def register(name):
        def record(module, args, output):
            states[name] = output.detach()

        return record

    attention = core.blocks[0].attention
    for key, module in {
        "degree": core.edge_degree_embedding,
        "radial": core.rbf,
        "message": attention.message.dtp,
        "activated": attention.message.gate,
        "alpha": attention.alpha_to_heads,
        "value": attention.value_to_heads,
        "attention": attention,
        "block": core.blocks[0],
        "final": core.final_norm,
    }.items():
        module.register_forward_hook(register(key))
    return states


def _check_optimization(profile, model, source):
    training = TrainingConfig(
        monitor="val_loss",
        monitor_mode="min",
        device="cpu",
        num_workers=0,
        **profile.training,
    )
    optimizer = build_optimizer(model, training)
    if training.weight_decay:
        excluded = {
            id(p)
            for group in optimizer.param_groups
            if group["weight_decay"] == 0
            for p in group["params"]
        }
        names = {
            _source_key(name)
            for name, param in model.named_parameters()
            if id(param) in excluded
        }
        assert names == set(source["no_decay"])
        scheduler = build_scheduler(optimizer, training, steps_per_epoch=25)
        for expected in source["schedule"]:
            assert all(
                group["lr"] == pytest.approx(expected, abs=1e-12)
                for group in optimizer.param_groups
            )
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
    else:
        optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


@pytest.mark.parametrize("index,version", [(0, "l2"), (3, "bessel_l2_drop00")])
def test_source_qm9(index, version, tmp_path):
    profile = EQUIFORMER_PROFILES[index]
    reference = _snapshot(profile, version, tmp_path)
    model = profile.factory(num_targets=1, **profile.parameters).eval()
    parameters = {_source_key(name): param for name, param in model.named_parameters()}
    assert parameters.keys() == reference["weights"].keys()
    with torch.no_grad():
        for name, weight in parameters.items():
            weight.copy_(reference["weights"][name])
    states = _capture(model.core)
    batch = _input(reference)
    output = model.forward_training(batch)
    for name, actual in states.items():
        torch.testing.assert_close(
            actual,
            reference["states"][name],
            rtol=2e-4,
            atol=4e-5,
            msg=lambda s, name=name: f"{name}: {s}",
        )
    prediction = output.components["raw"]
    torch.testing.assert_close(
        prediction, reference["prediction"], rtol=2e-5, atol=1e-5
    )
    prediction.sum().backward()
    torch.testing.assert_close(
        batch.pos.grad, reference["coordinate"], rtol=3e-4, atol=5e-5
    )
    for name, weight in parameters.items():
        torch.testing.assert_close(
            weight.grad,
            reference["gradients"][name],
            rtol=4e-4,
            atol=8e-5,
            msg=lambda s, name=name: f"{name}: {s}",
        )
    if index == 3:
        refs = torch.tensor(
            [-1029.86312267, -1485.30251237, -2042.61123593, -2713.48485589]
        )
        torch.testing.assert_close(output.components["offset"][0, 0], refs.sum())
    print(
        version,
        len(parameters),
        float((prediction.detach() - reference["prediction"]).abs().max()),
        float((batch.pos.grad - reference["coordinate"]).abs().max()),
    )
    _check_optimization(profile, model, reference)
