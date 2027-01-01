"""ViSNet-v1.0 property heads and entry point, with PyG's own QM9 references."""

import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from torch_geometric.data import Batch
from torch_geometric.datasets.qm9 import atomrefs
from torch_geometric.nn import radius_graph

from molgnn.config import TrainingConfig
from molgnn.data import MolecularData
from molgnn.models.visnet_2023.profiles import VISNET_PROFILES
from molgnn.recipes import build_optimizer, build_scheduler
from molgnn.transforms.visnet import add_visnet_inputs


@pytest.fixture
def visnet_source(monkeypatch, pyg_extensions):
    for key in ("MOLGNN_ASE", "MOLGNN_VISNET"):
        if not os.environ.get(key):
            pytest.skip(f"Set {key} for ViSNet-v1.0")
        monkeypatch.syspath_prepend(os.environ[key])
    root = Path(os.environ["MOLGNN_VISNET"])
    for filename, digest in VISNET_PROFILES[0].source_files.items():
        assert hashlib.sha256((root / filename).read_bytes()).hexdigest() == digest
    monkeypatch.setitem(
        sys.modules, "torch_cluster", SimpleNamespace(radius_graph=radius_graph)
    )
    monkeypatch.setitem(
        sys.modules,
        "pytorch_lightning.utilities",
        SimpleNamespace(rank_zero_warn=pytest.fail),
    )
    before = set(sys.modules)
    import ase.data
    from visnet.models.model import create_model
    from visnet.priors import Atomref

    assert ase.data.atomic_masses[1] > 1
    with torch.random.fork_rng(devices=[]):
        yield (
            create_model,
            Atomref,
            yaml.safe_load((root / "examples/ViSNet-QM9.yml").read_text()),
        )
    for key in set(sys.modules) - before:
        if key == "visnet" or key.startswith("visnet."):
            sys.modules.pop(key)


def _reference(target, source):
    create, prior_class, config = source
    assert config["vertex_type"] == "None" and config["standardize"] is False
    assert (config["embedding_dimension"], config["num_rbf"], config["num_layers"]) == (
        512,
        64,
        9,
    )
    config.update(embedding_dimension=32, num_layers=3, derivative=True)
    prior = None
    if target in {"mu", "r2"}:
        config["output_model"] = (
            "DipoleMoment" if target == "mu" else "ElectronicSpatialExtent"
        )
        config["prior_model"] = None
    else:
        table = torch.zeros(100, 1)
        if target != "scalar":
            index = {"u0": 7, "u": 8, "h": 9, "g": 10}[target]
            table[[1, 6, 7, 8, 9], 0] = torch.tensor(atomrefs[index])
        prior = prior_class(dataset=SimpleNamespace(get_atomref=lambda: table))
    return create(config, prior_model=prior)


def _name(key):
    renamed = key.removeprefix("representation_model.")
    if renamed.startswith("embedding."):
        return "atom_" + renamed
    if renamed.startswith("output_model."):
        renamed = renamed.replace("output_model.output_network.", "output_blocks.")
        renamed = renamed.replace("update_net.2", "update_network.1").replace(
            "update_net.", "update_network."
        )
    for old, new in (
        ("vis_mp_layers.", "blocks."),
        ("vec_out_norm.", "vector_output_norm."),
        ("out_norm.", "output_norm."),
        ("w_src_proj.", "source_vector_proj."),
        ("w_trg_proj.", "target_vector_proj."),
        (".s_proj.", ".scalar_proj."),
        (".f_proj.", ".edge_proj."),
        (".o_proj.", ".output_proj."),
        ("_proj.", "_projection."),
        ("prior_model.atomref.", "prior."),
    ):
        renamed = renamed.replace(old, new)
    return renamed


def _map(model, source, extent):
    params = {}
    for key, value in source.named_parameters():
        name = _name(key)
        if extent:
            name = name.replace("output_blocks.", "scalar_output.").replace(
                "scalar_output.2", "scalar_output.1"
            )
        params[name] = value
    assert params.keys() == dict(model.named_parameters()).keys()
    with torch.no_grad():
        for key, param in model.named_parameters():
            param.copy_(params[key])
    return params


def _sample(points):
    return add_visnet_inputs(
        MolecularData(
            atomic_number=torch.tensor([6, 1, 8, 7, 9][: len(points)]),
            pos=torch.tensor(points),
            num_nodes=len(points),
        ),
        qm9=True,
    )


def _record(layers):
    result = []

    def hook(module, args, out):
        result.append(out)

    for layer in layers:
        layer.register_forward_hook(hook)
    return result


@pytest.mark.parametrize("profile", VISNET_PROFILES, ids=lambda profile: profile.name)
def test_tag_intermediates_targets_and_forces(profile, visnet_source):
    torch.manual_seed(119)
    target = profile.parameters["property_name"]
    source = _reference(target, visnet_source)
    params = {**profile.parameters, "hidden_dim": 32, "num_layers": 3}
    model = profile.factory(num_targets=1, **params)
    reference = _map(model, source, target == "r2")
    expected_states = _record(source.representation_model.vis_mp_layers)
    actual_states = _record(model.blocks)
    batch = Batch.from_data_list(
        [
            _sample(
                [
                    [0.0, 0.25, 0.1],
                    [-1.0, 0.3, 0.8],
                    [0.01, 0.0, 2.5],
                    [0.65, 0.73, -0.3],
                    [0.2, 1.0, 0.3],
                ]
            ),
            _sample([[0.1, 0.3, 0.5], [1.0, 1.5, 1.8], [0.2, 5.0, 0.4]]),
        ]
    )
    batch.pos.requires_grad_()
    other = batch.clone()
    other.z = other.atomic_number
    edges, _, _ = source.representation_model.distance(other.pos, other.batch)
    torch.testing.assert_close(edges, batch.visnet_edge_index)
    expected, forces = source(other)
    predicted, actual_forces = model.forward_with_forces(batch)
    for left, right in zip(actual_states, expected_states, strict=True):
        torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(predicted, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(actual_forces, forces, rtol=3e-5, atol=1e-5)
    predicted.sum().backward()
    expected.sum().backward()
    for key, weight in model.named_parameters():
        torch.testing.assert_close(
            weight.grad,
            reference[key].grad,
            atol=1e-5,
            rtol=3e-5,
            msg=lambda s, key=key: f"{key} {s}",
        )
    training = TrainingConfig(
        monitor="val_loss",
        monitor_mode="min",
        device="cpu",
        num_workers=0,
        **profile.training,
    )
    optimizer = build_optimizer(model, training)
    schedule = build_scheduler(optimizer, training, steps_per_epoch=12)
    schedule.before_update()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-8)
    optimizer.step()
    for _ in range(9999):
        schedule.before_update()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)
    for _ in range(17):
        schedule.step(1.0)
    schedule.before_update()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(8e-5)
