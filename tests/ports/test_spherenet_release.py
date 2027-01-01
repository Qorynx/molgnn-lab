"""DIG release versus the three QM9 SphereNet configurations."""

import hashlib
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from release_components import definitions
from torch_geometric.data import Batch
from torch_geometric.nn import radius_graph

from molgnn.config import TrainingConfig
from molgnn.data import MolecularData
from molgnn.models.spherenet_2022.geometry import (
    compute_angles,
    compute_distances,
    compute_torsions,
)
from molgnn.models.spherenet_2022.profiles import SPHERENET_PROFILES
from molgnn.recipes import build_scheduler
from molgnn.transforms.spherenet import add_spherenet_inputs


def _graph(positions):
    sample = MolecularData(
        pos=torch.tensor(positions, dtype=torch.float32),
        num_nodes=len(positions),
        atomic_number=torch.tensor([6, 8, 1, 7, 9][: len(positions)]),
    )
    return add_spherenet_inputs(sample, dig=True)


def _source(legacy_source, source_module, monkeypatch, profile):
    saved = os.environ.get("MOLGNN_DIG")
    if not saved:
        pytest.skip("Set MOLGNN_DIG to the pinned DIG_storage directory")
    artifacts = Path(saved) / "3dgraph/qm9"
    files = dict(profile.source_files)
    digest = files.pop("DIG_storage/3dgraph/qm9/README.md")
    assert hashlib.sha256((artifacts / "README.md").read_bytes()).hexdigest() == digest
    root = legacy_source("DIG", SimpleNamespace(source_files=files)) / "dig/threedgraph"
    monkeypatch.setattr(np, "math", math, raising=False)
    geometry = source_module(root / "utils/geometric_computing.py", "dig_geo")
    geometry.device = torch.device("cpu")
    model = root / "method/spherenet"
    features = source_module(model / "features.py", "dig_features")
    features.device = torch.device("cpu")
    from torch_geometric.nn.inits import glorot_orthogonal
    from torch_scatter import scatter

    module = definitions(
        model / "spherenet.py",
        "swish emb ResidualLayer init update_e update_v update_u SphereNet",
        torch=torch,
        nn=torch.nn,
        Linear=torch.nn.Linear,
        Embedding=torch.nn.Embedding,
        glorot_orthogonal=glorot_orthogonal,
        radius_graph=radius_graph,
        scatter=scatter,
        sqrt=math.sqrt,
        xyz_to_dat=geometry.xyz_to_dat,
        dist_emb=features.dist_emb,
        angle_emb=features.angle_emb,
        torsion_emb=features.torsion_emb,
    )
    return module.SphereNet, geometry.xyz_to_dat, artifacts


def _check_geometry(batch, xyz_to_dat):
    edges = radius_graph(batch.pos, r=5.0, batch=batch.batch)
    torch.testing.assert_close(batch.spherenet_edge_index, edges)
    triplet = batch.spherenet_triplet_edge_index
    dist, angle, torsion, _, _, incoming, current = xyz_to_dat(
        batch.pos, edges, batch.num_nodes, True
    )
    torch.testing.assert_close(triplet, torch.stack((incoming, current)))
    torch.testing.assert_close(compute_distances(batch.pos, edges), dist)
    torch.testing.assert_close(compute_angles(batch.pos, edges, triplet), angle)
    actual = compute_torsions(
        batch.pos, edges, triplet, batch.spherenet_torsion_pair_index, exact_zero=True
    )
    torch.testing.assert_close(actual, torsion)


def _states(model, is_source):
    layers = (
        [model.emb, *model.update_es]
        if is_source
        else [model.psi_dist, model.psi_angle, model.psi_torsion, *model.blocks]
    )
    states = []

    def record(module, args, result):
        states.extend(result if isinstance(result, tuple) else (result,))

    for layer in layers:
        layer.register_forward_hook(record)
    return states


@pytest.mark.parametrize("preset", [0, 2])
def test_dig_weights_geometry_and_gradients(
    preset, pyg_extensions, legacy_source, source_module, monkeypatch
):
    profile = SPHERENET_PROFILES[preset]
    source, xyz_to_dat, artifacts = _source(
        legacy_source, source_module, monkeypatch, profile
    )
    torch.manual_seed(39)
    original = source(num_spherical=profile.parameters["num_spherical"])
    torch.manual_seed(39)
    model = profile.factory(num_targets=1, **profile.parameters)
    for param, expected in zip(model.parameters(), original.parameters(), strict=True):
        torch.testing.assert_close(param, expected, atol=0, rtol=0)
    if preset == 0:
        weights = artifacts / "U0_checkpoint.pt"
        assert (
            hashlib.sha256(weights.read_bytes()).hexdigest()
            == "db4ff79c86b641e62d4e564b3b3c51a8312bd51eb28ad0fddfe1f17acee0be85"
        )
        state = torch.load(weights, map_location="cpu", weights_only=True)
        assert state["scheduler_state_dict"]["step_size"] == 100
        original.load_state_dict(state["model_state_dict"])
        model.load_dig_state(state["model_state_dict"])
        with pytest.raises(ValueError, match="incompatible"):
            model.load_dig_state({})
    batch = Batch.from_data_list(
        [
            _graph(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.15, 0.0],
                    [1.0, -0.15, 0.87],
                    [0.2, -0.8, -1.1],
                    [4.91, 1.0, 0.1],
                ]
            ),
            _graph(
                [[0.0, 0.0, 0.0], [1.9, 0.1, 0.0], [0.06, 0.03, 1.8], [1.0, 2.0, 0.13]]
            ),
        ]
    )
    _check_geometry(batch, xyz_to_dat)
    other = batch.clone()
    other.z = other.atomic_number
    other.pos.requires_grad_()
    batch.pos.requires_grad_()
    ref_states = _states(original, True)
    test_states = _states(model, False)
    output, expected = model(batch), original(other)
    for test, reference in zip(test_states, ref_states, strict=True):
        torch.testing.assert_close(test, reference, atol=5e-5, rtol=2e-4)
    torch.testing.assert_close(output, expected, atol=1e-4, rtol=2e-5)
    expected.sum().backward()
    output.sum().backward()
    torch.testing.assert_close(batch.pos.grad, other.pos.grad, atol=2e-4, rtol=3e-4)
    for actual, base in zip(model.parameters(), original.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, base.grad, atol=1e-4, rtol=3e-4)
    print(
        "DIG",
        preset,
        "max differences",
        float((output - expected).abs().max().detach()),
        float((batch.pos.grad - other.pos.grad).abs().max()),
    )


def test_cutoff_and_collinear_gradient():
    graph = _graph([[0, 0, 0], [1, 0, 0], [5, 0, 0]])
    assert graph.spherenet_edge_index.tolist() == [[1, 0, 2, 1], [0, 1, 1, 2]]
    model = SPHERENET_PROFILES[0].factory(
        num_targets=1, **SPHERENET_PROFILES[0].parameters
    )
    batch = Batch.from_data_list([graph])
    batch.pos.requires_grad_()
    model(batch).sum().backward()
    assert torch.isfinite(batch.pos.grad).all()


@pytest.mark.parametrize("profile", SPHERENET_PROFILES)
def test_dig_step_is_per_epoch(profile):
    training = TrainingConfig(
        monitor="val_loss",
        monitor_mode="min",
        num_workers=0,
        device="cpu",
        **profile.training,
    )
    optimizer = torch.optim.Adam(
        [torch.nn.Parameter(torch.ones(1))], lr=training.learning_rate
    )
    schedule = build_scheduler(optimizer, training, steps_per_epoch=30)
    steps = training.scheduler_parameters["step_size"]
    for epoch in range(2 * steps + 1):
        assert optimizer.param_groups[0]["lr"] == 0.0005 * 0.5 ** (epoch // steps)
        optimizer.step()
        schedule.step()
