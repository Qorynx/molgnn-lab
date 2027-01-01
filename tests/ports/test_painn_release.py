"""SchNetPack model/representation=painn + experiment=qm9_atomwise or qm9_dipole."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from release_components import definitions
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from molgnn.models.painn_2021.profiles import PAINN_PROFILES
from molgnn.tasks import RegressionTaskAdapter
from molgnn.trainer import _ema_model
from molgnn.transforms.painn import add_painn_inputs


@pytest.fixture
def installed(monkeypatch):
    for name in ("MOLGNN_PAINN_DEPS", "MOLGNN_ASE"):
        location = os.environ.get(name)
        if not location:
            pytest.skip(f"Set {name} to check the SchNetPack dependencies")
        monkeypatch.syspath_prepend(location)


def _release(root, source_module):
    from ase import Atoms
    from ase.data import atomic_masses
    from matscipy.neighbours import neighbour_list

    keys = source_module(root / "properties.py", "spk_keys")
    snn = SimpleNamespace(
        Dense=source_module(root / "nn/base.py", "spk_base").Dense,
        scatter_add=source_module(root / "nn/scatter.py", "spk_scatter").scatter_add,
        replicate_module=source_module(
            root / "nn/utils.py", "spk_utils"
        ).replicate_module,
    )
    deps = {"properties": keys, "snn": snn, "nn": nn, "F": F, "torch": torch}
    snn.build_mlp = definitions(root / "nn/blocks.py", "build_mlp", **deps).build_mlp
    heads = definitions(
        root / "atomistic/atomwise.py",
        "Atomwise DipoleMoment",
        spk=SimpleNamespace(nn=snn),
        **deps,
    )
    body = definitions(
        root / "representation/painn.py", "PaiNN PaiNNInteraction PaiNNMixing", **deps
    )
    graphs = definitions(
        root / "transform/neighborlist.py",
        "NeighborListTransform MatScipyNeighborList",
        **deps,
        Transform=nn.Module,
        Atoms=Atoms,
        msp_neighbor_list=neighbour_list,
        np=np,
    )
    center = definitions(
        root / "transform/atomistic.py",
        "SubtractCenterOfMass",
        Transform=nn.Module,
        structure=keys,
        atomic_masses=atomic_masses,
        torch=torch,
    )
    distances = definitions(
        root / "atomistic/distances.py", "PairwiseDistances", **deps
    )
    return SimpleNamespace(
        fields=keys,
        heads=heads,
        PaiNN=body.PaiNN,
        center=center.SubtractCenterOfMass(),
        graph=graphs.MatScipyNeighborList(5.0),
        distances=distances.PairwiseDistances(),
        Gaussian=source_module(root / "nn/radial.py", "spk_radial").GaussianRBF,
        Cosine=source_module(root / "nn/cutoff.py", "spk_cutoff").CosineCutoff,
    )


def _examples(release):
    samples = []
    coordinates = []
    keys = release.fields
    for elements, xyz in (
        (
            [6, 1, 7, 8],
            [[0.0, 0.1, 0.3], [1.0, 2.0, 0.4], [4.0, -0.8, 1.0], [5.2, -0.2, 2.1]],
        ),
        ([8, 1, 1], [[0.0, 0.0, 0.0], [1.0, 0.3, -0.1], [-0.4, 1.2, 0.1]]),
    ):
        numbers = torch.tensor(elements)
        pos = torch.tensor(xyz)
        sample = add_painn_inputs(
            Data(
                pos=pos,
                atomic_number=numbers,
                y_mask=torch.ones(1, 1, dtype=torch.bool),
            )
        )
        original = release.graph(
            release.center(
                {
                    keys.Z: numbers,
                    keys.R: pos.double(),
                    keys.cell: torch.zeros(3, 3, dtype=torch.double),
                    keys.pbc: torch.zeros(3),
                }
            )
        )
        pairs = torch.stack([original[keys.idx_j], original[keys.idx_i]])
        assert sorted(pairs.T.tolist()) == sorted(sample.painn_edge_index.T.tolist())
        samples.append(sample)
        coordinates.append(original[keys.R])
    batch = Batch.from_data_list(samples)
    batch.pos.requires_grad_()
    reference_pos = torch.cat(coordinates).float().requires_grad_()
    inputs = release.distances(
        {
            keys.Z: batch.atomic_number,
            keys.R: reference_pos,
            keys.idx_i: batch.painn_edge_index[1],
            keys.idx_j: batch.painn_edge_index[0],
            keys.idx_m: batch.batch,
            keys.n_atoms: torch.bincount(batch.batch),
            keys.offsets: torch.zeros(batch.painn_edge_index.size(1), 3),
        }
    )
    return samples, batch, inputs


@pytest.mark.parametrize("dipole", [False, True])
def test_atomwise_and_dipole(legacy_source, source_module, installed, dipole):
    root = legacy_source("schnetpack", PAINN_PROFILES[1]) / "src/schnetpack"
    ref = _release(root, source_module)
    samples, batch, inputs = _examples(ref)
    keys = ref.fields
    torch.manual_seed(171)
    source = ref.PaiNN(32, 3, ref.Gaussian(20, 5.0), ref.Cosine(5.0))
    if dipole:
        head = ref.heads.DipoleMoment(32, predict_magnitude=True, dipole_key="y")
    else:
        head = ref.heads.Atomwise(32)
    parameters = [*source.parameters(), *head.parameters()]
    torch.manual_seed(171)
    profile = PAINN_PROFILES[int(dipole)]
    local = profile.factory(num_targets=1, **{**profile.parameters, "hidden_dim": 32})
    for left, right in zip(parameters, local.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    positions = local._positions(batch.pos, batch.atomic_number, batch.batch, 2)
    torch.testing.assert_close(positions, inputs[keys.R])
    states = source(inputs)
    scalar, vector = local._encode(
        batch.atomic_number, positions, batch.painn_edge_index
    )
    torch.testing.assert_close(scalar, states["scalar_representation"])
    torch.testing.assert_close(vector, states["vector_representation"])
    expected = head(states)["y"][:, None]
    labels = torch.tensor([[0.81], [0.92]])
    if not dipole:
        refs = torch.stack(
            [local.reference[record.atomic_number].sum(0) for record in samples]
        )
        labels = (labels + refs).float()
        counts = inputs[keys.n_atoms][:, None]
        mean = ((labels.double() - refs) / counts).mean()
        offset = refs + counts * mean
        local.fit_training_statistics(
            (record, y[None, :]) for record, y in zip(samples, labels, strict=True)
        )
        torch.testing.assert_close(local.mean_per_atom, mean.reshape(1))
    output = local.forward_training(batch)
    target = labels if dipole else (labels.double() - offset).float()
    raw = expected if dipole else (expected.double() + offset).float()
    torch.testing.assert_close(output.prediction, raw)
    loss = profile.objective.fit({})(
        output, labels, batch.y_mask, RegressionTaskAdapter()
    ).loss
    ref_loss = F.mse_loss(expected, target)
    torch.testing.assert_close(loss, ref_loss)
    loss.backward()
    ref_loss.backward()
    for left, right in zip(parameters, local.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(
        batch.pos.grad, inputs[keys.R].grad, atol=1e-6, rtol=1e-5
    )
    optimizer = torch.optim.AdamW(local.parameters(), lr=0.0005, weight_decay=0.0)
    reference_optimizer = torch.optim.AdamW(parameters, lr=0.0005, weight_decay=0.0)
    optimizer.step()
    reference_optimizer.step()
    for left, right in zip(parameters, local.parameters(), strict=True):
        torch.testing.assert_close(left, right, atol=2e-6, rtol=1e-5)


def test_ema_schedule(installed):
    from torch_ema import ExponentialMovingAverage

    model = nn.Linear(8, 4)
    reference = ExponentialMovingAverage(model.parameters(), decay=0.995)
    local = _ema_model(model, 0.995, True)
    with torch.no_grad():
        for step in range(75):
            model.weight.fill_(step * 0.05)
            reference.update()
            local.update_parameters(model)
            torch.testing.assert_close(local.module.weight, reference.shadow_params[0])
