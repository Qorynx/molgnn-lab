"""OCP aperiodic PaiNN oracle, including source layers, graph and sequential calibration."""

import sys
from functools import wraps
from types import ModuleType, SimpleNamespace

import pytest
import torch
from release_components import definitions
from torch_geometric.data import Batch

from molgnn.data import MolecularData
from molgnn.models.ewaldmp_2023.ocp import (
    OCPPaiNNEwald,
    ReleasedOCPPaiNNEwald,
    add_ewald_ocp_inputs,
    svd_frame,
)
from molgnn.models.ewaldmp_2023.profiles import EWALD_PROFILES
from molgnn.transforms.base import TransformError


@pytest.fixture
def ocp_reference(monkeypatch, legacy_source, pyg_extensions):
    root = legacy_source("EwaldMP", EWALD_PROFILES[0])
    path = root / "ocpmodels"
    for name, directory in (("ocpmodels", path), ("ocpmodels.models", path / "models")):
        package = ModuleType(name)
        package.__path__ = [str(directory)]
        monkeypatch.setitem(sys.modules, name, package)

    from ocpmodels.models.gemnet.layers.radial_basis import RadialBasis

    operations = pyg_extensions[0]
    utils = definitions(
        path / "common/utils.py",
        "compute_neighbors conditional_grad get_k_index_product_set get_k_voxel_grid pos_svd_frame",
        torch=torch,
        wraps=wraps,
        RadialBasis=RadialBasis,
        segment_coo=operations.segment_coo,
        segment_csr=operations.segment_csr,
    )
    for symbol in ("radius_graph_pbc", "get_pbc_distances", "x_to_k_cell"):
        setattr(utils, symbol, None)
    monkeypatch.setitem(sys.modules, "ocpmodels.common.utils", utils)
    registry = SimpleNamespace(register_model=lambda _: lambda model: model)
    monkeypatch.setitem(
        sys.modules, "ocpmodels.common.registry", SimpleNamespace(registry=registry)
    )
    from ocpmodels.models.painn.painn import PaiNN

    factors = torch.load(
        root / "scaling_factors_oe62/painn_ewald.pt",
        map_location="cpu",
        weights_only=True,
    )
    return PaiNN, factors, utils


def _sample(numbers, coordinates):
    data = MolecularData(
        x=torch.zeros(len(numbers), 3),
        atomic_number=torch.tensor(numbers),
        pos=torch.tensor(coordinates, dtype=torch.float),
        natoms=torch.tensor([len(numbers)]),
    )
    return add_ewald_ocp_inputs(data)


def _examples():
    return [
        _sample(
            [6, 8, 1, 7, 9],
            [
                [0.1, 0.4, 0.3],
                [-1.0, -0.2, 0.5],
                [0.2, 1.0, 0.5],
                [2.0, 1.0, 0.2],
                [6.7, 0.0, 0.0],
            ],
        ),
        _sample(
            [6, 8, 1, 1],
            [[-0.2, 0.3, -0.1], [0.5, 1.0, 0.2], [-0.1, 1.0, 1.8], [0.2, 0.3, 0.1]],
        ),
    ]


def test_strict_neighbor_limit():
    with pytest.raises(TransformError, match="within 6"):
        _sample([6, 8], [[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    with pytest.raises(TransformError, match="50"):
        _sample([1] * 52, [[float(i) / 100, 0.0, 0.0] for i in range(52)])
    assert _sample(
        [1, 1], [[0.0, 0.0, 0.0], [5.99, 0.0, 0.0]]
    ).ewald_edge_index.tolist() == [[0, 1], [1, 0]]


def test_train_calibration_rotation_and_rollback():
    torch.manual_seed(51)
    examples = _examples()
    batch = Batch.from_data_list(examples)
    model = OCPPaiNNEwald(1, hidden_channels=12, num_layers=2, num_k_rbf=16, num_rbf=12)
    with pytest.raises(ValueError, match="training split"):
        model(batch)
    rng = torch.random.get_rng_state()
    model.calibrate(examples, 2)
    assert torch.equal(torch.random.get_rng_state(), rng)
    values = model(batch)
    individual = torch.cat(
        [model(Batch.from_data_list([sample])) for sample in examples]
    )
    torch.testing.assert_close(values, individual, atol=2e-5, rtol=1e-5)
    rotation = torch.linalg.qr(torch.randn(3, 3)).Q
    moved = batch.clone()
    moved.pos = moved.pos @ rotation + 10.0
    torch.testing.assert_close(model(moved), values, atol=2e-4, rtol=1e-4)
    assert all(float(scale.value) != 1 for scale in model.scales)
    with pytest.raises(ValueError, match="variance"):
        model.calibrate([_sample([1, 1], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])], 1)
    torch.testing.assert_close(model(batch), values)
    assert model.training
    for coords in (
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]],
    ):
        degenerate = Batch.from_data_list([_sample([6] * len(coords), coords)])
        degenerate.pos.requires_grad_()
        gradient = torch.autograd.grad(model(degenerate).sum(), degenerate.pos)[0]
        assert torch.isfinite(gradient).all()


def _reference_inputs(batch):
    data = batch.clone()
    data.atomic_numbers = data.atomic_number
    return data


@pytest.mark.parametrize("released", [False, True])
def test_ocp_source_predictions_and_derivatives(ocp_reference, released):
    source, factors, utils = ocp_reference
    examples = _examples()
    batch = Batch.from_data_list(examples)
    original = _reference_inputs(batch)
    settings = dict(EWALD_PROFILES[0].parameters)
    if not released:
        settings.update(hidden_channels=16, num_layers=2, num_rbf=12, num_k_rbf=24)
    ewald = {
        key: settings.pop(key)
        for key in (
            "k_cutoff",
            "delta_k",
            "num_k_rbf",
            "downprojection_size",
            "num_hidden",
        )
    }
    torch.manual_seed(42)
    reference = source(
        None,
        None,
        1,
        ewald_hyperparams=ewald,
        **settings,
        regress_forces=False,
        use_pbc=False,
        scale_file=factors if released else None,
    )
    torch.manual_seed(42)
    factory = ReleasedOCPPaiNNEwald if released else OCPPaiNNEwald
    local = factory(1, **settings, **ewald)
    assert torch.equal(local.k_grid, reference.k_grid)
    torch.testing.assert_close(local.k_rbf_values, reference.k_rbf_values)
    assert torch.equal(
        reference.generate_graph_values(original)[0], batch.ewald_edge_index
    )
    torch.testing.assert_close(
        svd_frame(batch.pos, batch.ptr), utils.pos_svd_frame(original)
    )
    if not released:
        local.calibrate(examples, 2)
        for index, scale in enumerate(local.scales):
            release_scale = getattr(reference, f"upd_out_scalar_scale_{index}")
            with release_scale.fit_context_():
                reference(original)
                release_scale.fit_()
            torch.testing.assert_close(
                scale.value, release_scale.scale_factor, atol=3e-6, rtol=2e-5
            )
    expected_weights = [
        parameter for parameter in reference.parameters() if parameter.requires_grad
    ]
    for actual, expected in zip(local.parameters(), expected_weights, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-6)
    traces = ([], [])
    for network, trace in zip((reference, local), traces, strict=True):
        for layer in (*network.message_layers, *network.update_layers):
            layer.register_forward_hook(
                lambda module, args, out, trace=trace: trace.extend(out)
            )
    expected = reference(original)
    batch.pos.requires_grad_()
    actual = local(batch).squeeze(1)
    for value, other in zip(*traces, strict=True):
        torch.testing.assert_close(value, other, atol=3e-5, rtol=8e-5)
    torch.testing.assert_close(actual, expected, atol=4e-5, rtol=2e-5)
    actual.sum().backward()
    expected.sum().backward()
    for param, source_param in zip(local.parameters(), expected_weights, strict=True):
        torch.testing.assert_close(param.grad, source_param.grad, atol=2e-4, rtol=2e-4)
    assert torch.isfinite(batch.pos.grad).all()
    if not released:
        # OCP overwrites edge lengths in-place, so use the numerical energy derivative.
        plus, minus = original.clone(), original.clone()
        plus.pos[0, 1] += 1e-3
        minus.pos[0, 1] -= 1e-3
        numerical = (reference(plus).sum() - reference(minus).sum()) / 0.002
        torch.testing.assert_close(
            batch.pos.grad[0, 1], numerical, atol=0.01, rtol=0.01
        )
