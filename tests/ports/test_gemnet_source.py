"""Graph, block, released weights, gradient and sequential scaling checks for both GemNet variants."""

import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from molgnn.data import MolecularData
from molgnn.models.gemnet_2021.profiles import GEMNET_Q_PROFILE, GEMNET_T_PROFILE
from molgnn.models.gemnet_2021.source_model import source_name
from molgnn.transforms.gemnet import add_gemnet_q_inputs, add_gemnet_t_inputs


@pytest.fixture(params=[GEMNET_T_PROFILE, GEMNET_Q_PROFILE], ids=["T", "Q"])
def author(request, legacy_source, pyg_extensions, monkeypatch):
    profile = request.param
    root = legacy_source("gemnet_pytorch", profile)
    monkeypatch.setattr(np, "math", math, raising=False)
    monkeypatch.setattr(np, "bool", np.bool_, raising=False)
    monkeypatch.setitem(
        sys.modules, "numba", SimpleNamespace(njit=lambda **kwargs: lambda func: func)
    )
    from gemnet.model.gemnet import GemNet
    from gemnet.model.layers.scaling import AutomaticFit
    from gemnet.training.data_container import DataContainer

    variant = "T" if profile is GEMNET_T_PROFILE else "Q"
    directory = root / "pretrained" / f"GemNet-{variant}"
    recipe = json.loads((directory / "model_kwargs.json").read_text(encoding="utf8"))
    recipe["scale_file"] = str(directory.parent / "scaling_factors.json")
    yield SimpleNamespace(
        factory=GemNet,
        profile=profile,
        directory=directory,
        recipe=recipe,
        fit=AutomaticFit,
        data=DataContainer,
        transform=add_gemnet_t_inputs if variant == "T" else add_gemnet_q_inputs,
    )
    AutomaticFit.fitting_mode = False
    AutomaticFit.reset()


def _sample(numbers, coordinates):
    return MolecularData(
        x=torch.zeros(len(numbers), 3),
        atomic_number=torch.tensor(numbers),
        pos=torch.tensor(coordinates, dtype=torch.float),
    )


def _examples():
    return [
        _sample(
            [6, 8, 1, 7, 9, 1],
            [
                [0.1, 0.4, 0.3],
                [-1.0, -0.2, 0.5],
                [0.2, 1.7, 0.5],
                [2.0, 1.0, 0.2],
                [6.7, 0.0, 0.0],
                [7.3, -0.6, 0.4],
            ],
        ),
        _sample(
            [6, 8, 1, 1],
            [[-0.2, 0.3, -0.1], [0.5, 1.0, 0.2], [-0.1, 1.0, 1.8], [0.7, -0.4, 0.5]],
        ),
    ]


def _inputs(author, tmp_path):
    samples = [author.transform(graph) for graph in _examples()]
    batch = Batch.from_data_list(samples)
    path = tmp_path / "fixture.npz"
    np.savez(
        path,
        N=np.diff(batch.ptr.numpy()),
        Z=batch.atomic_number.numpy(),
        R=batch.pos.numpy(),
        F=np.zeros_like(batch.pos.numpy()),
        E=np.zeros(len(samples), dtype=np.float32),
    )
    dataset = author.data(path, 5.0, 10.0, triplets_only=author.recipe["triplets_only"])
    raw = dataset[list(range(len(samples)))]
    source, target = batch.gemnet_edge_index
    keys = source * len(batch.pos) + target
    expected = raw["id_c"] * len(batch.pos) + raw["id_a"]
    assert set(keys.tolist()) == set(expected.tolist())
    permutation = torch.argsort(keys)[torch.searchsorted(keys.sort().values, expected)]
    assert torch.equal(
        keys[batch.gemnet_reverse_edge_index[permutation]], expected[raw["id_swap"]]
    )
    actual = keys[batch.gemnet_triplet_edge_index].T
    triplets = torch.stack(
        [expected[raw["id3_reduce_ca"]], expected[raw["id3_expand_ba"]]], 1
    )
    assert sorted(actual.tolist()) == sorted(triplets.tolist())
    if not author.recipe["triplets_only"]:
        actual = keys[batch.gemnet_quadruplet_edge_index].T
        quad = torch.stack(
            [expected[raw["id4_reduce_ca"]], expected[raw["id4_expand_db"]]], 1
        )
        assert sorted(actual.tolist()) == sorted(quad.tolist())
    return samples, batch, raw, permutation


def _parameters_and_gradients(local, reference, tolerance):
    actual = dict(local.named_parameters())
    expected = {
        source_name(key): param
        for key, param in reference.named_parameters()
        if param.requires_grad
    }
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        torch.testing.assert_close(
            value,
            expected[name],
            rtol=1e-6,
            atol=2e-7,
            msg=lambda message, name=name: name + message,
        )
        if tolerance is not None:
            torch.testing.assert_close(
                value.grad,
                expected[name].grad,
                atol=tolerance,
                rtol=tolerance,
                msg=lambda message, name=name: name + message,
            )


def _compare(local, reference, raw, batch, permutation, tolerance):
    traces = ([], [])
    for network, trace in zip((reference, local), traces, strict=True):
        for block in network.int_blocks:
            block.register_forward_hook(
                lambda layer, args, out, target=trace: target.append(out)
            )
    expected, forces = reference(raw)
    batch.pos.requires_grad_()
    actual, coordinate = local.forward_with_forces(batch)
    for (atoms, edges), (ref_atoms, ref_edges) in zip(
        traces[1], traces[0], strict=True
    ):
        torch.testing.assert_close(atoms, ref_atoms, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(
            edges[permutation], ref_edges, atol=tolerance, rtol=tolerance
        )
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(
        coordinate, forces, atol=tolerance * 5, rtol=tolerance * 5
    )
    actual.sum().backward()
    expected.sum().backward()
    _parameters_and_gradients(local, reference, tolerance * 5)


def test_author_checkpoint(author, tmp_path):
    _, batch, raw, permutation = _inputs(author, tmp_path)
    weights = torch.load(
        author.directory / "model.pth", map_location="cpu", weights_only=True
    )
    reference = author.factory(**author.recipe)
    reference.load_state_dict(weights)
    local = author.profile.factory(1)
    local.load_release_weights(weights)
    _compare(local, reference, raw, batch, permutation, 5e-4)
    alias = "mlp_rbf3.linear.weight"
    with pytest.raises(ValueError, match="aliases"):
        local.load_release_weights({**weights, alias: weights[alias] + 1})


def test_source_scale_fit(author, tmp_path):
    examples, batch, raw, permutation = _inputs(author, tmp_path)
    scale_file = tmp_path / "scales.json"
    scale_file.write_text("{}", encoding="utf8")
    dimensions = {
        "num_spherical": 3,
        "num_radial": 3,
        "num_blocks": 2,
        "emb_size_atom": 16,
        "emb_size_edge": 12,
        "emb_size_trip": 8,
        "emb_size_quad": 6,
        "emb_size_bil_trip": 10,
        "emb_size_bil_quad": 8,
        "emb_size_rbf": 5,
        "emb_size_cbf": 6,
        "emb_size_sbf": 7,
    }
    author.fit.set2fitmode()
    torch.manual_seed(313)
    reference = author.factory(
        **{**author.recipe, **dimensions, "scale_file": str(scale_file)}
    )
    torch.manual_seed(313)
    local = author.profile.factory(1, **dimensions)
    _parameters_and_gradients(local, reference, None)
    local.calibrate(examples, 2)
    fitted = local._factor_values(local.state_dict())
    for name, value in fitted.items():
        active = author.fit.activeVar
        assert active._name == name
        reference(raw)
        # The historical fit routine converts differentiable statistics directly to NumPy.
        active.variance_in = active.variance_in.detach()
        active.variance_out = active.variance_out.detach()
        active.fit()
        assert math.isclose(
            float(active.variable), value, abs_tol=2e-5, rel_tol=2e-5
        ), name
    assert author.fit.fitting_completed()
    _compare(local, reference, raw, batch, permutation, 1e-4)
