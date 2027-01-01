"""Two original TensorFlow U0 checkpoints against a two-molecule fixture."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from molgnn.data import MolecularData
from molgnn.models.dimenet_2020.checkpoint import load_release_weights
from molgnn.models.dimenet_2020.profiles import DIMENET_PROFILE
from molgnn.models.dimenet_pp_2020.profiles import DIMENET_PP_PROFILE
from molgnn.transforms import add_dimenet_inputs

_PINS = {
    "pretrained/dimenet/U0/ckpt.index": "359e3955cdec2a76d39bb605600283d818d7e2876865007ea394714280b4e76a",
    "pretrained/dimenet/U0/ckpt.data-00000-of-00002": "b04d1f696aba1235b6c5e04eca544562eb670d26d07224c08dfb1b33e9ed5e90",
    "pretrained/dimenet/U0/ckpt.data-00001-of-00002": "085d1c32fc3d9bc330f5d57215c9634328107369a9d66c291b181ad250069bb6",
    "pretrained/dimenet_pp/U0/ckpt.index": "391c272e68f9a2253fd96bfcbff4a08357990cfe47989cba2018eaf1922301c8",
    "pretrained/dimenet_pp/U0/ckpt.data-00000-of-00002": "c640423363f280ccbd994a196811a8b486d128f975f577a49904bd92d20bf24d",
    "pretrained/dimenet_pp/U0/ckpt.data-00001-of-00002": "19d3978321c14f24471f73b5d538598da7aedaf20b5b6da6440052c86cd3966c",
}


@pytest.fixture(scope="module")
def tf_reference(tmp_path_factory, tf_snapshot):
    snapshot = os.environ.get("MOLGNN_LEGACY_ROOT")
    isolated = os.environ.get("MOLGNN_TF215")
    if not snapshot or not isolated:
        pytest.skip(
            "Set MOLGNN_LEGACY_ROOT and MOLGNN_TF215 (isolated TF 2.15 package directory)"
        )
    root = Path(snapshot) / "dimenet"
    for name, digest in {**DIMENET_PROFILE.source_files, **_PINS}.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    work = tmp_path_factory.mktemp("tensorflow_dimenet")
    tf_snapshot(Path(__file__).with_name("dimenet_oracle.py"), root, work)
    return work


def _graph(source):
    samples = []
    for group in np.unique(source["batch_seg"]):
        mask = source["batch_seg"] == group
        sample = MolecularData(
            x=torch.zeros((int(mask.sum()), 1)),
            pos=torch.tensor(source["R"][mask]),
            atomic_number=torch.tensor(source["Z"][mask], dtype=torch.long),
        )
        samples.append(add_dimenet_inputs(sample, source_order=True))
    return Batch.from_data_list(samples)


def _weights(source):
    return {key: source[key] for key in source.files if "/" in key}


def _compare(profile, source):
    batch = _graph(source)
    batch.pos.requires_grad_()
    edges = batch.dimenet_edge_index
    incoming, outgoing = batch.dimenet_triplet_edge_index
    torch.testing.assert_close(
        edges,
        torch.tensor(np.stack((source["idnb_j"], source["idnb_i"])), dtype=torch.long),
    )
    torch.testing.assert_close(
        incoming, torch.tensor(source["id_expand_kj"], dtype=torch.long)
    )
    torch.testing.assert_close(
        outgoing, torch.tensor(source["id_reduce_ji"], dtype=torch.long)
    )
    model = profile.factory(**profile.parameters)
    assert load_release_weights(model, _weights(source)) == sum(
        1 for _ in model.parameters()
    )
    dist = (batch.pos[edges[1]] - batch.pos[edges[0]]).norm(dim=-1)
    cosine = model._triplet_angle_cosines(batch.pos, edges, dist, incoming, outgoing)
    actual = {
        "angles": cosine,
        "rbf": model.radial_basis(dist),
        "sbf": model.spherical_basis.forward_from_cosine(dist[incoming], cosine),
    }

    def capture(name):
        def save(module, inputs, output):
            actual[name] = output.detach()

        return save

    model.embedding_block.register_forward_hook(capture("embedding"))
    for index, block in enumerate(model.interaction_blocks):
        block.register_forward_hook(capture(f"messages_{index}"))
    actual["prediction"] = model(batch)
    actual["prediction"].sum().backward()
    actual.update(
        gradient_coordinates=batch.pos.grad,
        gradient_frequencies=model.radial_basis.frequencies.grad,
        gradient_embeddings=model.embedding_block.atom_embedding.weight.grad,
    )
    return actual


@pytest.mark.parametrize(
    "variant,profile",
    [("dimenet", DIMENET_PROFILE), ("dimenet_pp", DIMENET_PP_PROFILE)],
)
def test_tf2_checkpoint_intermediates_and_gradients(variant, profile, tf_reference):
    with np.load(tf_reference / f"{variant}.npz") as source:
        for name, value in _compare(profile, source).items():
            expected = torch.tensor(source[name])
            if name == "angles":
                expected = expected.cos()
            # The TF order-six symbolic formula subtracts nearly equal float32 terms.
            tolerance = {"sbf": 2e-4, "prediction": 5e-6}.get(name, 3e-5)
            torch.testing.assert_close(
                value,
                expected,
                atol=tolerance,
                rtol=1e-5,
                msg=lambda msg, name=name: f"{name}: {msg}",
            )
            assert (value - expected).norm() < 1e-5 * expected.norm(), name


@pytest.mark.parametrize("profile", [DIMENET_PROFILE, DIMENET_PP_PROFILE])
def test_release_rbf_and_coincident_atom_boundary(profile):
    model = profile.factory(**{**profile.parameters, "hidden_dim": 8, "num_blocks": 1})
    assert not model.radial_basis(torch.tensor([5.0, 5.1])).any()
    with pytest.raises(ValueError, match="distinct positions"):
        model.radial_basis(torch.tensor([0.0]))
    with pytest.raises(ValueError, match="variables mismatch"):
        load_release_weights(model, {})
