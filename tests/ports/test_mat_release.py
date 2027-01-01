"""Compare MAT matrices, layer activations, gradients and the released encoder."""

import hashlib
import os
from pathlib import Path

import pytest
import torch
from rdkit import Chem
from torch_geometric.data import Batch

from molgnn.featurizer import featurize_smiles
from molgnn.geometry import ensure_sample_geometry
from molgnn.models.mat_2020.profiles import (
    MAT_PROFILES,
    MAT_RELEASE,
    SourceMAT,
    add_mat_native,
    mat_matrices,
)


@pytest.fixture
def original(legacy_source, source_module):
    root = legacy_source("MAT", MAT_PROFILES[0]) / "src"
    source_module(root / "utils.py", "utils")
    return source_module(root / "transformer.py"), source_module(
        root / "featurization/data_utils.py"
    )


def _batch(source):
    samples = []
    inputs = []
    for index, smiles in enumerate(("C[NH3+]", "c1ccccc1O", "[Cl-]", "[Mg+2]")):
        data = featurize_smiles(
            smiles, targets=[float(index)], target_mask=[True], sample_id=index
        )
        geometry, _ = ensure_sample_geometry(data)
        samples.append(add_mat_native(geometry))
        molecule = Chem.MolFromSmiles(smiles)
        conformer = Chem.Conformer(data.num_nodes)
        for atom, position in enumerate(geometry.pos.tolist()):
            conformer.SetAtomPosition(atom, position)
        molecule.AddConformer(conformer)
        inputs.append(source.featurize_mol(molecule, True, True))
    loader = source.construct_loader(
        inputs, [[i] for i in range(len(inputs))], len(inputs), shuffle=False
    )
    adjacency, features, distances, _ = next(iter(loader))
    mask = features.abs().sum(dim=-1) != 0
    return Batch.from_data_list(samples), (features, mask, adjacency, distances, None)


def _reference(module, width, depth, heads, kernel):
    return module.make_model(
        d_atom=28,
        d_model=width,
        N=depth,
        h=heads,
        dropout=0,
        N_dense=1,
        lambda_attention=0.33,
        lambda_distance=0.33,
        leaky_relu_slope=0.1,
        dense_output_nonlinearity="relu",
        distance_matrix_kernel=kernel,
        aggregation_type="mean",
    )


@pytest.mark.parametrize("kernel", ["softmax", "exp"])
def test_mat_source(original, kernel):
    transformer, data = original
    batch, inputs = _batch(data)
    features, mask, adjacency, distances = mat_matrices(batch)
    for local, expected in zip((features, mask, adjacency), inputs[:3], strict=True):
        torch.testing.assert_close(local, expected)
    pairs = mask[:, :, None] & mask[:, None, :]
    torch.testing.assert_close(distances[pairs], inputs[3][pairs])
    assert (distances[:, 0, 0] == 1e6).all()
    assert not adjacency[:, :, 0].any()
    torch.manual_seed(65)
    reference = _reference(transformer, 32, 2, 4, kernel)
    torch.manual_seed(65)
    model = SourceMAT(
        1, d_model=32, num_heads=4, num_layers=2, distance_matrix_kernel=kernel
    )
    torch.testing.assert_close(
        reference.state_dict(), model.state_dict(), atol=0, rtol=0
    )
    oracle = reference(*inputs)
    attention = []
    model.encoder.layers[0].self_attn.register_forward_hook(
        lambda module, args, output: attention.append(output[1])
    )
    prediction = model(batch)
    torch.testing.assert_close(attention[0], reference.encoder.layers[0].self_attn.attn)
    torch.testing.assert_close(oracle, prediction)
    for network, output in ((reference, oracle), (model, prediction)):
        (output - batch.y).square().mean().backward()
        torch.optim.Adam(network.parameters(), lr=1e-4).step()
    for left, right in zip(reference.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad)
    torch.testing.assert_close(reference(*inputs), model(batch), atol=1e-5, rtol=1e-5)


def test_mat_official_encoder(original):
    checkpoint = os.environ.get("MOLGNN_MAT_CHECKPOINT")
    if not checkpoint:
        pytest.skip("Set MOLGNN_MAT_CHECKPOINT to the gmum/MAT pretrained_weights.pt")
    with Path(checkpoint).open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == MAT_RELEASE
    transformer, data = original
    batch, inputs = _batch(data)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    torch.manual_seed(57)
    reference = _reference(transformer, 1024, 8, 16, "exp")
    missing = reference.load_state_dict(
        {k: v for k, v in state.items() if "generator" not in k}, strict=False
    )
    assert set(missing.missing_keys) == {"generator.proj.weight", "generator.proj.bias"}
    assert not missing.unexpected_keys
    del state
    torch.manual_seed(57)
    model = SourceMAT(1, pretrained_checkpoint=checkpoint, **MAT_PROFILES[0].parameters)
    assert model.checkpoint_info["tensor_count"] == 116
    with torch.no_grad():
        torch.testing.assert_close(
            model.encode(*mat_matrices(batch)),
            reference.encode(*inputs),
            atol=2e-5,
            rtol=3e-5,
        )
        torch.testing.assert_close(
            model(batch), reference(*inputs), atol=1e-5, rtol=1e-5
        )
