"""Weight, gradient, categorical feature and initialization contracts for three releases."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from rdkit import Chem
from torch_geometric.data import Batch
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops

from molgnn.featurizer import featurize_smiles
from molgnn.methods import select_method_profile
from molgnn.models.graphmvp_2022.profiles import GRAPHMVP_PROFILES
from molgnn.models.molebert_2023.profiles import MOLEBERT_PROFILE
from molgnn.models.pretrain_gnns_2020.profiles import PRETRAIN_GNNS_PROFILE
from molgnn.models.registration import register_builtin_models
from molgnn.registry import (
    BuildContext,
    RegistryError,
    build_model,
    get_model_spec,
    resolve_initialization,
)
from molgnn.transforms import get_graph_transform, register_builtin_transforms
from molgnn.transforms.source_categories import ogb_131_categories

RELEASES = Path(__file__).resolve().parents[2] / "pretrained"
CONTEXT = BuildContext(153, 14, 2)
SMILES = ("F[C@H](Br)I", "F/C=C/F", "c1nnccc1", "[Na+]", "[CH3]", "CC(=O)[O-]")


def _sample(smiles):
    return featurize_smiles(
        smiles, targets=[1.0, 0.0], target_mask=[True, True], sample_id=0
    )


def test_ogb_molecular_tables(ogb_131):
    for smiles in SMILES:
        graph = _sample(smiles)
        mol = Chem.MolFromSmiles(smiles)
        atoms, bonds = ogb_131_categories(graph)
        expected_atoms = [
            ogb_131.atom_to_feature_vector(atom) for atom in mol.GetAtoms()
        ]
        expected_bonds = [
            ogb_131.bond_to_feature_vector(mol.GetBondBetweenAtoms(*edge))
            for edge in graph.edge_index.t().tolist()
        ]
        assert atoms.tolist() == expected_atoms
        assert bonds.tolist() == expected_bonds


def _load(name, profile, checkpoint):
    register_builtin_models()
    register_builtin_transforms()
    spec = select_method_profile(get_model_spec(name), profile.name)
    if not checkpoint.is_file():
        pytest.skip(f"Missing release {checkpoint.name}")
    model = build_model(spec, {"pretrained_checkpoint": str(checkpoint)}, CONTEXT)
    transform = get_graph_transform(spec.graph_transform_name)
    batch = Batch.from_data_list([transform(_sample(smiles)) for smiles in SMILES])
    return model, batch


def _compare(model, encoder, reference, batch, prefix):
    model.eval()
    reference.eval()
    reference.graph_pred_linear.load_state_dict(model.graph_pred_linear.state_dict())
    expected = reference(
        getattr(batch, prefix + "_atom_attr"),
        batch.edge_index,
        getattr(batch, prefix + "_bond_attr"),
        batch.batch,
    )
    if prefix == "molebert":
        expected, nodes = expected
        assert nodes.shape == (batch.num_nodes, 300)
    actual = model(batch)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    actual.square().sum().backward()
    expected.square().sum().backward()
    local = model.gnn if hasattr(model, "gnn") else model.encoder
    for name, parameter in encoder.named_parameters():
        assert parameter.grad is not None
        torch.testing.assert_close(
            local.get_parameter(name).grad, parameter.grad, rtol=2e-5, atol=2e-6
        )


@pytest.mark.parametrize("regression", [False, True])
def test_graphmvp_released_encoders(
    regression, legacy_source, source_module, scatter_compat, request
):
    profile = GRAPHMVP_PROFILES[int(regression)]
    root = legacy_source("GraphMVP", profile)
    if regression:
        request.getfixturevalue("ogb_131")
        directory = "src_regression/models_complete_feature"
        filename = "GraphMVP_G.pth"
        prefix = "graphmvp_ogb"
    else:
        directory = "src_classification/models"
        filename = "GraphMVP_C.pth"
        prefix = "graphmvp_simple"
    source = source_module(root / directory / "molecule_gnn_model.py")
    checkpoint = RELEASES / "graphmvp_2022" / filename
    model, batch = _load("graphmvp", profile, checkpoint)
    encoder = (source.GNNComplete if regression else source.GNN)(5, 300)
    encoder.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    args = SimpleNamespace(num_layer=5, emb_dim=300, JK="last", graph_pooling="mean")
    reference = (source.GNN_graphpredComplete if regression else source.GNN_graphpred)(
        args, 2, encoder
    )
    _compare(model, encoder, reference, batch, prefix)


def _legacy_propagate(self, aggregation, edges, **kwargs):
    assert aggregation == "add"
    return MessagePassing.propagate(self, edges, **kwargs)


@pytest.mark.parametrize("hu_release", [True, False])
def test_gin_three_chiral_rows(
    hu_release, legacy_source, source_module, scatter_compat, monkeypatch
):
    if hu_release:
        profile = PRETRAIN_GNNS_PROFILE
        root = legacy_source("pretrain-gnns", profile)
        source = source_module(root / "chem/model.py")
        monkeypatch.setattr(
            source, "add_self_loops", lambda *a, **kw: add_self_loops(*a, **kw)[0]
        )
        monkeypatch.setattr(source.GINConv, "propagate", _legacy_propagate)
        checkpoint = RELEASES / "pretrain_gnns_2020/supervised_masking.pth"
        name = "pretrain_gnns"
    else:
        profile = MOLEBERT_PROFILE
        root = legacy_source("Mole-BERT", profile)
        source = source_module(root / "model.py")
        checkpoint = RELEASES / "molebert_2023/Mole-BERT.pth"
        name = "molebert"
    model, batch = _load(name, profile, checkpoint)
    reference = source.GNN_graphpred(5, 300, 2)
    reference.gnn.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    _compare(model, reference.gnn, reference, batch, name)


def test_initialization_alias_and_rejection(tmp_path):
    register_builtin_models()
    spec = select_method_profile(
        get_model_spec("pretrain_gnns"), PRETRAIN_GNNS_PROFILE.name
    )
    if (RELEASES / "pretrain_gnns_2020/supervised_masking.pth").is_file():
        params = {"pretrained_variant": "supervised_masking"}
        initialized = resolve_initialization(spec, params)
        assert initialized["pretrained_weights_verified"]
        assert initialized["artifact_ids"] == [
            "supervised_masking",
            "molebert_distributed_encoder",
        ]
        model = build_model(spec, params, CONTEXT)
        assert model.pretrained_metadata["chirality_adapted"] is False
        assert (
            model.pretrained_metadata["sha256"].lower()
            == initialized["requested_checkpoint_sha256"]
        )
    assert (
        resolve_initialization(spec, {"pretrained_variant": "none"})["regime"]
        == "scratch"
    )
    invalid = tmp_path / "unknown.pth"
    invalid.write_bytes(b"not a released checkpoint")
    params = {"pretrained_checkpoint": str(invalid)}
    with pytest.raises(RegistryError, match="pinned official artifact"):
        build_model(spec, params, CONTEXT)
    restored = build_model(spec, params, CONTEXT, restoring=True)
    assert restored.pretrained_metadata["loaded_tensors"] == 0
