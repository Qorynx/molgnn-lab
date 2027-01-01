"""Two directed hierarchies, encoder transfer and all five HiMol reconstruction losses."""

import pytest
import torch
from rdkit import Chem
from torch_geometric.data import Batch

from molgnn.featurizer import featurize_smiles
from molgnn.methods import select_method_profile
from molgnn.models.base import ModelTrainingOutput
from molgnn.models.himol_2023 import SourceHiMolPretrainer
from molgnn.models.himol_2023.profiles import HIMOL_PROFILES
from molgnn.models.registration import register_builtin_models
from molgnn.registry import (
    BuildContext,
    build_model,
    get_model_spec,
    resolve_initialization,
)
from molgnn.tasks import RegressionTaskAdapter
from molgnn.transforms import get_graph_transform, register_builtin_transforms
from molgnn.transforms.himol import add_himol_directed

SMILES = (
    "CCO",
    "[He]",
    "CCOC(=O)NCC",
    "CCOc1ccc2ccccc2c1C",
    "C.C",
    "c1ccccc1-c1ccccc1",
)


def _sample(smiles):
    return featurize_smiles(smiles, targets=[0.0], target_mask=[True], sample_id=1)


def _spec(profile):
    register_builtin_models()
    register_builtin_transforms()
    return select_method_profile(get_model_spec("himol"), profile.name)


@pytest.mark.parametrize("pretraining", [True, False])
def test_directed_hierarchy(legacy_source, source_module, pretraining):
    root = legacy_source("HiMol", HIMOL_PROFILES[0])
    source_module(root / "chemutils.py", "chemutils")
    loader = source_module(
        root / ("data_utils.py" if pretraining else "finetune/loader.py")
    )
    for smiles in SMILES:
        source = (
            loader.MolGraph(smiles)
            if pretraining
            else loader.mol_to_graph_data_obj_simple(Chem.MolFromSmiles(smiles))
        )
        graph = add_himol_directed(_sample(smiles), pretraining=pretraining)
        assert torch.equal(graph.himol_node_attr, source.x), smiles
        assert torch.equal(graph.himol_edge_index, source.edge_index), smiles
        assert torch.equal(graph.himol_edge_attr, source.edge_attr), smiles


def _compare_gradients(model, reference):
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(
            parameter.grad, reference.get_parameter(name).grad, atol=1e-6, rtol=1e-5
        )


def test_directed_finetune(legacy_source, source_module, scatter_compat):
    root = legacy_source("HiMol", HIMOL_PROFILES[0])
    source = source_module(root / "finetune/model.py")
    reference = source.GNN_graphpred(3, 16, 2).eval()
    spec = _spec(HIMOL_PROFILES[0])
    model = build_model(
        spec, {"num_layer": 3, "emb_dim": 16}, BuildContext(153, 14, 2)
    ).eval()
    model.load_state_dict(reference.state_dict())
    transform = get_graph_transform(spec.graph_transform_name)
    batch = Batch.from_data_list([transform(_sample(smiles)) for smiles in SMILES])
    actual = model(batch)
    args = (batch.himol_node_attr, batch.himol_edge_index, batch.himol_edge_attr)
    expected = reference(*args, batch.himol_batch)
    torch.testing.assert_close(model.encode_nodes(batch), reference.gnn(*args))
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    _compare_gradients(model, reference)


@pytest.mark.parametrize("profile", HIMOL_PROFILES[1:], ids=lambda p: p.name)
def test_regression_batch_denominator(profile):
    loss_name = profile.tasks["regression"]["loss"]
    adapter = RegressionTaskAdapter(loss_name=loss_name)
    prediction = torch.tensor([[1.0, 3.0], [2.0, 5.0]], requires_grad=True)
    target = torch.tensor([[4.0, 0.0], [0.0, float("nan")]])
    objective = profile.objective.fit({})
    result = objective(
        ModelTrainingOutput(prediction), target, target.isfinite(), adapter
    )
    assert result.loss.item() == (4 if loss_name == "mae" else 11)
    result.loss.backward()
    assert prediction.grad[1, 1] == 0


def test_msp(legacy_source, source_module, scatter_compat, tmp_path):
    root = legacy_source("HiMol", HIMOL_PROFILES[0])
    source_module(root / "chemutils.py", "chemutils")
    data = source_module(root / "data_utils.py")
    decoder = source_module(root / "decoder.py").Model_decoder(16, "cpu", 0.0)
    encoder = source_module(root / "gnn_model.py").GNN(3, 16)
    model = SourceHiMolPretrainer(
        num_layer=3, emb_dim=16, drop_ratio=0, decoder_dropout=0
    )
    model.gnn.load_state_dict(encoder.state_dict())
    state = {
        k: v
        for k, v in decoder.state_dict().items()
        if not k.startswith("loss_linear.")
    }
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and all(k.startswith("gnn.") for k in missing)
    samples = [add_himol_directed(_sample(s), pretraining=True) for s in SMILES[:4]]
    batch = Batch.from_data_list(samples)
    raw = [data.MolGraph(s) for s in SMILES[:4]]
    values = encoder(
        batch.himol_node_attr, batch.himol_edge_index, batch.himol_edge_attr
    )
    atoms = values[batch.himol_atom_node_index].split(batch.himol_num_atoms.tolist())
    tokens = list(values[batch.himol_graph_node_index])
    expected, _ = decoder.topo_pred(raw, atoms, tokens)
    torch.manual_seed(41)
    total = decoder(raw, atoms, tokens)[0]
    torch.manual_seed(41)
    result = model.compute_loss(batch)
    actual = (
        result.bond_link,
        result.bond_type,
        result.atom_type,
        result.atom_count,
        result.bond_count,
    )
    torch.testing.assert_close(torch.stack(actual), torch.stack(expected))
    torch.testing.assert_close(result.total, total)
    total.backward()
    result.total.backward()
    _compare_gradients(model.gnn, encoder)
    model.optimizer().step()
    path = model.save_encoder(tmp_path / "msp.pth")
    spec = _spec(HIMOL_PROFILES[0])
    params = {"pretrained_checkpoint": str(path), "num_layer": 3, "emb_dim": 16}
    metadata = resolve_initialization(spec, params)
    assert (
        metadata["regime"] == "pretrained"
        and not metadata["pretrained_weights_verified"]
    )
    restored = build_model(spec, params, BuildContext(153, 14, 1))
    torch.testing.assert_close(restored.gnn.state_dict(), model.gnn.state_dict())
    with pytest.raises(ValueError, match="directed finetune"):
        restored(batch)
    with pytest.raises(ValueError, match="with a bond"):
        model(Batch.from_data_list([samples[1]]))
