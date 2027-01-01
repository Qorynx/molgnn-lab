"""Match the dense author implementation on directed and disconnected graphs."""

import hashlib
import importlib
import os
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from molgnn.featurizer import featurize_smiles
from molgnn.methods import select_method_profile
from molgnn.models.ampnn_emnn_2020.features import add_drug_discovery_inputs
from molgnn.models.ampnn_emnn_2020.profiles import AMPNN_PROFILE, EMNN_PROFILE
from molgnn.models.registration import register_builtin_models
from molgnn.registry import BuildContext, build_model, get_model_spec


def _map_parameters(dense, model):
    layers = {
        "msg_nns": "message_networks",
        "att_nns": "attention_networks",
        "embedding_nn": "edge_embedding",
        "emb_msg_nn": "message_network",
        "att_msg_nn": "attention_network",
        "gather": "graph_gather" if hasattr(model, "graph_gather") else "graph_readout",
        "att_nn": "gate_network",
        "emb_nn": "value_network",
        "out_nn": "predictor",
        "seq": "network",
    }
    mapped = {}
    for name, value in dense.named_parameters():
        mapped[".".join(layers.get(key, key) for key in name.split("."))] = value
    model.load_state_dict(mapped, strict=True)
    return mapped


def _reference(name):
    if name == "ampnn":
        cls = importlib.import_module(
            "gnn.aggregation_mpnn_implementations"
        ).AttentionGGNN
        return cls(
            75,
            4,
            25,
            8,
            2,
            msg_depth=2,
            msg_hidden_dim=50,
            att_depth=2,
            att_hidden_dim=50,
            gather_width=45,
            gather_att_depth=2,
            gather_att_hidden_dim=45,
            gather_emb_depth=2,
            gather_emb_hidden_dim=26,
            out_hidden_dim=560,
            out_dropout_p=0.1,
            out_layer_shrinkage=0.6,
        )
    cls = importlib.import_module("gnn.emn_implementations").EMNImplementation
    return cls(
        75,
        4,
        8,
        2,
        50,
        edge_emb_depth=2,
        edge_emb_hidden_dim=105,
        msg_depth=2,
        msg_hidden_dim=150,
        att_depth=2,
        att_hidden_dim=85,
        gather_width=45,
        gather_att_depth=2,
        gather_att_hidden_dim=45,
        gather_emb_depth=2,
        gather_emb_hidden_dim=45,
        out_hidden_dim=450,
        out_dropout_p=0.1,
        out_layer_shrinkage=0.6,
    )


@pytest.mark.parametrize(
    ("name", "profile"), [("ampnn", AMPNN_PROFILE), ("emnn", EMNN_PROFILE)]
)
def test_dense_author_parity(name, profile, monkeypatch):
    root = Path(os.environ.get("MOLGNN_LEGACY_ROOT", r"E:\VsCodeProject\legacy code"))
    repo = root / "graph-neural-networks-for-drug-discovery"
    if not repo.is_dir():
        pytest.skip("Requires the pinned drug discovery source directory")
    for relative, expected in profile.source_files.items():
        assert hashlib.sha256((repo / relative).read_bytes()).hexdigest() == expected
    monkeypatch.syspath_prepend(str(repo))
    source = importlib.import_module("gnn.molgraph_data")
    smiles = ("CC(Cl)=O", "CNCO", "N#CC.[Na+]", "c1ccncc1", "F[C@H](Br)I")
    dense_graphs = [source.smile_to_graph(value) for value in smiles]
    adjacency, nodes, edges, _ = source.molgraph_collate_fn(
        [(graph, [0, 1]) for graph in dense_graphs]
    )
    samples = []
    for index, value in enumerate(smiles):
        sample = featurize_smiles(
            value, targets=[0.0, 1.0], target_mask=[True, True], sample_id=index
        )
        native = add_drug_discovery_inputs(sample)
        torch.testing.assert_close(
            native.drug_atom_features, nodes[index, : sample.num_nodes]
        )
        src, dst = native.edge_index
        torch.testing.assert_close(native.drug_bond_features, edges[index, src, dst])
        samples.append(native)
    batch = Batch.from_data_list(samples)
    register_builtin_models()
    spec = select_method_profile(get_model_spec(name), profile.name)
    torch.manual_seed(37)
    dense = _reference(name)
    model = build_model(spec, {}, BuildContext(153, 14, 2))
    mapped = _map_parameters(dense, model)
    torch.manual_seed(12)
    expected = dense(adjacency, nodes, edges)
    torch.manual_seed(12)
    actual = model(batch)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    actual.square().mean().backward()
    expected.square().mean().backward()
    for key, parameter in model.named_parameters():
        torch.testing.assert_close(
            parameter.grad, mapped[key].grad, rtol=3e-4, atol=2e-6
        )
    for network in (dense, model):
        torch.optim.Adam(
            network.parameters(), lr=profile.training["learning_rate"]
        ).step()
    for key, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, mapped[key], rtol=3e-4, atol=3e-6)
