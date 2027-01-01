"""Test scaffolding for GraphGym 2.0.4, DGT and LibAUC 1.1.0."""

import hashlib
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from zipfile import ZipFile

import networkx as nx
import pytest
import torch_geometric
import yaml
from torch import nn
from torch_geometric.nn import global_add_pool
from torch_geometric.utils import scatter

PYG_FILES = {
    "pyg204_loss.py": "9478da484191904f944de0a30357b81308aa03bff49c1efe654e87cbfa007d3a",
    "pyg204_molecule_net.py": "228b81dc2a6d4a930daec4f8f90b4d0fcda4acc87c822a28f07dd8c548c855ce",
}


def release_path(name):
    parent = os.environ.get("MOLGNN_PYG204")
    if not parent:
        pytest.skip(
            "Set MOLGNN_PYG204 to PyG 2.0.4 MoleculeNet, GraphGym loss and LibAUC 1.1.0 files"
        )
    file = Path(parent) / name
    if name in PYG_FILES:
        assert hashlib.sha256(file.read_bytes()).hexdigest() == PYG_FILES[name]
    return file


def _settings(value):
    if type(value) is dict:
        return SimpleNamespace(**{key: _settings(item) for key, item in value.items()})
    return value


def dataset_samples(source_module, tmp_path, smiles):
    pyg = source_module(release_path("pyg204_molecule_net.py"), "pyg204_molecule_net")
    raw = tmp_path / "molecules.csv"
    raw.write_text(
        "smiles,y\n"
        + "".join(f"{value},{idx % 2}\n" for idx, value in enumerate(smiles))
    )
    result = []
    destination = tmp_path / "processed.pt"
    dataset = SimpleNamespace(
        raw_paths=[raw],
        names={"test": (None, None, None, 0, 1)},
        name="test",
        processed_paths=[destination],
        collate=result.extend,
        pre_filter=None,
        pre_transform=None,
    )
    pyg.MoleculeNet.process(dataset)
    return result


def _induced_cycles(edges, max_k):
    graph = nx.Graph(edges.t().tolist())
    rings = set()
    for length in range(3, min(max_k, len(graph)) + 1):
        matcher = nx.isomorphism.GraphMatcher(graph, nx.cycle_graph(length))
        rings.update(
            tuple(sorted(item)) for item in matcher.subgraph_isomorphisms_iter()
        )
    return rings


def _registration(module):
    def register(table):
        def annotation(name, implementation=None):
            def bind(component):
                table[name] = component
                return component

            return bind if implementation is None else bind(implementation)

        return annotation

    registry = module(
        "torch_geometric.graphgym.register",
        pooling_dict={"add": global_add_pool},
        act_dict={"gelu": nn.GELU(), "relu": nn.ReLU()},
    )
    for kind in (
        "node_encoder",
        "edge_encoder",
        "head",
        "network",
        "optimizer",
        "scheduler",
        "loss",
    ):
        table = {}
        setattr(registry, kind + "_dict", table)
        setattr(registry, "register_" + kind, register(table))
    return registry


def bind_source(monkeypatch, source_module, root, profile, tmp_path, targets):
    config_name = next(
        name for name in profile.source_files if name.startswith("configs/")
    )
    cfg = _settings(yaml.safe_load((root / config_name).read_text()))
    cfg.posenc_RWSE.precompute = True
    cfg.posenc_RWSE.kernel.times = list(range(1, profile.parameters["steps"] + 1))
    if not hasattr(cfg.dataset, "spd_max_length"):
        cfg.dataset.spd_max_length = 6
    if not hasattr(cfg.dataset, "rings"):
        cfg.dataset.rings = False
        cfg.dataset.rings_max_length = 6
        cfg.dataset.rings_coalesce_edges = False
    cfg.model.size_average = "mean"

    def module(name, **attributes):
        obj = ModuleType(name)
        obj.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, obj)
        return obj

    def scatter_sum(values, index, dim=0, dim_size=None):
        return scatter(values, index, dim=dim, dim_size=dim_size, reduce="sum")

    registry = _registration(module)
    gym = module("torch_geometric.graphgym", cfg=cfg, register=registry)
    monkeypatch.setattr(torch_geometric, "graphgym", gym, raising=False)
    module("torch_geometric.graphgym.config", cfg=cfg)
    module("torch_geometric.graphgym.models.gnn", GNNPreMP=None)
    module(
        "torch_geometric.graphgym.models.layer",
        new_layer_config=None,
        BatchNorm1dNode=None,
    )
    module("torch_geometric.graphgym.models.encoder", BondEncoder=None)
    module("torch_geometric.graphgym.optim", SchedulerConfig=object)
    module(
        "torch_scatter",
        scatter=scatter,
        scatter_sum=scatter_sum,
        scatter_add=scatter_sum,
        scatter_mean=None,
    )
    module("graphgps.encoder.type_dict_encoder", TypeDictEdgeEncoder=None)
    module("graphgps.encoder.ogb_encoder", Bond1Encoder=None, BondEncoderAvg=None)
    module("graphgps.encoder.dummy_edge_encoder", DummyEdgeEncoder=None)

    def load(name):
        return source_module(
            root / f"graphgps/{name}.py", "graphgps." + name.replace("/", ".")
        )

    for encoder in (
        "linear_node_encoder",
        "linear_edge_encoder",
        "relative_pe_encoder",
        "dense_edge_encoder",
        "topology_edge_encoder",
        "composed_edge_encoders",
    ):
        load("encoder/" + encoder)
    load("head/san_graph")
    load("layer/dgt_layer")
    model = load("network/dgt_model").DGTModel(9, targets)
    optimizer = load("optimizer/extra_optimizers")
    stats = load("transform/posenc_stats")
    transforms = load("transform/transforms")
    monkeypatch.setattr(transforms, "get_rings", _induced_cycles)
    load("loss/multilabel_classification_loss")
    load("loss/l1")
    load("loss/mse")
    if cfg.dataset.name == "HIV":
        wheel = release_path("libauc-1.1.0-py3-none-any.whl")
        assert hashlib.sha256(wheel.read_bytes()).hexdigest() == (
            "23f2fb056f700c5aca40635f4ac29b121ce4f799d5bdc82ab9c311952c69355d"
        )
        with ZipFile(wheel) as archive:
            source = archive.read("libauc/losses/losses.py").decode()
        start = source.index("class FocalLoss")
        end = source.find("\nclass ", start + 1)
        code = (
            "import torch\nimport torch.nn.functional as F\n"
            + source[start : end if end > 0 else None]
        )
        path = tmp_path / "libauc_cpu_oracle.py"
        path.write_text(code.replace(".cuda()", ""))
        source_module(path, "libauc.losses")
        load("loss/focal_loss")
    compute_loss = source_module(
        release_path("pyg204_loss.py"), "pyg204_loss"
    ).compute_loss
    return cfg, model, optimizer, stats, transforms, compute_loss


def original_graph(item, cfg, stats, transforms):
    item.x = item.x.float()
    item.edge_attr = item.edge_attr.float()
    _, item.edge_RWSE = stats.get_rw_landing_probs(
        cfg.posenc_RWSE.kernel.times, item.edge_index, num_nodes=len(item.x)
    )
    transforms.compute_shortest_paths(item, cfg.dataset)
    transforms.add_rings(item, cfg.dataset)
    return transforms.line_graph(item)


def copy_parameters(source, target, encoding):
    pairs = []

    def transfer(original, local):
        local.load_state_dict(original.state_dict())
        pairs.extend(zip(original.parameters(), local.parameters(), strict=True))

    encoder = source.encoder
    transfer(encoder.node_encoder.encoder, target.atom_encoder)
    edge = encoder.edge_encoder
    transfer(edge.type_encoder[0].encoder, target.bond_encoder)
    transfer(encoder.node_edge_encoder.edge_mlp, target.edge_mlp)
    transfer(encoder.node_edge_encoder.node_mlp, target.node_mlp)
    position = (
        edge.encoder2[0] if target.atom_pairs.rings is not None else edge.encoder2
    )
    if hasattr(position, "rwse_encoder"):
        assert encoding == "rw"
        position = position.rwse_encoder
    for prefix, branch in (("", target.atom_pairs), ("e2e_", target.bond_pairs)):
        transfer(getattr(edge.type_encoder[1], prefix + "encoder"), branch.types)
        if branch.rings is not None:
            transfer(getattr(edge.encoder2[1], prefix + "encoder"), branch.rings)
        transfer(getattr(position, prefix + "encoder"), branch.position)
        transfer(
            getattr(edge.shared_edge_encoder, prefix + "attention_encoder"),
            branch.attention,
        )
        transfer(
            getattr(edge.shared_edge_encoder, prefix + "value_encoder"), branch.values
        )

    for original, local in zip(source.layers, target.layers, strict=True):
        for stream in ("n", "e"):
            attention = getattr(local, "self_attn_" + stream)
            for projection in ("Q", "K", "V"):
                transfer(
                    getattr(getattr(original, "self_attn_" + stream), projection),
                    getattr(attention, projection),
                )
            transfer(getattr(original, "linear_" + stream), attention.out_proj)
            for key in ("ff_linear1_", "ff_linear2_", "norm1_", "norm2_"):
                transfer(getattr(original, key + stream), getattr(local, key + stream))
    transfer(source.post_mp.FC_layers, target.readout.atom_fc)
    transfer(source.post_mp.edge_FC_layers, target.readout.bond_fc)
    transfer(source.post_mp.out_layer, target.readout.out_layer)
    assert len(pairs) == len(list(target.parameters()))
    return pairs
