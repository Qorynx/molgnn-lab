"""Run the PaddleHelix release in an isolated Paddle/PGL process on CPU."""

import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

packages, root, work = map(Path, sys.argv[1:4])
gem = root / "apps/pretrained_compound/ChemRL/GEM"
sys.path[:0] = [
    str(packages / name) for name in ("paddle_deps", "paddle_runtime", "pgl")
]
sys.path[:0] = [str(root), str(gem)]
# PGL's CPU tensor path does not call either Linux graph extension.
for name in ("pgl.graph_kernel", "pgl.partition"):
    sys.modules[name] = types.ModuleType(name)
with patch("os.path.expanduser", return_value=str(work)):
    import paddle
    import pgl
import numpy as np
from pahelix.featurizers.gem_featurizer import GeoPredCollateFn, GeoPredTransformFn
from pahelix.model_zoo.gem_model import GeoGNNModel, GeoPredModel
from pahelix.utils.compound_tools import CompoundKit, mol_to_geognn_graph_data
from rdkit import Chem
from src.featurizer import DownstreamCollateFn
from src.model import DownstreamModel

assert paddle.__version__ == "2.6.2" and pgl.__version__ == "2.2.6"
paddle.set_device("cpu")
paddle.seed(73)
np.random.seed(73)
# The released states encode the shorter RDKit vocabularies of 2021.
for name, size in (("chiral_tag", 4), ("hybridization", 8)):
    CompoundKit.atom_vocab_dict[name] = CompoundKit.atom_vocab_dict[name][:size]


def config(name):
    return json.loads((gem / "model_configs" / (name + ".json")).read_text())


encoder_cfg = config("geognn_l8")
encoder_cfg["dropout_rate"] = 0.0
features = [
    encoder_cfg[key]
    for key in (
        "atom_names",
        "bond_names",
        "bond_float_names",
        "bond_angle_float_names",
    )
]
inputs = np.load(work / "inputs.npz", allow_pickle=False)


def molecules():
    rows = []
    for index, smi in enumerate(inputs["smiles"]):
        row = mol_to_geognn_graph_data(
            Chem.MolFromSmiles(str(smi)), inputs[f"pos_{index}"], "HT"
        )
        row["label"] = inputs["labels"][index]
        rows.append(row)
    return rows


def graph_arrays(atom, line):
    return {
        "atom_attr": np.stack([atom.node_feat[k] for k in features[0]], axis=-1),
        "bond_attr": np.stack([atom.edge_feat[k] for k in features[1]], axis=-1),
        "edge_index": atom.edges.T,
        "angle_edge_index": line.edges.T,
        "bond_length": atom.edge_feat["bond_length"],
        "bond_angle": line.edge_feat["bond_angle"],
    }


def encoder(variant):
    model = GeoGNNModel(encoder_cfg)
    with np.load(work / (variant + ".npz"), allow_pickle=False) as raw:
        assert set(raw.files) == set(model.state_dict())
        missing, extra = model.set_state_dict(
            {name: paddle.to_tensor(raw[name]) for name in raw.files}
        )
        assert not missing and not extra
    return model


def parameters(model):
    return {
        f"head_{name}": p.numpy().copy()
        for name, p in model.named_parameters()
        if not name.startswith("compound_encoder.")
    }


def gradients(model):
    return {
        f"grad_{name}": p.grad.numpy().copy()
        for name, p in model.named_parameters()
        if p.grad is not None
    }


def downstream(task, layers, encoder_rate, head_rate):
    collate = DownstreamCollateFn(*features, task)
    atom, line, *labels = collate(molecules())
    out = graph_arrays(atom, line)
    inputs_graph = (atom.tensor(), line.tensor())
    enc = encoder(task)
    head = config(f"down_mlp{layers}")
    head.update(num_tasks=2, task_type=task, dropout_rate=0.0)
    model = DownstreamModel(head, enc)
    model.eval()
    out.update(parameters(model))
    with paddle.no_grad():
        for index, value in enumerate(enc(*inputs_graph)):
            out[f"state_{index}"] = value.numpy()
    opts = [
        paddle.optimizer.Adam(encoder_rate, parameters=enc.parameters()),
        paddle.optimizer.Adam(
            head_rate,
            parameters=[
                p
                for k, p in model.named_parameters()
                if not k.startswith("compound_encoder.")
            ],
        ),
    ]
    pred = model(*inputs_graph)
    out["prediction"] = pred.numpy()
    if task == "class":
        valid, target = [paddle.to_tensor(t, dtype="float32") for t in labels]
        terms = paddle.nn.BCELoss(reduction="none")(pred, target)
        loss = (terms * valid).sum() / valid.sum()
    else:
        scaled = (labels[0] - inputs["mean"]) / (inputs["std"] + 1.0e-5)
        loss = paddle.nn.L1Loss()(pred, paddle.to_tensor(scaled, dtype="float32"))
    loss.backward()
    out["loss"] = loss.numpy()
    out.update(gradients(model))
    for opt in opts:
        opt.step()
    for name, p in model.named_parameters():
        out["updated_" + name] = p.numpy()
    np.savez(work / (task + "_out.npz"), **out)


def pretrain():
    cfg = config("pretrain_gem")
    cfg["dropout_rate"] = 0.0
    tasks, ratio = cfg["pretrain_tasks"], cfg["mask_ratio"]
    prepare = GeoPredTransformFn(tasks, ratio)
    pack = GeoPredCollateFn(*features, tasks, ratio, cfg["Cm_vocab"])
    graph, feed = pack([prepare.prepare_pretrain_task(row) for row in molecules()])
    out = graph_arrays(graph["atom_bond_graph"], graph["bond_angle_graph"])
    masked = graph_arrays(
        graph["masked_atom_bond_graph"], graph["masked_bond_angle_graph"]
    )
    out.update({"masked_" + key: value for key, value in masked.items()})
    out.update(
        {
            key: value.reshape(-1)
            for key, value in feed.items()
            if not key.startswith("Fg_")
        }
    )
    out["Fg_label"] = np.concatenate(
        [feed["Fg_morgan"], feed["Fg_daylight"], feed["Fg_maccs"]], axis=1
    )
    model = GeoPredModel(cfg, encoder("class"))
    model.eval()
    out.update(parameters(model))
    graphs = {key: g.tensor() for key, g in graph.items()}
    targets = {key: paddle.to_tensor(value) for key, value in feed.items()}
    total, parts = model(graphs, targets, True)
    total.backward()
    out.update(gradients(model))
    out.update({key: value.numpy() for key, value in parts.items()})
    out["loss"] = total.numpy()
    np.savez(work / "pretrain_out.npz", **out)


downstream("class", 2, 0.001, 0.001)
downstream("regr", 3, 0.0004, 0.004)
pretrain()
