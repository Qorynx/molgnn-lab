"""Execute Equiformer's original e3nn 0.4.4 code in a separate interpreter."""

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch


def _package(name, directory):
    module = ModuleType(name)
    module.__path__ = [str(directory)]
    sys.modules[name] = module


def load_source():
    sys.path[:0] = [
        os.environ["MOLGNN_E3_044"],
        os.environ["MOLGNN_PYG212"],
        os.environ["MOLGNN_EQUIFORMER"],
    ]
    with torch.serialization.safe_globals([slice]):
        import e3nn
        from e3nn import o3
        from torch_geometric.nn import radius_graph
    assert e3nn.__version__ == "0.4.4" and hasattr(o3, "TensorProduct")
    root = Path(os.environ["MOLGNN_LEGACY_ROOT"]) / "equiformer"
    _package("nets", root / "nets")
    _package("legacy_schedule", Path(os.environ["MOLGNN_E3_044"]) / "timm/scheduler")
    sys.modules["torch_cluster"] = SimpleNamespace(radius_graph=radius_graph)
    return importlib.import_module("nets.graph_attention_transformer"), root


def scheduler_rates():
    cosine = importlib.import_module("legacy_schedule.cosine_lr")
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=0.0005)
    scheduler = cosine.CosineLRScheduler(
        optimizer,
        t_initial=300,
        lr_min=1e-6,
        warmup_t=5,
        warmup_lr_init=1e-6,
        decay_rate=0.1,
        cycle_limit=1,
    )
    return [scheduler.get_epoch_values(epoch)[0] for epoch in range(301)]


def capture(net, root, version):
    from release_components import definitions
    from torch_geometric.nn import radius_graph

    init = getattr(net, "graph_attention_transformer_nonlinear_" + version)
    model = init(
        irreps_in="5x0e", radius=5.0, num_basis=8 if "bessel" in version else 128
    )
    model.eval()
    weights = dict(model.named_parameters())
    optimizer = definitions(root / "optim_factory.py", "add_weight_decay")
    groups = optimizer.add_weight_decay(model, 0.005, model.no_weight_decay())
    exclusions = {id(value) for value in groups[0]["params"]}
    positions = torch.tensor(
        [
            [0.0, 0.5, 0.3],
            [0.4, 1.0, 1.0],
            [1.3, -0.4, 0.3],
            [2.0, 1.1, -0.6],
            [0.4, 0.3, 0.1],
            [0.0, 1.0, 1.0],
            [0.0, 4.0, 4.0],
        ],
        requires_grad=True,
    )
    numbers = torch.tensor([6, 7, 8, 9, 1, 8, 1])
    graph = torch.tensor([0, 0, 0, 0, 1, 1, 1])
    edges = radius_graph(positions, 5.0, graph, max_num_neighbors=1000)
    states = {}

    def record(name):
        def hook(module, args, result):
            states[name] = result.detach()

        return hook

    attention = model.blocks[0].ga
    layers = {
        "degree": model.edge_deg_embed,
        "radial": model.rbf,
        "message": attention.sep_act.dtp,
        "activated": attention.sep_act.gate,
        "alpha": attention.vec2heads_alpha,
        "value": attention.vec2heads_value,
        "attention": attention,
        "block": model.blocks[0],
        "final": model.norm,
    }
    for name, layer in layers.items():
        layer.register_forward_hook(record(name))
    prediction = model(None, positions, graph, numbers)
    prediction.sum().backward()
    return {
        "pos": positions.detach(),
        "numbers": numbers,
        "batch": graph,
        "edges": edges,
        "weights": {key: item.detach() for key, item in weights.items()},
        "gradients": {key: item.grad for key, item in weights.items()},
        "no_decay": [key for key, item in weights.items() if id(item) in exclusions],
        "states": states,
        "prediction": prediction.detach(),
        "coordinate": positions.grad,
        "schedule": scheduler_rates(),
    }


if __name__ == "__main__":
    torch.manual_seed(1919)
    torch.set_num_threads(1)
    network, source = load_source()
    torch.save(capture(network, source, sys.argv[1]), sys.argv[2])
