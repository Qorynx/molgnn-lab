"""Dense Kipf-Welling normalization with the lab's graph readout, including directed edges."""

import torch
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from molgnn.models.gcn_baseline import GCNBaseline


def _dense_graph(graph, model):
    x = graph.x
    adjacency = x.new_zeros((len(x), len(x)))
    source, target = graph.edge_index
    adjacency.index_put_(
        (target, source), torch.ones_like(source, dtype=x.dtype), accumulate=True
    )
    adjacency.fill_diagonal_(1.0)
    inv_sqrt = adjacency.sum(dim=1).rsqrt()
    normalized = inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]
    for layer in model.convs:
        x = torch.relu(normalized @ F.linear(x, layer.lin.weight) + layer.bias)
    return F.linear(x.mean(0), model.predictor.weight, model.predictor.bias)


def test_gcn_renormalization_pooling_and_gradients():
    torch.manual_seed(675)
    graphs = [
        Data(
            x=torch.randn(4, 5, dtype=torch.double),
            edge_index=torch.tensor([[0, 1, 1, 2, 0, 0], [1, 0, 2, 1, 0, 0]]),
        ),
        Data(
            x=torch.randn(3, 5, dtype=torch.double),
            edge_index=torch.tensor([[2, 1, 1], [0, 0, 0]]),
        ),
        Data(
            x=torch.randn(1, 5, dtype=torch.double),
            edge_index=torch.empty((2, 0), dtype=torch.long),
        ),
    ]
    model = GCNBaseline(5, hidden_dim=9, num_targets=4).double().eval()
    actual = model(Batch.from_data_list(graphs))
    expected = torch.stack([_dense_graph(graph, model) for graph in graphs])
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    direction = torch.randn_like(actual)
    parameters = tuple(model.parameters())
    reference_grad = torch.autograd.grad(expected, parameters, direction)
    actual_grad = torch.autograd.grad(actual, parameters, direction)
    for gradient, reference in zip(actual_grad, reference_grad, strict=True):
        torch.testing.assert_close(gradient, reference, rtol=1e-12, atol=1e-12)
