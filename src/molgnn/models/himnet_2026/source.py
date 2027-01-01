"""The padded, batch-coupled edge attention and paired projections in HimNet."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.nn.models import MLP

from ..base import ModelTrainingOutput
from .layers import HierarchicalDirectedEncoder
from .model import HimNet


def _incoming_rows(target: Tensor, count: int) -> Tensor:
    """Restore BatchMolGraph.a2b. Row zero participates in attention and pooling."""
    degree = torch.bincount(target, minlength=count + 1)
    width = max(1, int(degree.max()))
    rows = target.new_zeros((count + 1, width))
    order = target.argsort(stable=True)
    nodes = target[order]
    starts = degree.cumsum(0) - degree
    offsets = torch.arange(len(target), device=target.device) - starts[nodes]
    rows[nodes, offsets] = order + 1
    return rows


class CoupledDirectedEncoder(HierarchicalDirectedEncoder):
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        reverse_edge_index: Tensor,
        node_batch: Tensor,
    ) -> Tensor:
        source, target = edge_index
        is_singleton = torch.bincount(node_batch)[node_batch] == 1
        attended = self.raw_node_norm(x + self.raw_node_attention(x, node_batch))
        enhanced = torch.where(is_singleton[:, None], x, attended)
        inputs = self.W_i(
            F.pad(torch.cat((x[source], edge_attr), dim=-1), (0, 0, 1, 0))
        )
        incoming = _incoming_rows(target + 1, len(x))
        origins = F.pad(source + 1, (1, 0))
        reverse = F.pad(reverse_edge_index + 1, (1, 0))
        message = F.relu(inputs)
        for _ in range(1, self.depth):
            by_node = message[incoming].sum(1)
            directed = self.W_h(by_node[origins] - message[reverse])
            attention = self.W_a(self.edge_attention.attend(message))
            gate = torch.sigmoid(self.W_alpha(torch.cat((directed, attention), dim=-1)))
            mixed = gate * directed + (1 - gate) * attention
            message = self.dropout(F.relu(inputs + mixed))
        atom_input = torch.cat(
            (F.pad(enhanced, (0, 0, 1, 0)), message[incoming].sum(1)), dim=-1
        )
        nodes = self.dropout(F.relu(self.W_o(atom_input)))
        return self._self_attentive_readout(nodes[1:], node_batch)


def _projection(hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)
    )


class SourceHimNet(HimNet):
    directed_class = CoupledDirectedEncoder
    forbid_self_loops = False

    def __init__(self, hidden_dim: int, depth: int, num_targets: int):
        super().__init__(
            89, 9, hidden_dim=hidden_dim, depth=depth, num_targets=num_targets
        )
        self.graph_projection = _projection(hidden_dim)
        self.fp_projection = _projection(hidden_dim)
        self.fingerprint_encoder.detach_pair_weights = True
        attention = self.interaction_encoder.cross_attention
        for projection in (
            attention.query,
            attention.key,
            attention.value,
            attention.out_proj,
        ):
            nn.init.xavier_uniform_(projection.weight)

    @staticmethod
    def _predictor(hidden_dim: int, dropout: float, num_targets: int) -> nn.Module:
        return MLP([hidden_dim, hidden_dim, num_targets], dropout=dropout)

    def _predict(self, graph: Tensor, fingerprint: Tensor) -> Tensor:
        fused = self.feature_fusion(torch.stack((graph, fingerprint), dim=1))
        if self.training and len(fused) == 1:
            # PyG BatchNorm has no batch variance. Use its fitted statistics on the final singleton.
            norm = self.predictor.norms[0]
            training = norm.training
            norm.eval()
            try:
                return self.predictor(fused)
            finally:
                norm.train(training)
        return self.predictor(fused)

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        graph, raw_fp = self._graph_features(batch)
        fingerprint, views = self.fingerprint_encoder.encode_views(raw_fp)
        projections = {
            "graph": F.normalize(self.graph_projection(graph), dim=-1),
            "fingerprint": F.normalize(self.fp_projection(fingerprint), dim=-1),
            "views": F.normalize(self.fp_projection(views), dim=-1),
        }
        return ModelTrainingOutput(
            self._predict(graph, fingerprint), components=projections
        )

    def forward(self, batch: Batch) -> Tensor:
        graph, raw_fp = self._graph_features(batch)
        return self._predict(graph, self.fingerprint_encoder(raw_fp))
