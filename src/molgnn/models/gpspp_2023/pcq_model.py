"""GPS++ with one attention domain per molecule and the PCQ noisy-feature objectives."""

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from ...objectives import LossTerm, ObjectiveResult
from ...tasks import TaskAdapter
from ..base import BaseMolecularModel, ModelTrainingOutput
from .layers import GPSPlusPlusBlock, LayerNormMLP
from .model import _drop_path_rate
from .pcq_encoder import PCQEncoder
from .pcq_features import EDGE_SIZES, NODE_SIZES


def _initialize(layer: nn.Module) -> None:
    if isinstance(layer, nn.LayerNorm):
        layer.eps = 1e-3
    if isinstance(layer, nn.Linear):
        nn.init.xavier_uniform_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    if isinstance(layer, nn.Embedding):
        nn.init.uniform_(layer.weight, -0.05, 0.05)


class PCQGPS(BaseMolecularModel):
    geometry_role = "hybrid"
    training_only_geometry = True
    required_batch_fields = (
        "gps_nodes",
        "gps_edges",
        "gps_edge_index",
        "gpspp_pair_index",
        "gpspp_spd",
        "gps_lap_values",
        "gps_lap_vectors",
        "gps_walks",
        "gps_centrality",
        "batch",
    )

    @staticmethod
    def uses_geometry(parameters: Mapping[str, object]) -> bool:
        return True

    def __init__(
        self,
        num_targets: int,
        *,
        node_dim: int,
        edge_dim: int,
        global_dim: int,
        depth: int,
        num_heads: int,
        expansion: int,
        encoder_dim: int,
        embedding_dim: int,
        kernels: int,
        gaussian_scale: float,
        gaussian_eps: float,
        encoder_dropout: float,
        node_dropout: float,
        edge_dropout: float,
        global_dropout: float,
        attention_dropout: float,
        max_stochastic_depth: float,
        noise_prob: float,
    ) -> None:
        super().__init__()
        if (
            num_targets != 1
            or min(node_dim, edge_dim, global_dim, depth, num_heads, expansion) < 1
        ):
            raise ValueError(
                "GPS++ PCQ requires a single target and positive dimensions"
            )
        if (
            min(encoder_dim, embedding_dim, kernels, gaussian_scale, gaussian_eps) <= 0
            or not 0 <= noise_prob <= 1
        ):
            raise ValueError("Invalid GPS++ encoder or noise parameters")
        self.encoder = PCQEncoder(
            node_dim,
            edge_dim,
            global_dim,
            num_heads,
            expansion,
            embedding_dim,
            encoder_dim,
            kernels,
            gaussian_scale,
            gaussian_eps,
            encoder_dropout,
            noise_prob,
        )
        self.blocks = nn.ModuleList(
            GPSPlusPlusBlock(
                node_dim,
                edge_dim,
                global_dim,
                num_heads,
                100,
                node_hidden_dim=expansion * node_dim,
                edge_hidden_dim=expansion * edge_dim,
                global_hidden_dim=expansion * global_dim,
                ffn_hidden_dim=expansion * node_dim,
                node_dropout=node_dropout,
                edge_dropout=edge_dropout,
                global_dropout=global_dropout,
                attention_dropout=attention_dropout,
                graph_dropout=_drop_path_rate(layer, depth, max_stochastic_depth),
                skip_global=layer == depth - 1,
                shared_bias=True,
            )
            for layer in range(depth)
        )
        self.decoder = LayerNormMLP(
            node_dim, num_targets, hidden_dim=expansion * global_dim
        )
        self.node_aux = nn.Linear(node_dim, sum(NODE_SIZES))
        self.edge_aux = nn.Linear(edge_dim, sum(EDGE_SIZES))
        self.apply(_initialize)
        bound = node_dim**-0.5
        for block in self.blocks:
            for module in (block.attention, block.feed_forward):
                for parameter in module.parameters():
                    nn.init.uniform_(parameter, -bound, bound)

    def encode(
        self, batch: Batch, modes: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        nodes, edges, globals_, bias = self.encoder(batch, modes)
        for layer in self.blocks:
            state = layer(
                nodes,
                edges,
                globals_,
                batch.gps_edge_index,
                batch.batch,
                batch.gpspp_pair_index,
                batch.gpspp_spd,
                pair_bias=bias,
            )
            nodes, edges, globals_ = state.nodes, state.edges, state.globals
        pooled = scatter(
            nodes, batch.batch, dim=0, dim_size=batch.num_graphs, reduce="sum"
        )
        return self.decoder(pooled), nodes, edges

    def forward(self, batch: Batch) -> Tensor:
        return self.encode(batch)[0]

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        prediction, nodes, edges = self.encode(batch)
        return ModelTrainingOutput(
            prediction,
            components={
                "nodes": self.node_aux(nodes),
                "node_labels": batch.gps_nodes,
                "edges": self.edge_aux(edges),
                "edge_labels": batch.gps_edges,
            },
        )


class NoisyFeatureObjective:
    name = "gpspp_mae_split_softmax_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "fit_scope": "none",
            "node_weight": 1.2,
            "edge_weight": 1.2,
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        loss = adapter.loss(output.prediction, targets, mask)
        if loss is None:
            return None
        observed = int(mask.sum())
        if observed != len(targets):
            raise ValueError("GPS++ PCQ requires one observed property per molecule")
        terms = {"property": LossTerm(loss * observed, observed)}
        for domain, sizes in (("node", NODE_SIZES), ("edge", EDGE_SIZES)):
            labels = output.components[domain + "_labels"]
            if not len(labels):
                continue
            splits = output.components[domain + "s"].float().split(sizes, dim=-1)
            total = torch.stack(
                [
                    F.cross_entropy(scores, column, reduction="sum")
                    for scores, column in zip(splits, labels.unbind(1), strict=True)
                ]
            ).sum()
            terms[domain] = LossTerm(total, labels.numel(), 1.2)
        return ObjectiveResult(terms)
