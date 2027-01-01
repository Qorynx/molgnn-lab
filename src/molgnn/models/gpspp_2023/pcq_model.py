"""GPS++ with one attention domain per molecule and the PCQ noisy-feature objectives."""

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from ...objectives import LossTerm, ObjectiveResult
from ...tasks import TaskAdapter
from ..base import BaseMolecularModel, ModelTrainingOutput
from .layers import GPSPlusPlusBlock, LayerNormMLP, _RowDropout
from .model import _drop_path_rate
from .pcq_features import EDGE_SIZES, NODE_SIZES


class Categories(nn.Module):
    def __init__(
        self, sizes: tuple[int, ...], channels: int, width: int, expansion: int
    ) -> None:
        super().__init__()
        self.tables = nn.ModuleList(nn.Embedding(size, channels) for size in sizes)
        self.project = LayerNormMLP(channels, width, hidden_dim=expansion * width)
        self.register_buffer("sizes", torch.tensor(sizes), persistent=False)

    def forward(self, labels: Tensor, probability: float) -> Tensor:
        if self.training and probability:
            noise = torch.rand(labels.shape, device=labels.device)
            selected = torch.rand_like(noise) < probability
            labels = torch.where(selected, (noise * self.sizes).long(), labels)
        columns = labels.unbind(-1)
        embedding = torch.stack(
            [table(ids) for table, ids in zip(self.tables, columns, strict=True)]
        ).sum(0)
        return self.project(embedding)


class GaussianKernels(nn.Module):
    def __init__(self, kernels: int, scale: float, epsilon: float) -> None:
        super().__init__()
        self.means = nn.Parameter(torch.empty(kernels).uniform_(0.0, 1.5))
        self.widths = nn.Parameter(torch.empty(kernels).uniform_(0.0, 1.5))
        self.scale = scale
        self.epsilon = epsilon

    def forward(self, distances: Tensor) -> Tensor:
        sigma = self.widths.abs() + self.epsilon
        delta = (distances.unsqueeze(-1) - self.means) / sigma
        return (
            self.scale
            * torch.exp(-0.5 * delta.square())
            / (math.sqrt(2 * math.pi) * sigma)
        )


def _extra(width: int, output: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(width),
        nn.Linear(width, 2 * output),
        nn.LayerNorm(2 * output),
        nn.ReLU(),
        nn.Linear(2 * output, output),
        _RowDropout(dropout),
    )


class PCQEncoder(nn.Module):
    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        global_dim: int,
        heads: int,
        expansion: int,
        channels: int,
        encoder: int,
        kernels: int,
        gaussian_scale: float,
        gaussian_eps: float,
        dropout: float,
        noise: float,
    ) -> None:
        super().__init__()
        self.noise = noise
        self.atoms = Categories(NODE_SIZES, channels, node_dim, expansion)
        self.bonds = Categories(EDGE_SIZES, channels, edge_dim, expansion)
        self.centrality = nn.Embedding(62, channels)
        self.eigenvalues = _extra(7, encoder, dropout)
        self.eigenvectors = _extra(7, encoder, dropout)
        self.walks = _extra(16, encoder, dropout)
        self.bond_rbf = GaussianKernels(kernels, gaussian_scale, gaussian_eps)
        self.bond_lengths = _extra(kernels, encoder, dropout)
        self.dist_rbf = GaussianKernels(kernels, gaussian_scale, gaussian_eps)
        self.distance_sum = nn.Linear(kernels, encoder, bias=False)
        self.dist_mlp = nn.Sequential(
            nn.Linear(kernels, kernels), nn.GELU(), nn.Linear(kernels, heads)
        )
        self.spd = nn.Embedding(101, heads)
        self.nodes = nn.Linear(node_dim + channels + 4 * encoder, node_dim)
        self.edges = nn.Linear(edge_dim + encoder, edge_dim)
        self.globals = nn.Embedding(1, global_dim)
        self.register_buffer("weights", torch.tensor([1.0, 3.0, 1.0]), persistent=False)

    def _geometry(self, batch: Batch, modes: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        query, key = batch.gpspp_pair_index
        source, target = batch.gps_edge_index
        keep_distances = modes[batch.batch].ne(0)
        bias = self.spd(batch.gpspp_spd) * modes[batch.batch[query]].ne(1)[:, None]
        if not self.training and not keep_distances.any():
            length = bias.new_zeros((len(source), self.distance_sum.out_features))
            centrality = bias.new_zeros(
                (len(batch.batch), self.distance_sum.out_features)
            )
            return length, centrality, bias
        pos = getattr(batch, "pos", None)
        if (
            pos is None
            or pos.shape != (batch.num_nodes, 3)
            or not torch.isfinite(pos).all()
        ):
            raise ValueError("GPS++ geometric modes require finite shared coordinates")
        lengths = (pos[source] - pos[target]).norm(dim=1)
        length = (
            self.bond_lengths(self.bond_rbf(lengths)) * keep_distances[source, None]
        )
        distances = (pos[query] - pos[key]).norm(dim=1) / (2 * 3.6966338)
        radial = self.dist_rbf(distances)
        bias = bias + self.dist_mlp(radial) * keep_distances[query, None]
        distance_sum = scatter(
            radial, query, dim=0, dim_size=batch.num_nodes, reduce="sum"
        )
        return length, self.distance_sum(distance_sum) * keep_distances[:, None], bias

    def forward(
        self, batch: Batch, modes: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        graphs = batch.num_graphs
        if modes is None:
            modes = batch.batch.new_zeros(graphs)
            if self.training:
                modes = torch.multinomial(self.weights, graphs, replacement=True)
        if modes.shape != (graphs,) or not ((modes >= 0) & (modes <= 2)).all():
            raise ValueError("GPS++ needs one modality (0, 1 or 2) per graph")
        length, dist_sum, pair_bias = self._geometry(batch, modes)
        vectors = batch.gps_lap_vectors
        if self.training:
            signs = vectors.new_empty((vectors.shape[1],)).bernoulli_().mul_(2).sub_(1)
            vectors = vectors * signs
        # ConcatFeatures iterates sorted input keys, including the base features.
        node_inputs = (
            self.centrality(batch.gps_centrality),
            dist_sum,
            self.eigenvalues(batch.gps_lap_values),
            self.eigenvectors(vectors),
            self.atoms(batch.gps_nodes, self.noise),
            self.walks(batch.gps_walks),
        )
        edge_inputs = (self.bonds(batch.gps_edges, self.noise), length)
        nodes = self.nodes(torch.cat(node_inputs, dim=1))
        edges = self.edges(torch.cat(edge_inputs, dim=1))
        globals_ = self.globals.weight.expand(graphs, -1)
        return nodes, edges, globals_, pair_bias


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
