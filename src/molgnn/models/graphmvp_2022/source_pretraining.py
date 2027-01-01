"""GraphMVP CL_1_VAE_1 training branch selected in the published Eq. 7 archive."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch

from ...data import MolecularData
from .model import GraphMVPSchNetEncoder, SourceGraphMVPEncoder
from .pretraining import (
    GraphMVPPretrainer,
    VariationalRepresentationReconstruction,
    _induced_pair,
)


def _directional_ebm(
    first: Tensor, second: Tensor, temperature: float, negative_count: int
) -> tuple[Tensor, Tensor]:
    shifted = torch.cat(
        [second.roll(-shift, 0) for shift in range(1, negative_count + 1)]
    )
    positive = (first * second).sum(dim=1) / temperature
    negative = (first.repeat(negative_count, 1) * shifted).sum(dim=1) / temperature
    loss = F.binary_cross_entropy_with_logits(positive, torch.ones_like(positive))
    loss = loss + negative_count * F.binary_cross_entropy_with_logits(
        negative, torch.zeros_like(negative)
    )
    correct = (positive > 0).sum() + (negative < 0).sum()
    return loss, correct.float() / (positive.numel() + negative.numel())


def cyclic_ebm_nce(
    first: Tensor,
    second: Tensor,
    *,
    temperature: float = 0.2,
    normalize: bool = True,
    negative_count: int = 1,
) -> tuple[Tensor, Tensor]:
    """Both directions use K cyclic shifts, including the identity when K equals B."""
    if first.ndim != 2 or first.shape != second.shape:
        raise ValueError("Both views must have the same shape [B, D]")
    if temperature <= 0 or not 1 <= negative_count <= first.size(0):
        raise ValueError(
            "Require positive temperature and 1 <= negative_count <= batch size"
        )
    if normalize:
        first = F.normalize(first, dim=-1)
        second = F.normalize(second, dim=-1)
    forward, acc_forward = _directional_ebm(first, second, temperature, negative_count)
    reverse, acc_reverse = _directional_ebm(second, first, temperature, negative_count)
    return (forward + reverse) * 0.5, (acc_forward + acc_reverse) * 0.5


def eq7_subgraph_pair(
    data: MolecularData,
    *,
    mask_ratio: float = 0.15,
    rng: np.random.RandomState | None = None,
) -> tuple[MolecularData, MolecularData]:
    """Retain floor(n * (1 - ratio)) + 1 nodes in the same two views."""
    count = data.x.size(0)
    if not 0 <= mask_ratio < 1 or count == 0:
        raise ValueError("A nonempty graph and mask_ratio in [0,1) are required")
    if mask_ratio == 0:
        return data.clone(), data.clone()
    generator = np.random if rng is None else rng
    neighbors = [set() for _ in range(count)]
    for source, destination in data.edge_index.t().tolist():
        neighbors[source].add(destination)
    root = int(generator.randint(count, size=1)[0])
    selected = [root]
    frontier = set(neighbors[root])
    keep_count = min(count, int(count * (1 - mask_ratio)) + 1)
    while len(selected) < keep_count:
        if not frontier:
            remaining = list(set(range(count)).difference(selected))
            frontier = {int(generator.choice(remaining))}
        chosen = int(generator.choice(list(frontier)))
        selected.append(chosen)
        frontier = frontier.union(neighbors[chosen]).difference(set(selected))
    return _induced_pair(data, selected)


def eq7_radius_graph(pos: Tensor, batch: Tensor, cutoff: float) -> Tensor:
    """Strict PyG radius with a deterministic nearest-32 policy for saturated neighborhoods."""
    edges = []
    for graph_id in batch.unique():
        nodes = (batch == graph_id).nonzero().flatten()
        points = pos[nodes]
        distances = torch.cdist(
            points, points, compute_mode="donot_use_mm_for_euclid_dist"
        )
        distances.fill_diagonal_(torch.inf)
        nearest = distances.argsort(dim=1, stable=True)[:, :32]
        targets, ranks = (distances.gather(1, nearest) < cutoff).nonzero(as_tuple=True)
        edges.append(torch.stack((nodes[nearest[targets, ranks]], nodes[targets])))
    return torch.cat(edges, dim=1)


class Eq7SchNet(GraphMVPSchNetEncoder):
    def __init__(self, **kwargs: object):
        super().__init__(**kwargs)
        self.embedding.reset_parameters()
        for block in self.interactions:
            network = block.conv.filter_network
            # The second filter bias keeps its Linear initialization in models/schnet.py.
            for linear in (
                network[0],
                network[2],
                block.conv.lin1,
                block.conv.lin2,
                block.lin,
            ):
                nn.init.xavier_uniform_(linear.weight)
                if linear.bias is not None and linear is not network[2]:
                    nn.init.zeros_(linear.bias)
        for linear in (self.lin1, self.lin2):
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)

    def forward(
        self,
        atomic_number_index: Tensor,
        pos: Tensor,
        batch: Tensor | None = None,
        edge_index: Tensor | None = None,
    ) -> Tensor:
        if batch is None:
            batch = torch.zeros_like(atomic_number_index)
        if edge_index is None:
            edge_index = eq7_radius_graph(pos.detach(), batch, self.cutoff)
        return super().forward(atomic_number_index, pos, batch, edge_index)


class Eq7VAE(VariationalRepresentationReconstruction):
    def log_variance(self, source: Tensor) -> Tensor:
        return self.fc_var(source)


class Eq7Pretrainer(GraphMVPPretrainer):
    """Simple 2D GIN plus SchNet. Positions must be supplied by the pretraining data."""

    encoder_class = SourceGraphMVPEncoder
    schnet_class = Eq7SchNet
    reconstruction_class = Eq7VAE
    ebm_loss = staticmethod(cyclic_ebm_nce)
    batch_size = 256
    epochs = 100

    def __init__(self, *, hidden_dim: int = 300, num_layers: int = 5):
        super().__init__(
            hidden_dim=hidden_dim, num_layers=num_layers, temperature=0.2, beta=2.0
        )

    def spatial_representation(self, batch: Batch, graph_batch: Tensor) -> Tensor:
        pos = getattr(batch, "pos", None)
        if pos is None:
            pos = getattr(batch, "positions", None)
        if not isinstance(pos, Tensor):
            raise TypeError("GraphMVP Eq. 7 requires pretraining coordinates")
        return self.encoder_3d(
            batch.graphmvp_simple_atom_attr[:, 0], pos.float(), graph_batch
        )

    def optimizer(self) -> torch.optim.Adam:
        return torch.optim.Adam(
            [
                {"params": self.encoder_2d.parameters(), "lr": 0.001},
                {"params": self.encoder_3d.parameters(), "lr": 0.0001},
                {"params": self.reconstruct_2d_to_3d.parameters(), "lr": 0.001},
                {"params": self.reconstruct_3d_to_2d.parameters(), "lr": 0.0001},
            ]
        )
