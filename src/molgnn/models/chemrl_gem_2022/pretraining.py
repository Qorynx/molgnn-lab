"""ChemRL-GEM self-supervised objectives and local masking utilities."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch

from .constants import (
    ATOM_MASK_RATIO,
    ATOMIC_DISTANCE_CUTOFF,
    CONTEXT_VOCAB_SIZE,
    DEFAULT_ATOMIC_DISTANCE_BINS,
    DEFAULT_EMBED_DIM,
    DEFAULT_LAYER_NUM,
    FINGERPRINT_SIZE,
)
from .fingerprints import gem_fingerprint
from .layers import PredictionMLP, paddle_linear_init
from .model import GeoGNNEncoder


@dataclass(frozen=True)
class MaskedGEMView:
    batch: Batch
    masked_nodes: Tensor
    masked_edges: Tensor


def mask_chemrl_gem_batch(
    batch: Batch,
    rate: float = ATOM_MASK_RATIO,
    *,
    generator: torch.Generator | None = None,
    target_nodes: Tensor | None = None,
) -> MaskedGEMView:
    """Mask selected atoms and their one-hop bond/angle neighborhoods."""

    if not 0 < float(rate) <= 1:
        raise ValueError("mask rate must be in (0, 1]")
    required = (
        "batch",
        "chemrl_gem_atom_attr",
        "chemrl_gem_edge_index",
        "chemrl_gem_bond_attr",
        "chemrl_gem_bond_length",
        "chemrl_gem_angle_edge_index",
        "chemrl_gem_bond_angle",
    )
    if not all(isinstance(getattr(batch, name, None), Tensor) for name in required):
        raise ValueError("batch is missing ChemRL-GEM fields for masking")
    graph_ids = batch.batch
    if target_nodes is None:
        selections = []
        for graph_id in range(batch.num_graphs):
            nodes = torch.where(graph_ids == graph_id)[0]
            count = max(1, int(nodes.numel() * rate))
            order = torch.randperm(
                nodes.numel(), generator=generator, device=nodes.device
            )
            selections.append(nodes[order[:count]])
        target_nodes = torch.cat(selections)
    else:
        target_nodes = target_nodes.flatten().to(graph_ids.device)
        if (
            target_nodes.dtype != torch.long
            or target_nodes.numel() == 0
            or (target_nodes.min() < 0 or target_nodes.max() >= graph_ids.numel())
        ):
            raise ValueError("GEM mask targets must be valid node indices")
    source, target = batch.chemrl_gem_edge_index
    selected = torch.isin(source, target_nodes) | torch.isin(target, target_nodes)
    masked_edges = torch.where(selected)[0]
    angle_src, angle_dst = batch.chemrl_gem_angle_edge_index
    masked = batch.clone()
    masked.chemrl_gem_atom_attr[batch.chemrl_gem_edge_index[:, selected].flatten()] = 0
    masked.chemrl_gem_bond_attr[selected] = 0
    masked.chemrl_gem_bond_length[selected] = 0
    masked.chemrl_gem_bond_angle[selected[angle_src] | selected[angle_dst]] = 0
    return MaskedGEMView(masked, target_nodes, masked_edges)


def _angle_targets(batch: Batch) -> tuple[Tensor, Tensor]:
    edges = batch.chemrl_gem_edge_index
    incoming, outgoing = batch.chemrl_gem_angle_edge_index
    start, center = edges[:, incoming]
    end = edges[1, outgoing]
    # Bar counts each ordered pair of distinct incident bonds once. Its vectors
    # point outwards at the center, unlike the directed turns in the encoder.
    paths = torch.stack((start, center, end), dim=1)
    triplets = torch.unique(paths[start != end], sorted=True, dim=0)
    start, center, end = triplets.unbind(dim=1)
    first = batch.pos[start] - batch.pos[center]
    second = batch.pos[end] - batch.pos[center]
    norm_a = torch.linalg.vector_norm(first, dim=1, keepdim=True)
    norm_b = torch.linalg.vector_norm(second, dim=1, keepdim=True)
    cosine = ((first / (norm_a + 1.0e-5)) * (second / (norm_b + 1.0e-5))).sum(dim=1)
    angles = torch.arccos(cosine.clamp(-1.0, 1.0))
    angles[(norm_a * norm_b).flatten() == 0] = 0
    return triplets, angles


def build_geometry_pretraining_targets(batch: Batch) -> dict[str, Tensor]:
    """Derive source-compatible Bar/Blr/Adc targets from a GEM batch."""

    edge_index = batch.chemrl_gem_edge_index
    lengths = batch.chemrl_gem_bond_length
    triplets, angles = _angle_targets(batch)
    graph_batch = batch.batch
    pair_i: list[Tensor] = []
    pair_j: list[Tensor] = []
    distances: list[Tensor] = []
    for graph_id in range(int(graph_batch.max().item()) + 1):
        nodes = torch.nonzero(graph_batch == graph_id, as_tuple=False).flatten()
        pair_i.append(nodes.repeat_interleave(nodes.numel()))
        pair_j.append(nodes.repeat(nodes.numel()))
        distances.append(
            torch.linalg.vector_norm(
                batch.pos[pair_i[-1]] - batch.pos[pair_j[-1]], dim=-1
            )
        )
    return {
        "Ba_node_i": triplets[:, 0],
        "Ba_node_j": triplets[:, 1],
        "Ba_node_k": triplets[:, 2],
        "Ba_bond_angle": angles,
        "Bl_node_i": edge_index[0],
        "Bl_node_j": edge_index[1],
        "Bl_bond_length": lengths,
        "Ad_node_i": torch.cat(pair_i) if pair_i else edge_index.new_empty((0,)),
        "Ad_node_j": torch.cat(pair_j) if pair_j else edge_index.new_empty((0,)),
        "Ad_atom_dist": torch.cat(distances) if distances else lengths.new_empty((0,)),
    }


def _context_ids(batch: Batch, nodes: Tensor, vocab: int) -> Tensor:
    source, target = batch.chemrl_gem_edge_index
    numbers = batch.chemrl_gem_atom_attr[:, 0]
    bonds = batch.chemrl_gem_bond_attr[:, 1]
    labels = []
    for node in nodes:
        left, right = source == node, target == node
        # CompoundKit counts both directions, including the self-loop twice.
        neighbors = torch.cat((target[left], source[right]))
        types = torch.cat((bonds[left], bonds[right]))
        atoms = ":".join(map(str, numbers[neighbors].sort().values.tolist()))
        edges = ":".join(map(str, types.sort().values.tolist()))
        key = f"A{int(numbers[node])}N{atoms}E{edges}"
        digest = hashlib.md5(key.encode("utf-8"), usedforsecurity=False).digest()
        labels.append(int.from_bytes(digest, "big") % vocab)
    return nodes.new_tensor(labels)


def prepare_pretraining_batch(
    batch: Batch,
    *,
    generator: torch.Generator | None = None,
    target_nodes: Tensor | None = None,
    cm_vocab: int = CONTEXT_VOCAB_SIZE,
) -> tuple[Batch, Batch, dict[str, Tensor]]:
    """Build both views and all five label sets without modifying the source sample."""
    from ...transforms.native_features import native_graph

    view = mask_chemrl_gem_batch(batch, generator=generator, target_nodes=target_nodes)
    targets = build_geometry_pretraining_targets(batch)
    targets["Cm_node_i"] = view.masked_nodes
    targets["Cm_context_id"] = _context_ids(batch, view.masked_nodes, cm_vocab)
    fingerprints = [
        gem_fingerprint(native_graph(sample)[0]) for sample in batch.to_data_list()
    ]
    targets["Fg_label"] = batch.chemrl_gem_bond_length.new_tensor(fingerprints)
    # The release deep-copies only the atom graph. Both encodings see the
    # same masked line-graph angles while labels use the original coordinates.
    original = batch.clone()
    original.chemrl_gem_bond_angle = view.batch.chemrl_gem_bond_angle
    return original, view.batch, targets


class ChemRLGEMPretrainer(nn.Module):
    """Train Cm/Fg/Bar/Blr/Adc with generated labels or a prepared pair of views."""

    def __init__(
        self,
        *,
        embed_dim: int = DEFAULT_EMBED_DIM,
        layer_num: int = DEFAULT_LAYER_NUM,
        dropout: float = 0.2,
        hidden_size: int = 256,
        tasks: tuple[str, ...] = ("Cm", "Fg", "Bar", "Blr", "Adc"),
        cm_vocab: int = CONTEXT_VOCAB_SIZE,
        fg_size: int = FINGERPRINT_SIZE,
        adc_vocab: int = DEFAULT_ATOMIC_DISTANCE_BINS,
    ) -> None:
        super().__init__()
        allowed = {"Cm", "Fg", "Bar", "Blr", "Adc"}
        if not tasks or any(task not in allowed for task in tasks):
            raise ValueError(
                "tasks must be a non-empty subset of Cm, Fg, Bar, Blr, Adc"
            )
        self.pretrain_tasks = tuple(dict.fromkeys(tasks))
        self.encoder = GeoGNNEncoder(
            embed_dim=embed_dim,
            layer_num=layer_num,
            dropout_rate=dropout,
        )
        self.cm_vocab = int(cm_vocab)
        self.adc_vocab = int(adc_vocab)
        if "Cm" in self.pretrain_tasks:
            self.Cm_linear = nn.Linear(embed_dim, self.cm_vocab + 3)
        if "Fg" in self.pretrain_tasks:
            self.Fg_linear = nn.Linear(embed_dim, fg_size)
        if "Bar" in self.pretrain_tasks:
            self.Bar_mlp = PredictionMLP(embed_dim * 3, hidden_size, 1, dropout)
        if "Blr" in self.pretrain_tasks:
            self.Blr_mlp = PredictionMLP(embed_dim * 2, hidden_size, 1, dropout)
        if "Adc" in self.pretrain_tasks:
            self.Adc_mlp = PredictionMLP(
                embed_dim * 2, hidden_size, self.adc_vocab + 3, dropout
            )
        self.apply(paddle_linear_init)

    def forward(
        self,
        batch: Batch,
        targets: Mapping[str, Tensor] | None = None,
        *,
        masked_batch: Batch | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        if targets is None:
            if masked_batch is not None:
                raise ValueError(
                    "A supplied masked batch requires matching GEM targets"
                )
            batch, masked_batch, targets = prepare_pretraining_batch(
                batch, generator=generator, cm_vocab=self.cm_vocab
            )
        elif masked_batch is None:
            masked_batch = mask_chemrl_gem_batch(
                batch, generator=generator, target_nodes=targets.get("Cm_node_i")
            ).batch
            batch = batch.clone()
            batch.chemrl_gem_bond_angle = masked_batch.chemrl_gem_bond_angle
        clean_node, _, clean_graph = self._encode(batch)
        masked_node, _, masked_graph = self._encode(masked_batch)
        losses: dict[str, Tensor] = {}
        if "Cm" in self.pretrain_tasks:
            node_i, context = _target_pair(
                targets, "Cm_node_i", "Cm_context_id", batch.batch.device
            )
            losses["Cm_loss"] = nn.functional.cross_entropy(
                self.Cm_linear(clean_node[node_i]), context
            )
            losses["Cm_loss"] = losses["Cm_loss"] + nn.functional.cross_entropy(
                self.Cm_linear(masked_node[node_i]), context
            )
        if "Fg" in self.pretrain_tasks:
            labels = _target(targets, "Fg_label", batch.batch.device)
            losses["Fg_loss"] = nn.functional.binary_cross_entropy_with_logits(
                self.Fg_linear(clean_graph), labels
            )
            losses["Fg_loss"] = losses[
                "Fg_loss"
            ] + nn.functional.binary_cross_entropy_with_logits(
                self.Fg_linear(masked_graph), labels
            )
        if "Bar" in self.pretrain_tasks:
            losses["Bar_loss"] = self._bar_loss(
                clean_node, masked_node, targets, batch.batch.device
            )
        if "Blr" in self.pretrain_tasks:
            losses["Blr_loss"] = self._blr_loss(
                clean_node, masked_node, targets, batch.batch.device
            )
        if "Adc" in self.pretrain_tasks:
            losses["Adc_loss"] = self._adc_loss(
                clean_node, masked_node, targets, batch.batch.device
            )
        if not losses:
            raise ValueError("no active ChemRL-GEM pretraining task")
        losses["loss"] = sum(losses.values())
        return losses

    def _encode(self, batch: Batch) -> tuple[Tensor, Tensor, Tensor]:
        return self.encoder(
            batch.chemrl_gem_atom_attr,
            batch.chemrl_gem_edge_index,
            batch.chemrl_gem_bond_attr,
            batch.chemrl_gem_bond_length,
            batch.chemrl_gem_angle_edge_index,
            batch.chemrl_gem_bond_angle,
            batch.batch,
        )

    def _bar_loss(
        self,
        clean: Tensor,
        masked: Tensor,
        targets: Mapping[str, Tensor],
        device: torch.device,
    ) -> Tensor:
        i, j, k = (
            _target(targets, name, device)
            for name in ("Ba_node_i", "Ba_node_j", "Ba_node_k")
        )
        if i.numel() == 0:
            return (clean.sum() + masked.sum()) * 0.0
        label = _target(targets, "Ba_bond_angle", device).reshape(-1, 1) / torch.pi
        inputs = torch.cat((clean[i], clean[j], clean[k]), dim=1)
        masked_inputs = torch.cat((masked[i], masked[j], masked[k]), dim=1)
        return nn.functional.smooth_l1_loss(
            self.Bar_mlp(inputs), label
        ) + nn.functional.smooth_l1_loss(self.Bar_mlp(masked_inputs), label)

    def _blr_loss(
        self,
        clean: Tensor,
        masked: Tensor,
        targets: Mapping[str, Tensor],
        device: torch.device,
    ) -> Tensor:
        i, j = (_target(targets, name, device) for name in ("Bl_node_i", "Bl_node_j"))
        label = _target(targets, "Bl_bond_length", device).reshape(-1, 1)
        inputs = torch.cat((clean[i], clean[j]), dim=1)
        masked_inputs = torch.cat((masked[i], masked[j]), dim=1)
        return nn.functional.smooth_l1_loss(
            self.Blr_mlp(inputs), label
        ) + nn.functional.smooth_l1_loss(self.Blr_mlp(masked_inputs), label)

    def _adc_loss(
        self,
        clean: Tensor,
        masked: Tensor,
        targets: Mapping[str, Tensor],
        device: torch.device,
    ) -> Tensor:
        i, j = (_target(targets, name, device) for name in ("Ad_node_i", "Ad_node_j"))
        distance = (
            _target(targets, "Ad_atom_dist", device)
            .reshape(-1)
            .clamp(0.0, ATOMIC_DISTANCE_CUTOFF)
        )
        labels = (distance / ATOMIC_DISTANCE_CUTOFF * self.adc_vocab).to(torch.long)
        inputs = torch.cat((clean[i], clean[j]), dim=1)
        masked_inputs = torch.cat((masked[i], masked[j]), dim=1)
        return nn.functional.cross_entropy(
            self.Adc_mlp(inputs), labels
        ) + nn.functional.cross_entropy(self.Adc_mlp(masked_inputs), labels)


def _target(targets: Mapping[str, Tensor], name: str, device: torch.device) -> Tensor:
    value = targets.get(name)
    if not isinstance(value, Tensor):
        raise ValueError(f"pretraining targets must provide {name}")
    return value.to(device)


def _target_pair(
    targets: Mapping[str, Tensor], first: str, second: str, device: torch.device
) -> tuple[Tensor, Tensor]:
    return _target(targets, first, device).reshape(-1).long(), _target(
        targets, second, device
    ).reshape(-1).long()


__all__ = [
    "ChemRLGEMPretrainer",
    "MaskedGEMView",
    "build_geometry_pretraining_targets",
    "mask_chemrl_gem_batch",
    "prepare_pretraining_batch",
]
