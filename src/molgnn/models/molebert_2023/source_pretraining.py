"""Executable Mole-BERT tokenizer and joint pretraining with named source repairs."""

from __future__ import annotations

import math
import random
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool

from ...provenance import file_hash
from .layers import MASK_ATOM, MASK_BOND, MoleBERTGINConv
from .model import SourceMoleBERTEncoder
from .pretraining import MaskedView, MoleBERTPretrainer
from .tokenizer import SOURCE_GROUP_BOUNDARIES, MoleBERTTokenizer


class _GraphDecoder(nn.Module):
    def __init__(self, hidden_dim: int, output_dim: int):
        super().__init__()
        self.conv = MoleBERTGINConv(hidden_dim, output_dim)
        self.enc_to_dec = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.activation = nn.PReLU()

    def forward(self, nodes: Tensor, edges: Tensor, bonds: Tensor) -> Tensor:
        return self.conv(self.enc_to_dec(self.activation(nodes)), edges, bonds)


class _SourceDecoders(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.atom = _GraphDecoder(hidden_dim, 119)
        self.chiral = _GraphDecoder(hidden_dim, 4)
        self.bond = nn.Linear(hidden_dim, 4)

    def forward(self, nodes: Tensor, edges: Tensor, bonds: Tensor) -> dict[str, Tensor]:
        return {
            "atom_logits": self.atom(nodes, edges, bonds),
            "chiral_logits": self.chiral(nodes, edges, bonds),
            "bond_logits": self.bond(nodes[edges[0]] + nodes[edges[1]]),
        }


class SourceTokenizer(MoleBERTTokenizer):
    """Supply the missing num_tokens argument in vqvae.py and use its actual CE branch."""

    profile = "molebert_vqvae_repaired_v1"
    encoder_type = SourceMoleBERTEncoder
    decoder_type = _SourceDecoders
    group_boundaries = SOURCE_GROUP_BOUNDARIES
    reconstruction_mode = "cross_entropy"
    batch_size = 256
    epochs = 60
    checkpoint_sha256: str | None = None

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> SourceTokenizer:
        checkpoint = Path(path).expanduser()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("stage") != "tokenizer" or state.get("profile") != cls.profile:
            raise ValueError("Expected a Mole-BERT source tokenizer checkpoint")
        if state.get("group_boundaries") != SOURCE_GROUP_BOUNDARIES:
            raise ValueError("Incompatible source codebook slices")
        tokenizer = cls(state["num_layers"], state["hidden_dim"], state["num_tokens"])
        tokenizer.load_state_dict(state["state_dict"])
        tokenizer.checkpoint_sha256 = file_hash(checkpoint)
        return tokenizer

    @torch.no_grad()
    def tokenize(self, batch: Batch) -> Tensor:
        # DiscreteGNN.get_codebook_indices uses the encoder channel, not the VQ nearest code.
        return self.encoder(
            batch.molebert_atom_attr, batch.edge_index, batch.molebert_bond_attr
        ).argmax(-1)

    def optimization(
        self,
    ) -> tuple[torch.optim.Adam, torch.optim.lr_scheduler.LambdaLR]:
        optimizer = torch.optim.Adam(
            [
                {"params": self.encoder.parameters()},
                {"params": self.quantizer.parameters()},
                {"params": self.decoder.atom.parameters()},
                {"params": self.decoder.bond.parameters()},
                {"params": self.decoder.chiral.parameters()},
            ],
            lr=0.001,
        )

        def cosine(epoch: int) -> float:
            return (1 + math.cos(epoch * math.pi / self.epochs)) * 0.5

        def constant(epoch: int) -> float:
            return 1.0

        # vqvae.py constructs a chirality scheduler but steps only encoder and atom decoder.
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, [cosine, constant, cosine, constant, constant]
        )
        return optimizer, schedule


def source_mask_batch(
    batch: Batch, rate: float, *, rng: random.Random | None = None
) -> MaskedView:
    """Mask both directions of incident bonds and supervise the first occurrence of each pair."""
    if not 0 <= rate < 1:
        raise ValueError("Mask rate must be in [0,1)")
    generator = random if rng is None else rng
    draws = []
    for graph_id in batch.batch.unique():
        nodes = (batch.batch == graph_id).nonzero().flatten().tolist()
        draws.extend(generator.sample(nodes, int(len(nodes) * rate + 1)))
    selected = batch.edge_index.new_tensor(draws)
    masked = batch.clone()
    masked.molebert_atom_attr[selected] = selected.new_tensor([MASK_ATOM, 0])
    node_mask = batch.batch.new_zeros(batch.num_nodes, dtype=torch.bool)
    node_mask[selected] = True
    incident = node_mask[batch.edge_index].any(dim=0)
    masked.molebert_bond_attr[incident] = selected.new_tensor([MASK_BOND, 0])
    source, target = batch.edge_index[:, incident]
    keys = source.minimum(target) * batch.num_nodes + source.maximum(target)
    unique, pair, counts = keys.unique(return_inverse=True, return_counts=True)
    if (counts != 2).any():
        raise ValueError("Expected bidirected molecular bonds for Mole-BERT")
    first = selected.new_full((unique.numel(),), batch.num_edges)
    first.scatter_reduce_(0, pair, incident.nonzero().flatten(), reduce="amin")
    return MaskedView(masked, selected, first.sort().values)


def source_contrastive_loss(light: Tensor, heavy: Tensor) -> Tensor:
    if light.size(0) < 2:
        raise ValueError("Mole-BERT graph contrast requires at least two molecules")
    scores = F.normalize(light, dim=1) @ F.normalize(heavy, dim=1).t() / 0.1
    diagonal = torch.eye(scores.size(0), device=scores.device, dtype=torch.bool)
    normalizer = scores.masked_fill(diagonal, -torch.inf).logsumexp(dim=1)
    return (normalizer - scores.diagonal()).mean()


class SourcePretrainer(MoleBERTPretrainer):
    """MAM/TMCL with zero-margin pairwise hinge in place of the rejected PyTorch constructor."""

    profile = "molebert_tmcl_repaired_v1"
    encoder_type = SourceMoleBERTEncoder
    tokenizer_train_mode = True
    batch_size = 256
    epochs = 100

    def __init__(self, num_layers: int = 5, hidden_dim: int = 300):
        super().__init__(num_layers=num_layers, hidden_dim=hidden_dim, mask_edge=True)
        self.bond_head_light = nn.Linear(hidden_dim, 4)
        self.bond_head_heavy = nn.Linear(hidden_dim, 4)

    def _encode(self, batch: Batch) -> tuple[Tensor, Tensor]:
        nodes = self.encoder(
            batch.molebert_atom_attr, batch.edge_index, batch.molebert_bond_attr
        )
        return nodes, self.projection_head(global_mean_pool(nodes, batch.batch))

    @staticmethod
    def _masked_loss(
        original: Batch,
        view: MaskedView,
        nodes: Tensor,
        labels: Tensor,
        atom_head: nn.Linear,
        bond_head: nn.Linear,
    ) -> tuple[Tensor, Tensor]:
        atom_loss = F.cross_entropy(
            atom_head(nodes[view.masked_nodes]).double(), labels[view.masked_nodes]
        )
        if not view.masked_edges.numel():
            return atom_loss, atom_loss.new_zeros(())
        first, second = original.edge_index[:, view.masked_edges]
        logits = bond_head(nodes[first] + nodes[second])
        bond_loss = F.cross_entropy(
            logits.double(), original.molebert_bond_attr[view.masked_edges, 0]
        )
        return atom_loss, bond_loss

    def forward(
        self,
        batch: Batch,
        tokenizer: SourceTokenizer,
        *,
        rng: random.Random | None = None,
    ) -> dict[str, Tensor]:
        if (
            not isinstance(tokenizer, SourceTokenizer)
            or tokenizer.encoder.hidden_dim > 512
        ):
            raise ValueError("Expected a source DiscreteGNN with at most 512 channels")
        light = source_mask_batch(batch, 0.15, rng=rng)
        heavy = source_mask_batch(batch, 0.30, rng=rng)
        nodes_light, graph_light = self._encode(light.batch)
        nodes_heavy, graph_heavy = self._encode(heavy.batch)
        contrast = source_contrastive_loss(graph_light, graph_heavy)
        with torch.no_grad():
            tokenizer.train(self.training)
            labels = tokenizer.tokenize(batch)
            _, graph_clean = self._encode(batch)
        positive = F.pairwise_distance(graph_clean, graph_light)
        negative = F.pairwise_distance(graph_clean, graph_heavy)
        triplet = (positive - negative).clamp_min(0).mean()
        atom_light, bond_light = self._masked_loss(
            batch,
            light,
            nodes_light,
            labels,
            self.atom_head_light,
            self.bond_head_light,
        )
        atom_heavy, bond_heavy = self._masked_loss(
            batch,
            heavy,
            nodes_heavy,
            labels,
            self.atom_head_heavy,
            self.bond_head_heavy,
        )
        masking = atom_light + atom_heavy + bond_light + bond_heavy
        return {
            "loss": contrast + self.mu * triplet + masking,
            "loss_mam": masking,
            "loss_con": contrast,
            "loss_tri": triplet,
            "loss_bond": bond_light + bond_heavy,
        }
