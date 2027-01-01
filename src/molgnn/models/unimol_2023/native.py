"""Dictionary-based Uni-Mol backbone shared by property fine-tuning and masked pretraining."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from ..base import BaseMolecularModel, ModelTrainingOutput
from .layers import GaussianLayer, NonLinearHead, TransformerEncoderLayer
from .tokens import FIELDS, PAD, SYMBOLS, TokenBatch, padded_tokens


def init_bert(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    if isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=0.02)
        if module.padding_idx is not None:
            nn.init.zeros_(module.weight[module.padding_idx])
    if isinstance(module, nn.MultiheadAttention):
        nn.init.normal_(module.in_proj_weight, std=0.02)
        nn.init.zeros_(module.in_proj_bias)


def _norm_loss(features: Tensor, valid: Tensor) -> Tensor:
    norm = (features.float().square().sum(-1) + 1e-10).sqrt()
    error = ((norm - features.size(-1) ** 0.5).abs() - 1.0).relu()
    dims = tuple(range(1, valid.ndim))
    return ((error * valid).sum(dims) / (valid.sum(dims) + 1e-10)).mean()


@dataclass(frozen=True)
class EncoderState:
    nodes: Tensor
    pairs: Tensor
    delta: Tensor
    node_penalty: Tensor
    pair_penalty: Tensor


class MolecularEncoder(nn.Module):
    def __init__(
        self,
        width: int,
        ffn: int,
        layers: int,
        heads: int,
        dropout: float,
        emb_dropout: float,
        attention_dropout: float,
        activation_dropout: float,
        pretrain: bool,
    ) -> None:
        super().__init__()
        self.emb_layer_norm = nn.LayerNorm(width)
        self.emb_dropout = nn.Dropout(emb_dropout)
        self.final_layer_norm = nn.LayerNorm(width)
        self.final_head_layer_norm = nn.LayerNorm(heads) if pretrain else None
        self.layers = nn.ModuleList(
            TransformerEncoderLayer(
                width, ffn, heads, dropout, attention_dropout, activation_dropout
            )
            for _ in range(layers)
        )

    def forward(self, embedded: Tensor, bias: Tensor, valid: Tensor) -> EncoderState:
        nodes = self.emb_dropout(self.emb_layer_norm(embedded)) * valid.unsqueeze(-1)
        padding = ~valid
        total = bias
        for layer in self.layers:
            nodes, total = layer(nodes, total, padding)
        batch, length = valid.shape
        pairs = total.view(batch, -1, length, length).permute(0, 2, 3, 1)
        pairs = pairs.masked_fill(padding[:, None, :, None], 0.0)
        initial = bias.view(batch, -1, length, length).permute(0, 2, 3, 1)
        delta = (pairs - initial).masked_fill(padding[:, None, :, None], 0.0)
        pair_penalty = _norm_loss(delta, valid[:, :, None] & valid[:, None, :])
        if self.final_head_layer_norm is not None:
            delta = self.final_head_layer_norm(delta)
        return EncoderState(
            self.final_layer_norm(nodes),
            pairs,
            delta,
            _norm_loss(nodes, valid),
            pair_penalty,
        )


class MolecularBackbone(nn.Module):
    def __init__(
        self,
        *,
        embed_dim: int = 512,
        ffn_embed_dim: int = 2048,
        num_layers: int = 15,
        num_heads: int = 64,
        dropout: float = 0.1,
        emb_dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.0,
        pretrain: bool = False,
    ) -> None:
        super().__init__()
        if (
            min(embed_dim, ffn_embed_dim, num_layers, num_heads) < 1
            or embed_dim % num_heads
        ):
            raise ValueError(
                "Uni-Mol requires positive dimensions and a width divisible by the head count"
            )
        self.embed_tokens = nn.Embedding(len(SYMBOLS), embed_dim, padding_idx=PAD)
        self.encoder = MolecularEncoder(
            embed_dim,
            ffn_embed_dim,
            num_layers,
            num_heads,
            dropout,
            emb_dropout,
            attention_dropout,
            activation_dropout,
            pretrain,
        )
        self.gbf_proj = NonLinearHead(128, num_heads)
        self.gbf = GaussianLayer(128, edge_types=len(SYMBOLS) ** 2)
        self.apply(init_bert)

    def forward(self, inputs: TokenBatch) -> EncoderState:
        types, distances = inputs.pair_features()
        bias = self.gbf_proj(self.gbf(distances.unsqueeze(-1), types))
        bias = bias.permute(0, 3, 1, 2).flatten(0, 1)
        return self.encoder(self.embed_tokens(inputs.tokens), bias, inputs.valid)


def release_name(key: str) -> str:
    return key.replace(".self_attn.in_proj_", ".self_attn.in_proj.")


def load_molecular_state(
    module: nn.Module, state: Mapping[str, Tensor], *, encoder_only: bool
) -> int:
    expected = module.state_dict()
    assigned = {}
    for name, target in expected.items():
        source = state.get(release_name(name))
        if (
            not isinstance(source, Tensor)
            or target.shape != source.shape
            or not source.is_floating_point()
        ):
            raise ValueError(f"Missing or incompatible Uni-Mol tensor {name}")
        if not torch.isfinite(source).all():
            raise ValueError(f"Nonfinite Uni-Mol parameter {name}")
        assigned[name] = source
    unused = set(state) - {release_name(name) for name in assigned}
    if encoder_only:
        heads = (
            "encoder.final_head_layer_norm.",
            "lm_head.",
            "pair2coord_proj.",
            "dist_head.",
        )
        unused = {name for name in unused if not name.startswith(heads)}
    if unused:
        raise ValueError(f"Unexpected Uni-Mol parameters {sorted(unused)[:3]}")
    module.load_state_dict(assigned, strict=True)
    return len(assigned)


class MolecularProperty(BaseMolecularModel):
    required_batch_fields = FIELDS

    def __init__(
        self,
        num_targets: int,
        *,
        head: str,
        target_width: int,
        pooler_dropout: float,
        initialization: str,
        pretrained_checkpoint: str | Path | None = None,
        embed_dim: int = 512,
        ffn_embed_dim: int = 2048,
        num_layers: int = 15,
        num_heads: int = 64,
        dropout: float = 0.1,
        emb_dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if (
            head not in ("two_class", "multilabel", "regression")
            or num_targets != target_width
        ):
            raise ValueError(
                f"Uni-Mol {head} requires {target_width} prediction targets"
            )
        if initialization not in {"pretrained", "scratch"} or (
            initialization == "pretrained"
        ) != bool(pretrained_checkpoint):
            raise ValueError(
                "Uni-Mol transfer requires initialization=pretrained and the matching pretrained_checkpoint"
            )
        self.head = head
        self.backbone = MolecularBackbone(
            embed_dim=embed_dim,
            ffn_embed_dim=ffn_embed_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            emb_dropout=emb_dropout,
            attention_dropout=attention_dropout,
            activation_dropout=activation_dropout,
        )
        if pretrained_checkpoint:
            if (embed_dim, ffn_embed_dim, num_layers, num_heads) != (512, 2048, 15, 64):
                raise ValueError(
                    "The released Uni-Mol weights require a 15-layer, 64-head 512/2048 encoder"
                )
            state = torch.load(
                pretrained_checkpoint, map_location="cpu", weights_only=True
            )
            count = load_molecular_state(
                self.backbone, state["model"], encoder_only=True
            )
            self.checkpoint_info = {
                "variant": "unimol_molecular_v0.1",
                "tensor_count": count,
            }
        self.pooler = nn.Sequential(
            nn.Dropout(pooler_dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.Tanh(),
            nn.Dropout(pooler_dropout),
            nn.Linear(embed_dim, 2 if head == "two_class" else target_width),
        )

    def _predict(self, batch: Batch) -> ModelTrainingOutput:
        data = padded_tokens(batch, sample=self.training)
        logits = self.pooler(self.backbone(data).nodes[:, 0])
        prediction = logits
        if self.head == "two_class":
            prediction = logits[:, 1:] - logits[:, :1]
        if len(prediction) != batch.num_graphs:
            if self.head == "regression":
                prediction = scatter(prediction, data.owners, dim=0, reduce="mean")
            else:
                prediction = _probability_mean_logits(
                    prediction, data.owners, batch.num_graphs
                )
        return ModelTrainingOutput(prediction, components={"raw_logits": logits})

    def forward(self, batch: Batch) -> Tensor:
        return self._predict(batch).prediction

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        return self._predict(batch)


def _probability_mean_logits(logits: Tensor, owners: Tensor, graphs: int) -> Tensor:
    # log(mean(sigmoid(x))) - log(mean(sigmoid(-x))) stays finite for saturated predictions.
    positive = nn.functional.logsigmoid(logits)
    negative = nn.functional.logsigmoid(-logits)
    return torch.stack(
        [
            positive[owners == graph].logsumexp(0)
            - negative[owners == graph].logsumexp(0)
            for graph in range(graphs)
        ]
    )
