"""Categorical MolCLR encoders and the source single-target fine-tuning head."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import (
    MessagePassing,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)
from torch_geometric.utils import add_self_loops

from ...provenance import file_hash
from ..base import BaseMolecularModel, ModelTrainingOutput
from .features import native_graph_batch
from .source import OFFICIAL_WEIGHTS


def _with_self_loops(
    x: Tensor, edge_index: Tensor, edge_attr: Tensor
) -> tuple[Tensor, Tensor]:
    edges = add_self_loops(edge_index, num_nodes=x.shape[0])[0]
    tokens = edge_attr.new_zeros(x.shape[0], 2)
    tokens[:, 0] = 4
    return edges, torch.cat((edge_attr, tokens))


class SourceGINConv(MessagePassing):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim), nn.ReLU(), nn.Linear(2 * emb_dim, emb_dim)
        )
        self.edge_embedding1 = nn.Embedding(5, emb_dim)
        self.edge_embedding2 = nn.Embedding(3, emb_dim)
        nn.init.xavier_uniform_(self.edge_embedding1.weight)
        nn.init.xavier_uniform_(self.edge_embedding2.weight)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        edges, tokens = _with_self_loops(x, edge_index, edge_attr)
        embeddings = self.edge_embedding1(tokens[:, 0]) + self.edge_embedding2(
            tokens[:, 1]
        )
        return self.propagate(edges, x=x, edge_attr=embeddings)

    def message(self, x_j: Tensor, edge_attr: Tensor) -> Tensor:
        return x_j + edge_attr

    def update(self, aggr_out: Tensor) -> Tensor:
        return self.mlp(aggr_out)


class SourceGCNConv(MessagePassing):
    def __init__(self, emb_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(emb_dim, emb_dim))
        self.bias = nn.Parameter(torch.empty(emb_dim))
        bound = math.sqrt(6.0 / (2 * emb_dim))
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.zeros_(self.bias)
        self.edge_embedding1 = nn.Embedding(5, 1)
        self.edge_embedding2 = nn.Embedding(3, 1)
        nn.init.xavier_uniform_(self.edge_embedding1.weight)
        nn.init.xavier_uniform_(self.edge_embedding2.weight)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        edges, tokens = _with_self_loops(x, edge_index, edge_attr)
        embeddings = self.edge_embedding1(tokens[:, 0]) + self.edge_embedding2(
            tokens[:, 1]
        )
        # The source computes degree weights but does not use them on this path.
        output = self.propagate(edges, x=x @ self.weight, edge_attr=embeddings)
        return output + self.bias

    def message(self, x_j: Tensor, edge_attr: Tensor) -> Tensor:
        return edge_attr + x_j


def load_pretrained_encoder(
    model: nn.Module, path: str | Path, *, variant: str
) -> dict[str, object]:
    checkpoint_path = Path(path).expanduser().resolve()
    digest = file_hash(checkpoint_path)
    if digest != OFFICIAL_WEIGHTS[variant]:
        raise ValueError(
            f"MolCLR {variant} checkpoint does not match the pinned official artifact"
        )
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or any(
        not isinstance(value, Tensor) for value in state.values()
    ):
        raise ValueError(
            "MolCLR checkpoint must contain only a tensor state dictionary"
        )
    target = model.state_dict()
    encoder_keys = {name for name in target if not name.startswith("pred_head.")}
    source_keys = {name for name in state if not name.startswith("out_lin.")}
    if source_keys != encoder_keys:
        raise ValueError("MolCLR checkpoint encoder keys differ from this architecture")
    for name in encoder_keys:
        if (
            state[name].shape != target[name].shape
            or state[name].dtype != target[name].dtype
        ):
            raise ValueError(f"MolCLR checkpoint tensor mismatch: {name}")
        if state[name].is_floating_point() and not torch.isfinite(state[name]).all():
            raise ValueError(f"MolCLR checkpoint contains non-finite values: {name}")
    merged = {**target, **{name: state[name] for name in encoder_keys}}
    model.load_state_dict(merged, strict=True)
    return {
        "sha256": digest,
        "variant": variant,
        "encoder_tensors": len(encoder_keys),
        "head": "new_task_head",
    }


_POOLS = {"mean": global_mean_pool, "add": global_add_pool, "max": global_max_pool}


class SourceMolCLREncoder(nn.Module):
    def __init__(
        self,
        *,
        variant: str,
        num_layer: int = 5,
        emb_dim: int = 300,
        feat_dim: int = 512,
        drop_ratio: float = 0.0,
        pool: str = "mean",
    ) -> None:
        super().__init__()
        if variant not in {"gin", "gcn"}:
            raise ValueError("MolCLR variant must be gin or gcn")
        for name, value in (
            ("num_layer", num_layer),
            ("emb_dim", emb_dim),
            ("feat_dim", feat_dim),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"MolCLR {name} must be a positive integer")
        if feat_dim < 2 or (variant == "gcn" and num_layer < 2):
            raise ValueError("MolCLR needs feat_dim >= 2 and GCN needs num_layer >= 2")
        if not 0 <= drop_ratio < 1 or pool not in _POOLS:
            raise ValueError(
                "MolCLR requires dropout in [0, 1) and mean/add/max pooling"
            )
        self.variant = variant
        self.num_layer = num_layer
        self.emb_dim = emb_dim
        self.feat_dim = feat_dim
        self.drop_ratio = drop_ratio
        self.pool = _POOLS[pool]
        self.x_embedding1 = nn.Embedding(119, emb_dim)
        self.x_embedding2 = nn.Embedding(3, emb_dim)
        nn.init.xavier_uniform_(self.x_embedding1.weight)
        nn.init.xavier_uniform_(self.x_embedding2.weight)
        convolution = SourceGINConv if variant == "gin" else SourceGCNConv
        self.gnns = nn.ModuleList(convolution(emb_dim) for _ in range(num_layer))
        self.batch_norms = nn.ModuleList(
            nn.BatchNorm1d(emb_dim) for _ in range(num_layer)
        )
        self.feat_lin = nn.Linear(emb_dim, feat_dim)

    def encode(
        self, x: Tensor, edge_index: Tensor, edge_attr: Tensor, graph_batch: Tensor
    ) -> Tensor:
        hidden = self.x_embedding1(x[:, 0]) + self.x_embedding2(x[:, 1])
        for index, (convolution, normalization) in enumerate(
            zip(self.gnns, self.batch_norms, strict=True)
        ):
            hidden = normalization(convolution(hidden, edge_index, edge_attr))
            if index < self.num_layer - 1:
                hidden = F.relu(hidden)
            hidden = F.dropout(hidden, self.drop_ratio, training=self.training)
        return self.feat_lin(self.pool(hidden, graph_batch))


class SourceMolCLRFinetune(SourceMolCLREncoder, BaseMolecularModel):
    required_batch_fields = (
        "molclr_x",
        "molclr_edge_index",
        "molclr_edge_attr",
        "molclr_atom_count",
    )

    def __init__(
        self,
        num_targets: int,
        *,
        variant: str,
        classification: bool,
        num_layer: int = 5,
        emb_dim: int = 300,
        feat_dim: int = 512,
        drop_ratio: float = 0.3,
        pool: str = "mean",
        pred_n_layer: int | None = None,
        pred_act: str = "softplus",
        initialization: str = "pretrained",
        pretrained_checkpoint: str | Path | None = None,
    ) -> None:
        if num_targets != 1:
            raise ValueError(
                "MolCLR source fine-tuning requires one target per independently trained model"
            )
        if pred_act != "softplus":
            raise ValueError(
                "MolCLR source ReLU head appends two output layers; only its working Softplus path is ported"
            )
        if pred_n_layer is None:
            pred_n_layer = 2 if variant == "gin" else 1
        if (
            type(pred_n_layer) is not int
            or pred_n_layer < 1
            or (variant == "gcn" and pred_n_layer != 1)
        ):
            raise ValueError(
                "MolCLR GIN needs positive pred_n_layer; the source GCN head has one hidden layer"
            )
        if initialization not in {"pretrained", "scratch"}:
            raise ValueError("MolCLR initialization must be pretrained or scratch")
        if (initialization == "pretrained") != (pretrained_checkpoint is not None):
            raise ValueError(
                "MolCLR pretrained initialization requires a checkpoint; scratch must not supply one"
            )
        super().__init__(
            variant=variant,
            num_layer=num_layer,
            emb_dim=emb_dim,
            feat_dim=feat_dim,
            drop_ratio=drop_ratio,
            pool=pool,
        )
        self.classification = classification
        hidden_dim = feat_dim // 2
        head = [nn.Linear(feat_dim, hidden_dim), nn.Softplus()]
        for _ in range(pred_n_layer - 1):
            head.extend((nn.Linear(hidden_dim, hidden_dim), nn.Softplus()))
        head.append(nn.Linear(hidden_dim, 2 if classification else 1))
        self.pred_head = nn.Sequential(*head)
        self.pretrained_provenance = None
        if pretrained_checkpoint is not None:
            self.pretrained_provenance = load_pretrained_encoder(
                self, pretrained_checkpoint, variant=variant
            )

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        logits = self.pred_head(self.encode(*native_graph_batch(batch)))
        if self.classification:
            return ModelTrainingOutput(
                logits[:, 1:2] - logits[:, 0:1],
                components={"class_logits": logits[:, None, :]},
            )
        return ModelTrainingOutput(logits)

    def forward(self, batch: Batch) -> Tensor:
        return self.forward_training(batch).prediction
