"""Transformer-M PCQM4Mv2 joint training and QM9H readout."""

import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch, Data

from ...data import MolecularData
from ...objectives import LossTerm, ObjectiveResult
from ...tasks import RegressionTaskAdapter
from ..base import BaseMolecularModel, ModelTrainingOutput
from ..graphormer_2021.source_data import SOURCE_FIELDS, add_token_paths
from ..graphormer_2021.source_layers import (
    EncoderSettings,
    PredictionHead,
    TokenBias,
    TokenFeatures,
    graphormer_init,
    token_layers,
)
from ..graphormer_2021.source_weights import load_fairseq_graph
from .source_geometry import AtomTaskHead, GeometryBias, molecular_batch, noise_error


def add_pcq_tokens(data: MolecularData) -> MolecularData:
    return add_token_paths(data, zero_sentinel=True, max_nodes=256)


def add_qm9_tokens(data: MolecularData) -> MolecularData:
    return add_token_paths(data, zero_sentinel=True)


class MoleculeEncoder(nn.Module):
    def __init__(self, settings: EncoderSettings, kernels: int, *, qm9: bool) -> None:
        super().__init__()
        self.qm9 = qm9
        self.atom_feature = TokenFeatures(settings.width)
        self.molecule_attn_bias = TokenBias(settings.heads)
        self.molecule_3d_bias = GeometryBias(settings.width, settings.heads, kernels)
        if not qm9:
            self.atom_proc = AtomTaskHead(settings.width, settings.heads)
            self.emb_layer_norm = nn.LayerNorm(settings.width)
        self.dropout = nn.Dropout(settings.dropout)
        self.layers = token_layers(settings)
        if not qm9:
            self.apply(graphormer_init)

    def forward(
        self, data: dict[str, Tensor], modes: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        use_2d = modes.ne(2).to(data["pos"]) if modes is not None else None
        features = self.atom_feature(data, use_2d, no_2d=self.qm9)
        bias = self.molecule_attn_bias(data, use_2d, no_2d=self.qm9)
        directions = None
        if data["pos"].ne(0).any():
            spatial, merged, directions = self.molecule_3d_bias(data)
            if modes is not None:
                use_3d = modes.ne(1)
                merged = merged * use_3d[:, None, None]
                directions = directions * use_3d[:, None, None, None]
                spatial = spatial.masked_fill(
                    ~use_3d[:, None, None, None] & ~spatial.isneginf(), 0.0
                )
            bias[:, :, 1:, 1:] += spatial
            features[:, 1:, :] += merged * 0.01
        if not self.qm9:
            features = self.emb_layer_norm(features)
        tokens = self.dropout(features).transpose(0, 1)
        for layer in self.layers:
            tokens = layer(tokens, bias)
        tokens = tokens.transpose(0, 1)
        vectors = None
        if directions is not None and not self.qm9:
            vectors = self.atom_proc(tokens[:, 1:], bias[:, :, 1:, 1:], directions)
            if modes is not None:
                vectors = vectors * modes.eq(2)[:, None, None]
        return tokens, vectors


class QM9Readout(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.dense = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, 1)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.out_proj(F.relu(self.dense(tokens)))


class ReleasedTransformerM(BaseMolecularModel):
    required_batch_fields = (*SOURCE_FIELDS, "pos")

    @staticmethod
    def uses_geometry(parameters: Mapping[str, object]) -> bool:
        return True

    def __init__(
        self,
        num_targets: int,
        *,
        width: int = 768,
        ffn_dim: int = 768,
        heads: int = 32,
        layers: int = 12,
        dropout: float = 0.0,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.1,
        kernels: int = 128,
        drop_path: float = 0.1,
        noise_scale: float = 0.2,
        mode_prob: Sequence[float] = (0.2, 0.2, 0.6),
        qm9: bool = False,
        initialization: str = "scratch",
        pretrained_checkpoint: str | Path | None = None,
    ) -> None:
        super().__init__()
        if num_targets != 1:
            raise ValueError("Transformer-M expects one property per training run")
        if (
            len(mode_prob) != 3
            or min(mode_prob) < 0
            or not math.isclose(sum(mode_prob), 1.0)
        ):
            raise ValueError(
                "Transformer-M expects probabilities of joint, 2D, 3D channels summing to one"
            )
        if noise_scale < 0 or not math.isfinite(noise_scale):
            raise ValueError("noise_scale must be finite and nonnegative")
        if initialization not in {"scratch", "pretrained"} or (
            initialization == "pretrained"
        ) != bool(pretrained_checkpoint):
            raise ValueError("Pretrained Transformer-M requires a Fairseq checkpoint")
        self.mode_prob = tuple(mode_prob)
        self.noise_scale = noise_scale
        self.qm9 = qm9
        settings = EncoderSettings(
            width,
            ffn_dim,
            heads,
            layers,
            dropout,
            attention_dropout,
            activation_dropout,
            F.relu if qm9 else F.gelu,
            drop_path,
        )
        self.molecule_encoder = MoleculeEncoder(settings, kernels, qm9=qm9)
        if qm9:
            self.proj_out = QM9Readout(width)
            self.register_buffer("mean", torch.zeros(1))
            self.register_buffer("std", torch.ones(1))
        else:
            self.head = PredictionHead(width, 1)
            self.apply(graphormer_init)
        if pretrained_checkpoint is not None:
            self.checkpoint_info = load_fairseq_graph(
                self, pretrained_checkpoint, qm9=qm9
            )

    @torch.no_grad()
    def fit_training_statistics(self, training: Iterable[tuple[Data, Tensor]]) -> None:
        if self.qm9:
            labels = torch.cat([values[sample.y_mask] for sample, values in training])
            if len(labels) < 2 or not torch.isfinite(labels).all() or labels.std() <= 0:
                raise ValueError(
                    "Transformer-M QM9 needs distinct observed training labels"
                )
            self.mean.copy_(labels.mean())
            self.std.copy_(labels.std())

    def predict_tokens(self, data: dict[str, Tensor]) -> tuple[Tensor, Tensor | None]:
        modes = None
        if self.training and not self.qm9:
            choices = np.random.choice(3, data["pos"].size(0), p=self.mode_prob)
            modes = torch.as_tensor(choices, device=data["pos"].device)
        tokens, vectors = self.molecule_encoder(data, modes)
        if self.qm9:
            return self.proj_out(tokens) * self.std + self.mean, None
        return self.head(tokens), vectors

    def forward(self, batch: Batch) -> Tensor:
        logits, _ = self.predict_tokens(molecular_batch(batch))
        return logits[:, 0]

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        if self.qm9:
            return ModelTrainingOutput(self(batch))
        data = molecular_batch(batch)
        positions = data["pos"]
        skip = positions.eq(0.0).all(-1)
        noise = torch.randn(positions.shape).to(positions) * self.noise_scale
        noise = noise.masked_fill(skip[..., None], 0.0)
        data["pos"] = positions + noise
        logits, vectors = self.predict_tokens(data)
        error = (
            positions.new_zeros(())
            if vectors is None
            else noise_error(vectors, noise, skip)
        )
        return ModelTrainingOutput(logits[:, 0], components={"direction": error})


class JointPCQObjective:
    name = "transformer_m_pcq_l1_direction_v1"

    def metadata(self) -> dict[str, object]:
        return {"id": self.name, "fit_scope": "none", "reduction": "per_molecule"}

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: RegressionTaskAdapter,
    ) -> ObjectiveResult | None:
        loss = adapter.loss(output.prediction, targets, mask)
        if loss is None:
            return None
        count = targets.size(0)
        if int(mask.sum()) != count:
            raise ValueError(
                "Transformer-M PCQ requires one observed target for each example"
            )
        return ObjectiveResult(
            {
                "property": LossTerm(loss * count, count),
                "direction": LossTerm(output.components["direction"].float(), count),
            }
        )
