"""Common 2D operations of Graphormer-base and the Transformer-M release."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .source_data import PATH_STEPS


@dataclass(frozen=True)
class EncoderSettings:
    width: int
    ffn_dim: int
    heads: int
    layers: int
    dropout: float
    attention_dropout: float
    activation_dropout: float
    activation: Callable[[Tensor], Tensor] = F.gelu
    drop_path: float = 0.0

    def __post_init__(self) -> None:
        if (
            min(self.width, self.ffn_dim, self.heads, self.layers) <= 0
            or self.width % self.heads
        ):
            raise ValueError(
                "Use positive encoder dimensions with width divisible by heads"
            )
        for rate in (
            self.dropout,
            self.attention_dropout,
            self.activation_dropout,
            self.drop_path,
        ):
            if not 0 <= rate < 1:
                raise ValueError("Drop probabilities must be in [0,1)")


def _embedding_init(module: nn.Module) -> None:
    if isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=0.02)


def graphormer_init(module: nn.Module) -> None:
    if isinstance(module, nn.Embedding):
        _embedding_init(module)
        if module.padding_idx is not None:
            nn.init.zeros_(module.weight[module.padding_idx])
    elif isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, SourceAttention):
        for layer in (module.q_proj, module.k_proj, module.v_proj):
            nn.init.normal_(layer.weight, std=0.02)


class TokenFeatures(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.atom_encoder = nn.Embedding(512 * 9 + 1, width, padding_idx=0)
        self.in_degree_encoder = nn.Embedding(512, width, padding_idx=0)
        self.out_degree_encoder = nn.Embedding(512, width, padding_idx=0)
        self.graph_token = nn.Embedding(1, width)
        self.apply(_embedding_init)

    def forward(
        self,
        data: dict[str, Tensor],
        use_2d: Tensor | None = None,
        *,
        no_2d: bool = False,
    ) -> Tensor:
        atoms = self.atom_encoder(data["x"]).sum(-2)
        if not no_2d:
            degrees = self.in_degree_encoder(
                data["in_degree"]
            ) + self.out_degree_encoder(data["out_degree"])
            if use_2d is not None:
                degrees = degrees * use_2d[:, None, None]
            atoms = atoms + degrees
        token = self.graph_token.weight.expand(atoms.size(0), 1, -1)
        return torch.cat((token, atoms), dim=1)


class TokenBias(nn.Module):
    def __init__(self, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.edge_encoder = nn.Embedding(512 * 3 + 1, heads, padding_idx=0)
        self.edge_dis_encoder = nn.Embedding(128 * heads * heads, 1)
        self.spatial_pos_encoder = nn.Embedding(512, heads, padding_idx=0)
        self.graph_token_virtual_distance = nn.Embedding(1, heads)
        self.apply(_embedding_init)

    def path_bias(self, paths: Tensor, spatial: Tensor) -> Tensor:
        steps = paths.size(3)
        edges = self.edge_encoder(paths).mean(-2)
        flat = edges.movedim(3, 0).reshape(steps, -1, self.heads)
        projection = self.edge_dis_encoder.weight.view(-1, self.heads, self.heads)
        mixed = torch.bmm(flat, projection[:steps]).view(
            steps, *spatial.shape, self.heads
        )
        lengths = (spatial - 1).clamp(1, PATH_STEPS).float().unsqueeze(-1)
        return (mixed.movedim(0, 3).sum(-2) / lengths).permute(0, 3, 1, 2)

    def forward(
        self,
        data: dict[str, Tensor],
        use_2d: Tensor | None = None,
        *,
        no_2d: bool = False,
    ) -> Tensor:
        bias = data["attn_bias"][:, None].repeat(1, self.heads, 1, 1)
        token = self.graph_token_virtual_distance.weight.view(1, self.heads, 1)
        bias[:, :, 0, :] += token
        bias[:, :, 1:, 0] += token
        if not no_2d:
            spatial = data["spatial_pos"]
            pair = self.spatial_pos_encoder(spatial).permute(0, 3, 1, 2)
            pair = pair + self.path_bias(data["edge_input"], spatial)
            if use_2d is not None:
                pair = pair * use_2d[:, None, None, None]
            bias[:, :, 1:, 1:] += pair
        return bias + data["attn_bias"][:, None]


class SourceAttention(nn.Module):
    def __init__(self, settings: EncoderSettings) -> None:
        super().__init__()
        width = settings.width
        self.heads = settings.heads
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.q_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)
        for layer in (self.k_proj, self.v_proj, self.q_proj):
            nn.init.xavier_uniform_(layer.weight, gain=1 / math.sqrt(2))
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.dropout = nn.Dropout(settings.attention_dropout)

    def forward(self, tokens: Tensor, bias: Tensor) -> Tensor:
        length, count, width = tokens.shape
        shape = (length, count * self.heads, width // self.heads)
        query = self.q_proj(tokens) * (width // self.heads) ** -0.5
        key = self.k_proj(tokens).view(shape)
        value = self.v_proj(tokens).view(shape)
        scores = torch.bmm(query.view(shape).transpose(0, 1), key.permute(1, 2, 0))
        scores = scores + bias.flatten(0, 1)
        weights = self.dropout(
            F.softmax(scores, -1, dtype=torch.float32).to(tokens.dtype)
        )
        result = torch.bmm(weights, value.transpose(0, 1)).transpose(0, 1)
        return self.out_proj(result.reshape(length, count, width))


class TokenLayer(nn.Module):
    def __init__(self, settings: EncoderSettings, drop_path: float) -> None:
        super().__init__()
        self.drop_path = drop_path
        self.dropout = nn.Dropout(settings.dropout)
        self.activation_dropout = nn.Dropout(settings.activation_dropout)
        self.activation = settings.activation
        self.self_attn = SourceAttention(settings)
        self.self_attn_layer_norm = nn.LayerNorm(settings.width)
        self.fc1 = nn.Linear(settings.width, settings.ffn_dim)
        self.fc2 = nn.Linear(settings.ffn_dim, settings.width)
        self.final_layer_norm = nn.LayerNorm(settings.width)

    def residual(self, values: Tensor) -> Tensor:
        if not self.training or not self.drop_path:
            return self.dropout(values)
        # The source applies DropPath to [sequence, batch, channels].
        keep = 1 - self.drop_path
        draws = torch.rand(
            values.size(0), 1, 1, device=values.device, dtype=values.dtype
        )
        return values.div(keep) * (keep + draws).floor()

    def forward(self, tokens: Tensor, bias: Tensor) -> Tensor:
        attended = self.self_attn(tokens, bias)
        tokens = self.self_attn_layer_norm(tokens + self.residual(attended))
        hidden = self.activation_dropout(self.activation(self.fc1(tokens)))
        return self.final_layer_norm(tokens + self.residual(self.fc2(hidden)))


def token_layers(settings: EncoderSettings) -> nn.ModuleList:
    levels = torch.linspace(0, settings.drop_path, settings.layers)
    return nn.ModuleList(TokenLayer(settings, level.item()) for level in levels)


class PredictionHead(nn.Module):
    def __init__(self, width: int, num_targets: int) -> None:
        super().__init__()
        self.lm_head_transform_weight = nn.Linear(width, width)
        self.layer_norm = nn.LayerNorm(width)
        self.lm_output_learned_bias = nn.Parameter(torch.zeros(1))
        self.embed_out = nn.Linear(width, num_targets, bias=False)

    def forward(self, tokens: Tensor) -> Tensor:
        values = self.layer_norm(F.gelu(self.lm_head_transform_weight(tokens)))
        return self.embed_out(values) + self.lm_output_learned_bias
