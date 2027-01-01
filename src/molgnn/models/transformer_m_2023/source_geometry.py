"""Transformer-M pair encodings and the denoising task from the PCQM4Mv2 release."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch

from ..graphormer_2021.source_data import token_batch


def molecular_batch(batch: Batch) -> dict[str, Tensor]:
    data = token_batch(batch)
    if batch.pos.shape != (batch.num_nodes, 3) or not torch.isfinite(batch.pos).all():
        raise ValueError("Transformer-M requires finite coordinates for every atom")
    positions, valid = to_dense_batch(batch.pos, batch.batch)
    data["pos"] = positions
    atoms = data["x"][:, :, 0]
    pairs = valid[:, :, None] & valid[:, None, :]
    first = atoms[:, :, None] * pairs + 1
    second = atoms[:, None, :] * pairs + 513
    data["node_type_edge"] = torch.stack((first, second), dim=-1)
    return data


class PairGaussians(nn.Module):
    def __init__(self, kernels: int) -> None:
        super().__init__()
        self.means = nn.Embedding(1, kernels)
        self.stds = nn.Embedding(1, kernels)
        self.mul = nn.Embedding(512 * 3, 1, padding_idx=0)
        self.bias = nn.Embedding(512 * 3, 1, padding_idx=0)
        nn.init.uniform_(self.means.weight, 0, 3)
        nn.init.uniform_(self.stds.weight, 0, 3)
        nn.init.zeros_(self.bias.weight)
        nn.init.ones_(self.mul.weight)

    def forward(self, distances: Tensor, types: Tensor) -> Tensor:
        scale = self.mul(types).sum(-2)
        shift = self.bias(types).sum(-2)
        values = (scale * distances[..., None] + shift).float()
        mean = self.means.weight.float()
        std = self.stds.weight.float().abs() + 1e-2
        result = torch.exp(-0.5 * ((values - mean) / std).square()) / (
            (2 * 3.14159) ** 0.5 * std
        )
        return result.to(self.means.weight.dtype)


class PairProjection(nn.Module):
    def __init__(self, kernels: int, heads: int) -> None:
        super().__init__()
        self.layer1 = nn.Linear(kernels, kernels)
        self.layer2 = nn.Linear(kernels, heads)

    def forward(self, values: Tensor) -> Tensor:
        return self.layer2(F.gelu(self.layer1(values)))


class GeometryBias(nn.Module):
    def __init__(self, width: int, heads: int, kernels: int) -> None:
        super().__init__()
        if kernels <= 0 or kernels == width:
            raise ValueError(
                "Source edge_proj requires positive kernel count different from encoder width"
            )
        self.gbf = PairGaussians(kernels)
        self.gbf_proj = PairProjection(kernels, heads)
        self.edge_proj = nn.Linear(kernels, width)

    def forward(self, data: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        positions = data["pos"]
        padding = data["x"].eq(0).all(-1)
        delta = positions[:, None, :, :] - positions[:, :, None, :]
        distances = delta.norm(dim=-1)
        directions = delta / (distances[..., None] + 1e-5)
        features = self.gbf(distances, data["node_type_edge"])
        bias = self.gbf_proj(features).permute(0, 3, 1, 2).contiguous()
        bias = bias.masked_fill(padding[:, None, None, :], -torch.inf)
        totals = features.masked_fill(padding[:, None, :, None], 0.0).sum(-2)
        return bias, self.edge_proj(totals), directions


class AtomTaskHead(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.force_proj1 = nn.Linear(width, 1)
        self.force_proj2 = nn.Linear(width, 1)
        self.force_proj3 = nn.Linear(width, 1)
        self.dropout = nn.Dropout(0.1)

    def forward(self, atoms: Tensor, bias: Tensor, directions: Tensor) -> Tensor:
        count, size, width = atoms.shape
        shape = count, size, self.heads, width // self.heads
        query = self.q_proj(atoms).view(shape).transpose(1, 2) * shape[-1] ** -0.5
        key = self.k_proj(atoms).view(shape).transpose(1, 2)
        value = self.v_proj(atoms).view(shape).transpose(1, 2)
        scores = query @ key.transpose(-1, -2) + bias
        attention = F.softmax(scores.flatten(0, 1), -1, dtype=torch.float32).to(
            query.dtype
        )
        weights = self.dropout(attention).view_as(scores)
        directed = weights[..., None] * directions[:, None].to(weights.dtype)
        result = directed.permute(0, 1, 4, 2, 3) @ value[:, :, None]
        vectors = result.permute(0, 3, 2, 1, 4).reshape(count, size, 3, width)
        projections = self.force_proj1, self.force_proj2, self.force_proj3
        return torch.cat(
            [layer(vectors[:, :, axis]) for axis, layer in enumerate(projections)], -1
        ).float()


def noise_error(output: Tensor, noise: Tensor, padding: Tensor) -> Tensor:
    inactive = output.eq(0.0).all(-1).all(-1)
    skip = padding | inactive[:, None]
    cosine = F.cosine_similarity(output.float(), noise.float(), dim=-1)
    summed = (1 - cosine).masked_fill(skip, 0.0).sum(-1).half()
    denominator = (~skip).sum(-1).clamp_min(1).half()
    return (summed / denominator).sum()
