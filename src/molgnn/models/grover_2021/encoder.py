"""Parallel node/bond GTransformers and the four source representation transforms."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .features import ATOM_DIM, BOND_DIM, PaddedGraph


@dataclass(frozen=True)
class EncoderConfig:
    hidden_size: int = 800
    depth: int = 6
    num_attn_head: int = 4
    num_mt_block: int = 1
    dropout: float = 0.0
    activation: str = "PReLU"
    bias: bool = False
    dense: bool = False
    undirected: bool = False

    def __post_init__(self):
        for value in (
            self.hidden_size,
            self.depth,
            self.num_attn_head,
            self.num_mt_block,
        ):
            if type(value) is not int or value < 1:
                raise ValueError(
                    "GROVER dimensions and depth must be positive integers"
                )
        if self.hidden_size % self.num_attn_head or not 0 <= self.dropout < 1:
            raise ValueError(
                "GROVER width must divide by its heads and dropout must be in [0,1)"
            )


def activation_layer(name: str) -> nn.Module:
    factories = {
        "ReLU": nn.ReLU,
        "LeakyReLU": lambda: nn.LeakyReLU(0.1),
        "PReLU": nn.PReLU,
        "tanh": nn.Tanh,
        "SELU": nn.SELU,
        "ELU": nn.ELU,
    }
    if name not in factories:
        raise ValueError(f"Unsupported GROVER activation: {name}")
    return factories[name]()


class MPNEncoder(nn.Module):
    def __init__(self, config: EncoderConfig, *, atom_messages: bool):
        super().__init__()
        self.config = config
        self.atom_messages = atom_messages
        self.dropout_layer = nn.Dropout(config.dropout)
        self.act_func = activation_layer(config.activation)
        self.W_h = nn.Linear(config.hidden_size, config.hidden_size, bias=config.bias)

    def forward(self, initial: Tensor, graph: PaddedGraph) -> Tensor:
        message = initial
        depth = self.config.depth
        if self.training:
            from scipy.stats import truncnorm

            depth = int(truncnorm.rvs(-3, 3, loc=depth, scale=1, size=1)[0])
        neighbors = graph.a2a if self.atom_messages else graph.a2b
        for _ in range(depth - 1):
            if self.config.undirected:
                message = (message + message[graph.b2revb]) / 2
            aggregated = message[neighbors].sum(1)
            message = (
                aggregated
                if self.atom_messages
                else aggregated[graph.b2a] - message[graph.b2revb]
            )
            message = self.W_h(message)
            message = self.act_func(message if self.config.dense else initial + message)
            message = self.dropout_layer(message)
        return message


class Head(nn.Module):
    def __init__(self, config: EncoderConfig, *, atom_messages: bool):
        super().__init__()
        self.atom_messages = atom_messages
        for name in ("mpn_q", "mpn_k", "mpn_v"):
            setattr(self, name, MPNEncoder(config, atom_messages=atom_messages))

    def forward(self, atoms: Tensor, bonds: Tensor, graph: PaddedGraph):
        initial = atoms if self.atom_messages else bonds
        return tuple(
            layer(initial, graph) for layer in (self.mpn_q, self.mpn_k, self.mpn_v)
        )


class MultiHeadedAttention(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.h = config.num_attn_head
        self.d_k = config.hidden_size // self.h
        self.linear_layers = nn.ModuleList(
            nn.Linear(config.hidden_size, config.hidden_size) for _ in range(3)
        )
        self.output_linear = nn.Linear(
            config.hidden_size, config.hidden_size, bias=config.bias
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        entities = query.shape[0]
        query, key, value = (
            layer(tensor).view(entities, -1, self.h, self.d_k).transpose(1, 2)
            for layer, tensor in zip(
                self.linear_layers, (query, key, value), strict=True
            )
        )
        scores = (query @ key.transpose(-2, -1)) / math.sqrt(self.d_k)
        weights = self.dropout(torch.softmax(scores, dim=-1))
        output = (weights @ value).transpose(1, 2).contiguous()
        return self.output_linear(output.view(entities, -1, self.h * self.d_k))


class SublayerConnection(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.norm = nn.LayerNorm(config.hidden_size, elementwise_affine=True)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, output: Tensor) -> Tensor:
        return self.dropout(self.norm(output))


class MTBlock(nn.Module):
    def __init__(self, config: EncoderConfig, input_dim: int, *, atom_messages: bool):
        super().__init__()
        self.config = config
        self.atom_messages = atom_messages
        self.heads = nn.ModuleList()
        self.act_func = activation_layer(config.activation)
        self.dropout_layer = nn.Dropout(config.dropout)
        self.layernorm = nn.LayerNorm(config.hidden_size, elementwise_affine=True)
        self.W_i = nn.Linear(input_dim, config.hidden_size, bias=config.bias)
        self.attn = MultiHeadedAttention(config)
        self.W_o = nn.Linear(
            config.hidden_size * config.num_attn_head,
            config.hidden_size,
            bias=config.bias,
        )
        self.sublayer = SublayerConnection(config)
        self.heads.extend(
            Head(config, atom_messages=atom_messages)
            for _ in range(config.num_attn_head)
        )

    def forward(self, atoms: Tensor, bonds: Tensor, graph: PaddedGraph) -> Tensor:
        selected = atoms if self.atom_messages else bonds
        if selected.shape[1] != self.config.hidden_size:
            selected = self.dropout_layer(
                self.layernorm(self.act_func(self.W_i(selected)))
            )
        if self.atom_messages:
            atoms = selected
        else:
            bonds = selected
        heads = [head(atoms, bonds, graph) for head in self.heads]
        query, key, value = (
            torch.stack(parts, dim=1) for parts in zip(*heads, strict=True)
        )
        output = self.attn(query, key, value)
        return self.sublayer(self.W_o(output.reshape(output.shape[0], -1)))


class PositionwiseFeedForward(nn.Module):
    def __init__(self, config: EncoderConfig, input_dim: int):
        super().__init__()
        self.W_1 = nn.Linear(input_dim, config.hidden_size * 4)
        self.W_2 = nn.Linear(config.hidden_size * 4, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.act_func = activation_layer(config.activation)

    def forward(self, values: Tensor) -> Tensor:
        return self.W_2(self.dropout(self.act_func(self.W_1(values))))


class GTransEncoder(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.edge_blocks = nn.ModuleList()
        self.node_blocks = nn.ModuleList()
        for index in range(config.num_mt_block):
            self.edge_blocks.append(
                MTBlock(
                    config,
                    BOND_DIM if index == 0 else config.hidden_size,
                    atom_messages=False,
                )
            )
            self.node_blocks.append(
                MTBlock(
                    config,
                    ATOM_DIM if index == 0 else config.hidden_size,
                    atom_messages=True,
                )
            )
        for name, width in (
            ("atom_from_atom", ATOM_DIM),
            ("atom_from_bond", ATOM_DIM),
            ("bond_from_atom", BOND_DIM),
            ("bond_from_bond", BOND_DIM),
        ):
            setattr(
                self,
                f"ffn_{name}",
                PositionwiseFeedForward(config, config.hidden_size + width),
            )
        for name in (
            "atom_from_atom",
            "atom_from_bond",
            "bond_from_atom",
            "bond_from_bond",
        ):
            setattr(self, f"{name}_sublayer", SublayerConnection(config))
        self.act_func_node = activation_layer(config.activation)
        self.act_func_edge = activation_layer(config.activation)
        self.dropout_layer = nn.Dropout(config.dropout)

    def _transform(self, name: str, original: Tensor, aggregated: Tensor) -> Tensor:
        output = getattr(self, f"ffn_{name}")(torch.cat((original, aggregated), dim=1))
        return getattr(self, f"{name}_sublayer")(output)

    def forward(self, graph: PaddedGraph) -> dict[str, Tensor]:
        atoms, bonds = graph.atoms, graph.bonds
        for block in self.node_blocks:
            atoms = block(atoms, graph.bonds, graph)
        for block in self.edge_blocks:
            bonds = block(graph.atoms, bonds, graph)
        atom_from_atom = self._transform(
            "atom_from_atom", graph.atoms, atoms[graph.a2a].sum(1)
        )
        atom_from_bond = self._transform(
            "atom_from_bond", graph.atoms, bonds[graph.a2b].sum(1)
        )
        atom_list = torch.cat((graph.b2a.unsqueeze(1), graph.a2a[graph.b2a]), dim=1)
        bond_from_atom = self._transform(
            "bond_from_atom",
            graph.bonds,
            atoms[atom_list].sum(1) - atoms[graph.b2a[graph.b2revb]],
        )
        bond_from_bond = self._transform(
            "bond_from_bond",
            graph.bonds,
            bonds[graph.a2b[graph.b2a]].sum(1) - bonds[graph.b2revb],
        )
        return {
            "atom_from_atom": atom_from_atom,
            "atom_from_bond": atom_from_bond,
            "bond_from_atom": bond_from_atom,
            "bond_from_bond": bond_from_bond,
        }


class GROVEREmbedding(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.encoders = GTransEncoder(config)

    def forward(self, graph: PaddedGraph) -> dict[str, Tensor]:
        return self.encoders(graph)
