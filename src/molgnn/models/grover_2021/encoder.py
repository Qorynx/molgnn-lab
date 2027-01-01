"""Parallel node/bond GTransformers and the four source representation transforms."""

import torch
from torch import Tensor, nn

from .features import ATOM_DIM, BOND_DIM, PaddedGraph
from .native_layers import (
    EncoderConfig,
    MTBlock,
    PositionwiseFeedForward,
    SublayerConnection,
    activation_layer,
)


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
