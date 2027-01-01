"""The two DGT graphs and pair representations used by the PyG MoleculeNet configurations."""

from itertools import permutations

import networkx as nx
import torch
from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.utils import add_self_loops, scatter, to_dense_adj, to_dense_batch

from ...data import MolecularData
from ...transforms.dgt import DGTData, add_dgt_inputs
from ...transforms.native_features import native_graph
from ..base import BaseMolecularModel
from .layers import DGTLayer
from .model import DGT2026, DGTEmbedder, LineGraphReadout

_CHIRAL = ("CHI_UNSPECIFIED", "CHI_TETRAHEDRAL_CW", "CHI_TETRAHEDRAL_CCW", "CHI_OTHER")
_HYBRID = ("UNSPECIFIED", "S", "SP", "SP2", "SP3", "SP3D", "SP3D2", "OTHER")
_BOND = ("misc", "SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")
_STEREO = ("STEREONONE", "STEREOZ", "STEREOE", "STEREOCIS", "STEREOTRANS", "STEREOANY")


def _ring_pairs(index: Tensor, limit: int) -> Tensor:
    if not limit:
        return index.new_empty((2, 0))
    graph = nx.Graph()
    graph.add_edges_from(index.t().tolist())
    if hasattr(nx, "chordless_cycles"):
        cycles = nx.chordless_cycles(graph, length_bound=limit)
    else:
        # NetworkX 3.0 has no chordless_cycles generator.
        cycles = (
            ring
            for ring in nx.simple_cycles(graph.to_directed())
            if 3 <= len(ring) <= limit
            and graph.subgraph(ring).number_of_edges() == len(ring)
        )
    pairs = {pair for cycle in cycles for pair in permutations(cycle, 2)}
    return index.new_tensor(sorted(pairs)).reshape(-1, 2).t().contiguous()


def add_dgt_native(
    data: MolecularData, *, distance: int, steps: int, ring_limit: int
) -> DGTData:
    molecule, pairs = native_graph(data)
    atoms = [
        [
            atom.GetAtomicNum(),
            _CHIRAL.index(str(atom.GetChiralTag())),
            range(11).index(atom.GetTotalDegree()),
            range(-5, 7).index(atom.GetFormalCharge()),
            range(9).index(atom.GetTotalNumHs()),
            range(5).index(atom.GetNumRadicalElectrons()),
            _HYBRID.index(str(atom.GetHybridization())),
            int(atom.GetIsAromatic()),
            int(atom.IsInRing()),
        ]
        for atom in molecule.GetAtoms()
    ]
    bonds = []
    for pair in pairs:
        bond = molecule.GetBondBetweenAtoms(*pair)
        bonds.append(
            [
                _BOND.index(str(bond.GetBondType())),
                _STEREO.index(str(bond.GetStereo())),
                int(bond.GetIsConjugated()),
            ]
        )
    ordered = data.clone()
    order = (data.edge_index[0] * len(atoms) + data.edge_index[1]).argsort()
    ordered.edge_index = data.edge_index[:, order]
    ordered.edge_attr = data.edge_attr[order]
    result = add_dgt_inputs(ordered, max_distance=distance, walk_steps=steps)
    result.dgt_atoms = data.x.new_tensor(atoms)
    result.dgt_bonds = data.x.new_tensor(bonds).reshape(-1, 3)[order]
    result.dgt_ring_index = _ring_pairs(result.edge_index, ring_limit)
    result.dgt_e2e_ring_index = _ring_pairs(result.dgt_e2e_edge_index, ring_limit)
    return result


class PairFeatures(nn.Module):
    def __init__(
        self, width: int, *, encoding: str, distance: int, steps: int, rings: bool
    ) -> None:
        super().__init__()
        self.types = nn.Embedding(3, width, padding_idx=0)
        self.rings = nn.Embedding(3, width, padding_idx=0) if rings else None
        self.encoding = encoding
        if encoding == "spd":
            self.position = nn.Embedding(distance + 2, width)
        elif encoding == "rw":
            self.position = nn.Linear(steps, width)
        else:
            raise ValueError("DGT position encoding must be rw or spd")
        self.attention = nn.Linear(width, width)
        self.values = nn.Linear(width, width)

    def forward(
        self,
        assignment: Tensor,
        edge_index: Tensor,
        chemistry: Tensor,
        rings: Tensor,
        walks: Tensor,
        spd_index: Tensor,
        lengths: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        graphs, size = mask.shape
        if not size:
            empty = chemistry.new_empty((graphs, 0, 0, chemistry.size(-1)))
            return empty, empty

        def dense(index: Tensor, features: Tensor | None = None) -> Tensor:
            return to_dense_adj(
                index, assignment, features, max_num_nodes=size, batch_size=graphs
            )

        # Match add_self_loops' inferred extent for the source's disconnected and diagonal pair types.
        indices, types = add_self_loops(
            edge_index, edge_index.new_full((edge_index.size(1),), 2), fill_value=1
        )
        chemical = dense(edge_index, chemistry) + self.types(2 - dense(indices, types))
        if self.encoding == "spd":
            indices, distances = add_self_loops(spd_index, lengths + 1, fill_value=0)
            positions = dense(indices, self.position(distances))
        else:
            positions = self.position(
                DGTEmbedder.dense_pairwise_rwse(walks, assignment, graphs, size)
            )
        if self.rings is not None:
            ring_types = (2 * dense(rings).long() - dense(edge_index).long()).clamp_min(
                0
            )
            positions = positions + self.rings(ring_types)
        features = positions + chemical
        return self.attention(features), self.values(features)


def _fusion(width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(2 * width, width), nn.Mish(), nn.Linear(width, width)
    )


class ConfiguredDGT(BaseMolecularModel):
    required_batch_fields = (
        *DGT2026.required_batch_fields,
        "dgt_atoms",
        "dgt_bonds",
        "dgt_ring_index",
        "dgt_e2e_ring_index",
    )

    def __init__(
        self,
        num_targets: int,
        *,
        dim_h: int,
        num_heads: int,
        num_layers: int,
        act: str,
        dropout: float,
        attn_dropout: float,
        encoding: str,
        distance: int,
        steps: int,
        rings: bool,
    ) -> None:
        super().__init__()
        if min(num_layers, num_heads, num_targets, steps, distance) <= 0:
            raise ValueError(
                "DGT requires positive layer, head, output and position dimensions"
            )
        self.atom_encoder = nn.Linear(9, dim_h)
        self.bond_encoder = nn.Linear(3, dim_h)
        self.atom_pairs = PairFeatures(
            dim_h, encoding=encoding, distance=distance, steps=steps, rings=rings
        )
        self.bond_pairs = PairFeatures(
            dim_h, encoding=encoding, distance=distance, steps=steps, rings=rings
        )
        self.edge_mlp = _fusion(dim_h)
        self.node_mlp = _fusion(dim_h)
        self.layers = nn.Sequential(
            *(
                DGTLayer(
                    dim_h,
                    num_heads,
                    act=act,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    batch_norm=True,
                )
                for _ in range(num_layers)
            )
        )
        self.readout = LineGraphReadout(dim_h, num_targets, act=act)

    def encode(self, source: Batch) -> Batch:
        batch = source.clone()
        atoms = self.atom_encoder(batch.dgt_atoms)
        bonds = self.bond_encoder(batch.dgt_bonds)
        src, dst = batch.edge_index
        incident = scatter(bonds, dst, dim=0, dim_size=atoms.size(0), reduce="sum")
        unique = src < dst
        batch.e = self.edge_mlp(
            torch.cat((bonds[unique], atoms[src[unique]] + atoms[dst[unique]]), -1)
        )
        batch.x = self.node_mlp(torch.cat((atoms, incident), -1))
        _, batch.mask = to_dense_batch(batch.x, batch.batch)
        _, batch.e_mask = to_dense_batch(
            batch.e, batch.dgt_e_batch, batch_size=batch.mask.size(0)
        )
        batch.attn_mask = batch.mask[:, None] & batch.mask[:, :, None]
        batch.e_attn_mask = batch.e_mask[:, None] & batch.e_mask[:, :, None]
        batch.edge_attention, batch.edge_values = self.atom_pairs(
            batch.batch,
            batch.edge_index,
            bonds + atoms[src] + atoms[dst],
            batch.dgt_ring_index,
            batch.dgt_rwse,
            batch.dgt_spd_index,
            batch.dgt_spd_lengths,
            batch.mask,
        )
        shared = (atoms + incident)[batch.dgt_e2e_node_index]
        batch.e2e_edge_attention, batch.e2e_edge_values = self.bond_pairs(
            batch.dgt_e_batch,
            batch.dgt_e2e_edge_index,
            shared,
            batch.dgt_e2e_ring_index,
            batch.dgt_e2e_rwse,
            batch.dgt_e2e_spd_index,
            batch.dgt_e2e_spd_lengths,
            batch.e_mask,
        )
        return batch

    def forward(self, batch: Batch) -> Tensor:
        return self.readout(self.layers(self.encode(batch)))
