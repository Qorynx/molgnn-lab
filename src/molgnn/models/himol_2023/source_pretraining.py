"""The five MSP losses in HiMol/decoder.py, including per-step random weights."""

import torch
from torch import Tensor
from torch.nn import functional as F
from torch_geometric.data import Batch

from .pretraining import HiMolPretrainer, HiMolPretrainingLoss, _pretraining_fields


class SourceHiMolPretrainer(HiMolPretrainer):
    learned_weights = False
    batch_size = 32
    epochs = 1

    def optimizer(self) -> torch.optim.Adam:
        return torch.optim.Adam(self.parameters(), lr=0.001)

    def _local_losses(
        self,
        atoms: Tensor,
        endpoints: Tensor,
        bond_targets: Tensor,
        atom_targets: Tensor,
    ) -> Tensor:
        projected = self.feat_drop(self.bond_if_proj(atoms))
        size = len(atoms)
        pairs = torch.cat(
            (
                projected[:, None, :].expand(-1, size, -1),
                projected[None, :, :].expand(size, -1, -1),
            ),
            dim=-1,
        )
        logits = self.bond_if_s(pairs).squeeze(-1)
        edges = torch.stack((endpoints, endpoints.flip(0)), dim=2).flatten(1)
        source, target = edges
        adjacency = torch.zeros_like(logits)
        adjacency[source, target] = 1
        edge_states = torch.cat((projected[source], projected[target]), dim=-1)
        return torch.stack(
            (
                F.binary_cross_entropy_with_logits(logits, adjacency),
                F.cross_entropy(
                    self.bond_type_s(edge_states), bond_targets.repeat_interleave(2)
                ),
                F.cross_entropy(self.atom_type_s(atoms), atom_targets),
            )
        )

    def compute_loss(self, batch: Batch) -> HiMolPretrainingLoss:
        stage = getattr(batch, "himol_pretraining", None)
        if stage is None or stage.shape != (batch.num_graphs,) or not stage.all():
            raise ValueError("HiMol MSP requires the directed pretraining hierarchy")
        fields = _pretraining_fields(batch)
        if not fields["num_bonds"].any():
            raise ValueError("HiMol MSP needs at least one molecule with a bond")
        nodes = self.gnn(fields["node_attr"], fields["edge_index"], fields["edge_attr"])
        atoms = nodes[fields["atom_node_index"]]
        graphs = nodes[fields["graph_node_index"]]
        atom_sizes = fields["num_atoms"].tolist()
        bond_sizes = fields["num_bonds"].tolist()
        losses = []
        atom_offset = 0
        bond_offset = 0
        for atom_count, bond_count in zip(atom_sizes, bond_sizes, strict=True):
            if bond_count:
                atom_slice = slice(atom_offset, atom_offset + atom_count)
                bond_slice = slice(bond_offset, bond_offset + bond_count)
                losses.append(
                    self._local_losses(
                        atoms[atom_slice],
                        fields["bond_index"][:, bond_slice] - atom_offset,
                        fields["bond_target"][bond_slice],
                        fields["atom_target"][atom_slice],
                    )
                )
            atom_offset += atom_count
            bond_offset += bond_count

        # size_bond() counts directed entries. The decoder divides mean SmoothL1 by B again.
        atom_number = F.smooth_l1_loss(
            self.atom_num_s(graphs).flatten(), fields["num_atoms"].to(graphs)
        ) / len(graphs)
        bond_number = F.smooth_l1_loss(
            self.bond_num_s(graphs).flatten(), 2 * fields["num_bonds"].to(graphs)
        ) / len(graphs)
        link, bond_type, atom_type = torch.stack(losses).mean(0).unbind()
        weights = torch.rand(5).to(graphs).softmax(0)
        terms = torch.stack((link, bond_type, atom_type, atom_number, bond_number))
        return HiMolPretrainingLoss(
            (terms * weights).sum(),
            link,
            atom_type,
            bond_type,
            atom_number,
            bond_number,
            weights,
        )
