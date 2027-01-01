"""GROVER base finetuning with the source encoder, two heads and probability reducer."""

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch

from ..base import BaseMolecularModel, ModelTrainingOutput
from ..chemprop_layers import SourceReadout, initialize_weights
from ..two_view import mean_prediction
from .checkpoint import load_pretrained_encoder
from .encoder import GROVEREmbedding
from .features import padded_graph
from .native_layers import EncoderConfig, activation_layer


def _head(
    input_dim: int, hidden_dim: int, layers: int, targets: int, config: EncoderConfig
) -> nn.Sequential:
    dropout = nn.Dropout(config.dropout)
    activation = activation_layer(config.activation)
    modules = [dropout]
    if layers == 1:
        modules.append(nn.Linear(input_dim, targets))
    else:
        modules.append(nn.Linear(input_dim, hidden_dim))
        for _ in range(layers - 2):
            modules.extend((activation, dropout, nn.Linear(hidden_dim, hidden_dim)))
        modules.extend((activation, dropout, nn.Linear(hidden_dim, targets)))
    return nn.Sequential(*modules)


class SourceGROVER(BaseMolecularModel):
    required_batch_fields = (
        "grover_x",
        "grover_edge_attr",
        "edge_index",
        "reverse_edge_index",
        "batch",
    )

    def __init__(
        self,
        num_targets: int,
        *,
        classification: bool = True,
        hidden_size: int = 800,
        depth: int = 6,
        num_attn_head: int = 4,
        num_mt_block: int = 1,
        dropout: float = 0.0,
        activation: str = "PReLU",
        bias: bool = False,
        dense: bool = False,
        undirected: bool = False,
        ffn_hidden_size: int = 200,
        ffn_num_layers: int = 2,
        self_attention: bool = False,
        attn_hidden: int = 4,
        attn_out: int = 128,
        descriptor_dim: int = 200,
        initialization: str = "pretrained",
        pretrained_checkpoint: str | None = None,
    ):
        super().__init__()
        config = EncoderConfig(
            hidden_size,
            depth,
            num_attn_head,
            num_mt_block,
            dropout,
            activation,
            bias,
            dense,
            undirected,
        )
        for value in (
            num_targets,
            ffn_hidden_size,
            ffn_num_layers,
            attn_hidden,
            attn_out,
        ):
            if type(value) is not int or value < 1:
                raise ValueError("GROVER head dimensions must be positive integers")
        if descriptor_dim not in (0, 200):
            raise ValueError("GROVER supports zero or 200 normalized RDKit descriptors")
        self.classification = classification
        self.descriptor_dim = descriptor_dim
        self.grover = GROVEREmbedding(config)
        self.readout = SourceReadout(hidden_size, self_attention, attn_hidden, attn_out)
        input_dim = hidden_size * (attn_out if self_attention else 1) + descriptor_dim
        self.mol_atom_from_atom_ffn = _head(
            input_dim, ffn_hidden_size, ffn_num_layers, num_targets, config
        )
        self.mol_atom_from_bond_ffn = _head(
            input_dim, ffn_hidden_size, ffn_num_layers, num_targets, config
        )
        initialize_weights(self)
        if initialization == "pretrained":
            if pretrained_checkpoint is None:
                raise ValueError(
                    "GROVER source finetuning requires its pinned base pretrained_checkpoint"
                )
            self.initialization_report = load_pretrained_encoder(
                self, pretrained_checkpoint, config
            )
        elif initialization != "scratch" or pretrained_checkpoint is not None:
            raise ValueError(
                "GROVER initialization must be pretrained, or explicit scratch without a checkpoint"
            )

    def head_predictions(self, batch: Batch) -> tuple[Tensor, Tensor]:
        graph = padded_graph(batch)
        output = self.grover(graph)
        bond = self.readout(output["atom_from_bond"], graph.scope)
        atom = self.readout(output["atom_from_atom"], graph.scope)
        if self.descriptor_dim:
            descriptors = getattr(batch, "grover_descriptors", None)
            if not isinstance(descriptors, Tensor) or descriptors.shape != (
                len(graph.scope),
                self.descriptor_dim,
            ):
                raise ValueError(
                    "GROVER requires 200 normalized RDKit descriptors per molecule"
                )
            if not torch.isfinite(descriptors).all():
                raise ValueError("GROVER descriptors must be finite")
            atom = torch.cat((atom, descriptors), dim=1)
            bond = torch.cat((bond, descriptors), dim=1)
        return self.mol_atom_from_atom_ffn(atom), self.mol_atom_from_bond_ffn(bond)

    def forward(self, batch: Batch) -> Tensor:
        return mean_prediction(
            self.head_predictions(batch), classification=self.classification
        )

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        heads = self.head_predictions(batch)
        return ModelTrainingOutput(
            mean_prediction(heads, classification=self.classification),
            components={"view_0": heads[0], "view_1": heads[1]},
        )
