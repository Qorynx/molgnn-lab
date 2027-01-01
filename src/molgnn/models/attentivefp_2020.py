"""AttentiveFP with canonical and source-native sparse graph profiles."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import global_add_pool
from torch_geometric.utils import scatter, softmax

from .base import BaseMolecularModel, ModelTrainingOutput
from .contracts import molecular_batch, positive_int


@dataclass(frozen=True)
class AttentiveFPTrace:
    """Attention and embedding snapshots returned by the diagnostic API."""

    atom_attention: tuple[Tensor, ...]
    molecule_attention: tuple[Tensor, ...]
    atom_embeddings: tuple[Tensor, ...]
    fingerprint: Tensor


class AttentiveFP(BaseMolecularModel):
    """Source recurrent attention with explicit feature and prediction profiles.

    The binary_two_logit head retains both source class parameters per task;
    their log-odds difference supplies the shared evaluator's binary interface.
    """

    required_batch_fields = ("x", "edge_index", "edge_attr", "batch")

    def __init__(
        self,
        atom_dim: int,
        bond_dim: int,
        hidden_dim: int = 200,
        num_atom_layers: int = 2,
        num_molecule_layers: int = 2,
        num_targets: int = 1,
        dropout: float = 0.2,
        feature_profile: str = "canonical",
        head_type: str = "single",
    ) -> None:
        super().__init__()
        if feature_profile not in {"canonical", "native39"}:
            raise ValueError("feature_profile must be canonical or native39")
        self.feature_profile = feature_profile
        if head_type not in {"single", "binary_two_logit"}:
            raise ValueError("head_type must be single or binary_two_logit")
        self.head_type = head_type
        self.num_targets = num_targets
        if feature_profile == "native39":
            atom_dim, bond_dim = 39, 10
        for value, name in (
            (atom_dim, "atom_dim"),
            (bond_dim, "bond_dim"),
            (hidden_dim, "hidden_dim"),
            (num_atom_layers, "num_atom_layers"),
            (num_molecule_layers, "num_molecule_layers"),
            (num_targets, "num_targets"),
        ):
            positive_int(value, name)
        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (float, int))
            or not 0 <= dropout < 1
        ):
            raise ValueError("dropout must be in [0, 1)")

        self.atom_dim = atom_dim
        self.bond_dim = bond_dim
        self.dropout = float(dropout)
        self.num_molecule_layers = num_molecule_layers
        self.atom_projection = nn.Linear(atom_dim, hidden_dim)
        self.neighbor_projection = nn.Linear(atom_dim + bond_dim, hidden_dim)
        self.atom_align = nn.ModuleList(
            [nn.Linear(2 * hidden_dim, 1) for _ in range(num_atom_layers)]
        )
        self.atom_attend = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_atom_layers)]
        )
        self.atom_gru = nn.ModuleList(
            [nn.GRUCell(hidden_dim, hidden_dim) for _ in range(num_atom_layers)]
        )
        self.molecule_align = nn.Linear(2 * hidden_dim, 1)
        self.molecule_attend = nn.Linear(hidden_dim, hidden_dim)
        self.molecule_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.predictor = nn.Linear(
            hidden_dim, num_targets * (2 if head_type == "binary_two_logit" else 1)
        )

    def forward(self, batch: Batch) -> Tensor:
        """Return raw regression predictions or classification logits."""

        prediction, _ = self._forward_impl(batch, collect_trace=False)
        return self._prediction(prediction)

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        raw, _ = self._forward_impl(batch, collect_trace=False)
        components = (
            {"class_logits": raw.reshape(-1, self.num_targets, 2)}
            if self.head_type == "binary_two_logit"
            else {}
        )
        return ModelTrainingOutput(self._prediction(raw), components=components)

    def _prediction(self, raw: Tensor) -> Tensor:
        if self.head_type == "single":
            return raw
        logits = raw.reshape(-1, self.num_targets, 2)
        return logits[..., 1] - logits[..., 0]

    def forward_with_trace(self, batch: Batch) -> tuple[Tensor, AttentiveFPTrace]:
        """Return predictions plus per-step atom and molecule attention."""

        prediction, trace = self._forward_impl(batch, collect_trace=True)
        assert trace is not None
        return self._prediction(prediction), trace

    def _forward_impl(
        self, batch: Batch, *, collect_trace: bool
    ) -> tuple[Tensor, AttentiveFPTrace | None]:
        fields = (
            ("attentivefp_x", "edge_index", "attentivefp_edge_attr", "batch")
            if self.feature_profile == "native39"
            else self.required_batch_fields
        )
        x, edge_index, edge_attr, graph_batch, num_graphs = molecular_batch(
            batch,
            self.atom_dim,
            self.bond_dim,
            fields=fields,
            finite_float32=False,
        )
        num_nodes = x.shape[0]
        source, target = edge_index

        atom_hidden = F.leaky_relu(self.atom_projection(x))
        atom_features = atom_hidden
        atom_embeddings: list[Tensor] = [atom_features]
        atom_attention: list[Tensor] = []
        neighbor_state = F.leaky_relu(
            self.neighbor_projection(torch.cat((x[source], edge_attr), dim=-1))
        )

        for layer, (align, attend, gru) in enumerate(
            zip(self.atom_align, self.atom_attend, self.atom_gru, strict=True)
        ):
            if layer:
                neighbor_state = atom_features[source]
            alignment_input = torch.cat((atom_features[target], neighbor_state), dim=-1)
            scores = F.leaky_relu(
                align(
                    F.dropout(alignment_input, p=self.dropout, training=self.training)
                )
            ).squeeze(-1)
            weights = softmax(scores, target, num_nodes=num_nodes)
            values = attend(
                F.dropout(neighbor_state, p=self.dropout, training=self.training)
            )
            context = _scatter_context(weights, values, target, num_nodes)
            atom_hidden = gru(F.elu(context), atom_hidden)
            atom_features = F.relu(atom_hidden)
            atom_attention.append(weights)
            atom_embeddings.append(atom_features)

        fingerprint = global_add_pool(atom_features, graph_batch, size=num_graphs)
        molecule_attention: list[Tensor] = []
        molecule_state = fingerprint
        for _ in range(self.num_molecule_layers):
            query = F.relu(molecule_state)[graph_batch]
            alignment_input = torch.cat((query, atom_features), dim=-1)
            scores = F.leaky_relu(self.molecule_align(alignment_input)).squeeze(-1)
            weights = softmax(scores, graph_batch, num_nodes=num_graphs)
            values = self.molecule_attend(
                F.dropout(atom_features, p=self.dropout, training=self.training)
            )
            context = _scatter_context(weights, values, graph_batch, num_graphs)
            molecule_state = self.molecule_gru(F.elu(context), molecule_state)
            molecule_attention.append(weights)

        prediction = self.predictor(
            F.dropout(molecule_state, p=self.dropout, training=self.training)
        )
        if not collect_trace:
            return prediction, None
        return prediction, AttentiveFPTrace(
            atom_attention=tuple(atom_attention),
            molecule_attention=tuple(molecule_attention),
            atom_embeddings=tuple(atom_embeddings),
            fingerprint=molecule_state,
        )


def _scatter_context(
    weights: Tensor, values: Tensor, index: Tensor, dim_size: int
) -> Tensor:
    """Compute a zero-filled segmented weighted sum, including empty groups."""

    return scatter(
        weights.unsqueeze(-1) * values, index, dim=0, dim_size=dim_size, reduce="sum"
    )


__all__ = ["AttentiveFP", "AttentiveFPTrace"]
