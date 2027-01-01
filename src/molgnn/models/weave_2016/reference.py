"""DeepChem 455d07f Weave. The repaired variant keeps the same forward function and restores gradients."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.data import Batch

from ..contracts import positive_ints
from .layers import GaussianHistogramReadout, WeaveModule
from .model import WeaveInputs


class _ReferenceNorm(nn.BatchNorm1d):
    """The wrapper uses inference statistics even when training the affine parameters."""

    def __init__(self, width: int):
        super().__init__(width, eps=1e-3, momentum=0.99)

    def forward(self, values: Tensor) -> Tensor:
        return F.batch_norm(
            values,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            training=False,
            eps=self.eps,
        )


class _Projection(nn.Module):
    def __init__(self, inputs: int, outputs: int, trainable: bool):
        super().__init__()
        weight = nn.init.xavier_uniform_(torch.empty(inputs, outputs))
        bias = torch.zeros(outputs)
        if trainable:
            self.weight = nn.Parameter(weight)
            self.bias = nn.Parameter(bias)
        else:
            self.register_buffer("weight", weight)
            self.register_buffer("bias", bias)

    def forward(self, values: Tensor) -> Tensor:
        return values @ self.weight + self.bias


class _ReferenceBlock(WeaveModule):
    pair_atoms_first = True

    def __init__(self, atoms: int, pairs: int, trainable: bool, final: bool):
        nn.Module.__init__(self)
        self.hidden_dim = 50
        self.atom_to_atom = _Projection(75, 50, trainable)
        self.pair_to_atom = _Projection(14, 50, trainable)
        self.update_atom = _Projection(100, atoms, trainable)
        # Only intermediate pair outputs feed another atom update.
        self.atom_to_pair = _Projection(150, 50, trainable and not final)
        self.pair_to_pair = _Projection(14, 50, trainable and not final)
        self.update_pair = _Projection(100, pairs, trainable and not final)
        self.atom_to_atom_norm = _ReferenceNorm(50)
        self.pair_to_atom_norm = _ReferenceNorm(50)
        self.update_atom_norm = _ReferenceNorm(atoms)
        self.atom_to_pair_norm = _ReferenceNorm(50)
        self.pair_to_pair_norm = _ReferenceNorm(50)
        self.update_pair_norm = _ReferenceNorm(pairs)
        if trainable and final:
            for norm in (
                self.atom_to_pair_norm,
                self.pair_to_pair_norm,
                self.update_pair_norm,
            ):
                norm.requires_grad_(False)
        for projection in self.children():
            if isinstance(projection, _Projection):
                nn.init.trunc_normal_(projection.weight, std=0.03)


class _Histogram(GaussianHistogramReadout):
    def gaussian_histogram(self, atom_states: Tensor) -> Tensor:
        distribution = torch.distributions.Normal(self.means, self.stds)
        peak = distribution.log_prob(self.means).exp()
        memberships = distribution.log_prob(atom_states.unsqueeze(-1)).exp() / peak
        return F.normalize(memberships, p=1, dim=-1).flatten(1)


class DeepChemWeave(WeaveInputs):
    required_batch_fields = (
        "weave_atom",
        "weave_pair_index",
        "weave_pair_attr",
        "batch",
    )
    atom_dim = 75
    pair_dim = 14

    def __init__(
        self,
        num_targets: int,
        *,
        classification: bool,
        repair_gradients: bool,
        num_weave_modules: int = 2,
        hidden_dim: int = 50,
        graph_feature_dim: int = 128,
        predictor_hidden_dims: Sequence[int] = (2000, 100),
    ) -> None:
        super().__init__()
        widths = positive_ints(predictor_hidden_dims, "predictor_hidden_dims")
        positive_ints(
            (num_weave_modules, hidden_dim, graph_feature_dim, num_targets),
            "Weave dimensions",
        )
        if len(widths) != 2:
            raise ValueError("DeepChem Weave requires two hidden predictor widths")
        self.classification = classification
        self.repair_gradients = repair_gradients
        self.weave_modules = nn.ModuleList()
        for index in range(num_weave_modules):
            final = index == num_weave_modules - 1
            atoms, pairs = (hidden_dim, hidden_dim) if final else (75, 14)
            self.weave_modules.append(
                _ReferenceBlock(atoms, pairs, repair_gradients, final)
            )
        self.projection = nn.Linear(hidden_dim, graph_feature_dim)
        self.projection_norm = _ReferenceNorm(graph_feature_dim)
        self.readout = _Histogram(graph_feature_dim)
        self.hidden = nn.ModuleList()
        inputs = self.readout.output_dim
        for width in widths:
            linear = nn.Linear(inputs, width)
            nn.init.trunc_normal_(linear.weight, std=0.01)
            nn.init.zeros_(linear.bias)
            self.hidden.append(nn.Sequential(linear, _ReferenceNorm(width), nn.ReLU()))
            inputs = width
        self.predictor = nn.Linear(inputs, num_targets * (2 if classification else 1))

    def fingerprint(self, batch: Batch) -> Tensor:
        atoms, pairs, pair_index, graph_batch, count = self._batch_tensors(batch)
        for block in self.weave_modules:
            if not self.repair_gradients:
                atoms, pairs = atoms.detach(), pairs.detach()
            atoms, pairs = block(atoms, pairs, pair_index)
        features = self.projection_norm(self.projection(atoms).tanh())
        if not self.repair_gradients:
            features = features.detach()
        return self.readout(features, graph_batch, count)

    def forward(self, batch: Batch) -> Tensor:
        state = self.fingerprint(batch)
        for layer in self.hidden:
            state = layer(state)
        output = self.predictor(state)
        if self.classification:
            logits = output.unflatten(-1, (-1, 2))
            return logits[:, :, 1] - logits[:, :, 0]
        return output
