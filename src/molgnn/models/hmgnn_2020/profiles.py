"""HMGNN CLI distance graph, train-only order calibration and three-head MAE."""

from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch_geometric.data import Data

from ...method_profiles import MethodProfile
from .model import HMGNN, OrderOutputHead

_FILES = {
    "main.py": "bbb207390457df73c1d1fcf17395ca9383e88c67e3583fba77ba2cb15b1fb70a",
    "Model/HMGNN.py": "93c20afa8c14ee3248c96225ffbb787a1e0a7cfd6bf8872a50fb4e4137701e61",
    "Model/dgl_layers/interaction_layer.py": "651e4243f57dfea65d395819dcb971f5a607d60ecacfc9eaf9ee69a0d4b14338",
    "Model/torch_layers/rbf.py": "7bf3fbacb7ca702803c378748411a9f809f6a4ecbee27e142555eed926a0b8a3",
    "Model/torch_layers/mlp.py": "089cae349a2eeabd889254f353caf8f21f822dc80cc3c8f2871bc19739cb57e1",
    "Model/torch_layers/initializer.py": "ac53dfe9ae1b69250d30bcabdebea61aab4e7b75f240df152a807b70fe61c974",
    "Model/torch_layers/activation.py": "39bba26e4a8efc7a90076151866c6e20f12cc63b4a2b4c368993873eb37ec086",
    "Data.py": "7d9340ead09dc8b532492cba04ca4906a84808ad2f0eb7392e5bdd6839e028e3",
    "DataLoader.py": "79c7ccd01f3d767d2817c2192d7c12a431531507a9b02e8d7e9d363bae1414f8",
    "Util.py": "a398914956e1a60b1683458dc1f9af11d6a1ddbe4a49e4deffeabc68a769cb4a",
}
_QM9_ELEMENTS = (1, 6, 7, 8, 9)


class CalibratedOrderHead(OrderOutputHead):
    def __init__(self, hidden_dim: int, num_targets: int, num_types: int) -> None:
        super().__init__(hidden_dim, num_targets, num_types)
        self.mean = nn.Parameter(torch.zeros(num_targets))
        self.std = nn.Parameter(torch.ones(num_targets))

    def calibrate(self, output: Tensor) -> Tensor:
        return output * self.std + self.mean

    @torch.no_grad()
    def fit_statistics(self, counts: Tensor, labels: Tensor, mask: Tensor) -> None:
        # Each graph contributes its target divided by its order size once
        # per node of that order, exactly as DataLoader.get_statistics does.
        weights = counts[:, None] * mask
        totals = weights.sum(0)
        if (totals == 0).any():
            raise ValueError("HMGNN needs observed training targets on nonempty orders")
        values = torch.where(mask, labels, 0.0) / counts[:, None].clamp_min(1)
        mean = (weights * values).sum(0) / totals
        variance = (weights * (values - mean).square()).sum(0) / totals
        self.mean.copy_(mean)
        self.std.copy_(variance.sqrt())


class CalibratedHMGNN(HMGNN):
    output_layer = CalibratedOrderHead
    fusion_slope = 0.2

    def fit_training_statistics(self, training: Iterable[tuple[Data, Tensor]]) -> None:
        sizes, labels, masks = [], [], []
        for sample, target in training:
            sizes.append(
                (sample.atomic_number.numel(), sample.hmgnn_body_atom_index.size(1))
            )
            labels.append(target)
            masks.append(sample.y_mask)
        if not sizes:
            raise ValueError("HMGNN requires a nonempty training set")
        counts = torch.tensor(sizes, device=labels[0].device)
        observed = torch.cat(masks)
        values = torch.cat(labels)
        self.atom_output.fit_statistics(counts[:, 0], values, observed)
        self.body_output.fit_statistics(counts[:, 1], values, observed)

    @torch.no_grad()
    def project_parameters(self) -> None:
        for basis in (
            self.atom_distance_basis,
            self.body_distance_basis,
            self.angle_basis,
        ):
            basis.centers.clamp_min_(0)
            basis.beta.clamp_min_(0)
        self.atom_output.std.clamp_min_(0)
        self.body_output.std.clamp_min_(0)


class QM9HMGNN(CalibratedHMGNN):
    elements = _QM9_ELEMENTS


def _profile(qm9: bool) -> MethodProfile:
    return MethodProfile(
        name="hmgnn_qm9_cli_v1" if qm9 else "hmgnn_extended_regression_v1",
        factory=QM9HMGNN if qm9 else CalibratedHMGNN,
        parameters={
            "hidden_dim": 128,
            "num_interactions": 5,
            "num_residual": 1,
            "num_radial": 64,
            "num_angular": 64,
            "cutoff": 5.0,
            "max_atomic_number": max(_QM9_ELEMENTS) if qm9 else 118,
        },
        fixed_parameters=("max_atomic_number", "cutoff"),
        training={
            "optimizer": "adam",
            "amsgrad": True,
            "learning_rate": 1e-3,
            "weight_decay": 1e-6,
            "batch_size": 32,
            "epochs": 3_000_000,
            "max_steps": 3_000_000,
            "patience": None,
            "scheduler": "step",
            "scheduler_parameters": {"step_size": 2_000_000, "gamma": 0.1},
        },
        tasks={"regression": {"loss": "mae", "target_scaling": False}},
        graph_transform="hmgnn_inputs",
        required_fields=HMGNN.required_batch_fields,
        representation="hmgnn_qm9_5_15" if qm9 else "hmgnn_extended_118",
        source="HMGNN/main.py CLI, Data.py and DataLoader.py, cutoff 5",
        source_files=_FILES,
        target_execution="independent" if qm9 else "joint",
        evidence="PINNED_COMPONENTS",
        protocol_adaptations=(
            "supplied_dataset_target_units_without_qm9_atom_reference_subtraction",
            "epoch_validation_and_shared_selection_without_source_step_tolerance",
            "singleton_batchnorm_uses_running_statistics",
            *(("expanded_vocabulary_and_masked_multioutput_heads",) if not qm9 else ()),
        ),
    )


HMGNN_PROFILES = (_profile(True), _profile(False))
