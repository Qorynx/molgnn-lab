"""Executable ResGAT defaults with the ragged stereochemistry column repaired."""

from collections.abc import Mapping

import torch
from rdkit import Chem
from torch import Tensor
from torch.nn import functional as F

from ...data import MolecularData
from ...method_profiles import MethodProfile
from ...objectives import LossTerm, ObjectiveDefinition, ObjectiveResult
from ...tasks import RegressionTaskAdapter, TaskAdapter, validate_binary_targets
from ...transforms.attentive_fields import atom_fields, cip_flags, ordered_features
from ..base import ModelTrainingOutput
from .model import ResGAT

_FILES = {
    "models/graph_residual_nw.py": "9f9fb52f81d513b304e7bc6a21ec989fd04c807e4d5ab9890fe6dc6630b0fa27",
    "models/basic_block.py": "21535b7e1b65f9178fed33eab6b4c33a628dbd5187815c4caa3ea950b459b9de",
    "config/config.yaml": "7c19ba805b2cf6214e3ac7d5b75e899b6fa87c82b4c7e715b45e139aa279dc8d",
    "run_training.py": "e17e5ed7781a4ce65253ee886f4ce3e8698713b71336ff56760f566c9a0ed7c0",
    "data/utils.py": "7925c77f0c1521642905d578f8f339f6bd0e35fad3a7dd59228db4841fa7a7b3",
    "data/process_binary.py": "d92f8548ac5dfc0e1a11b8fc7169b59873defef26e49ddc6c7b92f932eefa9fe",
    "data/process_multitask.py": "b4c0dffcd6b294b0486eb7292cfa971c0992a1ad0e5fed7ff609951aa86b9ad6",
    "data/process_regression.py": "0a1bef2f10e92056269459afd6d7f2a8c93b3efa89afdef37a67dcabf0990681",
    "train_func_regression.py": "732ee09a2d3f1a9666e38030126def8c0d7ef7dd8b0690fd471bc576d2451c0c",
    "train_func_multitask.py": "24e92cf5165b4e192ba479292718995933fd7f30c2b23754343452ae6c8796f3",
    "models/utils.py": "ffc16a69c08b3f3e45b76cc1e6ce9db4a193296b5facbc822cbbafd50bf22a39",
    "train_func_binary.py": "f2b7ef31b7e455b4f8ad9b74861fda5cacd3d76b8924db803c9cdbf2b1663260",
}


def _atom_features(atom: Chem.Atom) -> list[float]:
    degree = atom.GetDegree()
    if degree not in range(8):
        raise ValueError("ResGAT supports atom degrees 0 through 7")
    flags = [float(degree == value) for value in range(8)]
    # Legacy data/utils.py appends the possible bit twice when a CIP code exists.
    return [
        *atom_fields(atom, flags),
        float(atom.HasProp("_ChiralityPossible")),
        *cip_flags(atom),
    ]


def add_resgat_features(data: MolecularData) -> MolecularData:
    result = data.clone()
    result.resgat_x, result.resgat_edge_index, result.resgat_edge_attr = (
        ordered_features(data, _atom_features)
    )
    return result


class SourceResGAT(ResGAT):
    required_batch_fields = (
        "resgat_x",
        "resgat_edge_index",
        "resgat_edge_attr",
        "batch",
    )
    shortcut_slope = 0.01
    activate_second = False

    def __init__(
        self,
        num_targets: int,
        hidden_dim: int,
        num_blocks: tuple[int, ...],
        embed_sizes: tuple[int, ...],
    ) -> None:
        super().__init__(41, 10, num_targets, hidden_dim, num_blocks, embed_sizes)


class ResGATObjective:
    name = "resgat_rmse_or_task_mean_bce_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "fit_scope": "none",
            "regression": "sqrt_observed_mse_plus_1e-6",
            "binary_classification": "sum_observed_task_means_divided_by_all_tasks",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        prediction = output.prediction
        if isinstance(adapter, RegressionTaskAdapter):
            mse = adapter.loss(prediction, targets, mask)
            if mse is None:
                return None
            return ObjectiveResult({"batch_rmse": LossTerm(torch.sqrt(mse + 1e-6), 1)})
        valid = validate_binary_targets(prediction, targets, mask)
        if not valid.any():
            return None
        losses = F.binary_cross_entropy_with_logits(
            prediction, targets.masked_fill(~valid, 0), reduction="none"
        ).masked_fill(~valid, 0)
        counts = valid.sum(0)
        task_losses = losses.sum(0) / counts.clamp_min(1)
        return ObjectiveResult(
            {"task_mean_bce": LossTerm(task_losses.sum(), targets.size(1))}
        )


def _objective(_support: Mapping[str, object]) -> ResGATObjective:
    return ResGATObjective()


RESGAT_PROFILE = MethodProfile(
    name="resgat_2023_fixed_cip_v1",
    factory=SourceResGAT,
    parameters={
        "hidden_dim": 128,
        "num_blocks": (3, 2, 2, 1),
        "embed_sizes": (64, 128, 64, 64),
    },
    training={
        "optimizer": "adam",
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "epochs": 20,
        "batch_size": 64,
        "patience": None,
        "scheduler": "none",
    },
    tasks={
        "regression": {"loss": "mse", "target_scaling": False},
        "binary_classification": {"loss": "bce_with_logits", "target_scaling": False},
    },
    objective=ObjectiveDefinition(ResGATObjective.name, _objective),
    graph_transform="resgat_41_10",
    required_fields=SourceResGAT.required_batch_fields,
    representation="resgat_41_10_fixed_cip",
    source="2023-ResGAT-main/config/config.yaml and run_training.py",
    source_files=_FILES,
    evidence="PINNED_COMPONENTS",
    protocol_adaptations=(
        "one_chirality_possible_flag_for_all_atoms_instead_of_ragged_41_42",
        "stable_logit_bce_in_place_of_sigmoid_bce",
        "masked_multioutput_regression",
        "shared_training_seed_in_place_of_constructor_reseed",
    ),
)
