"""Delaney regression entry point from the neural-fingerprint distribution."""

import math

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch

from ...method_profiles import MethodProfile
from ...objectives import LossTerm, ObjectiveDefinition, ObjectiveResult
from ...tasks import (
    RegressionTaskAdapter,
    TaskAdapter,
    transform_targets,
    validate_task_batch,
)
from ..base import ModelTrainingOutput
from .model import NeuralFingerprint


def _mean_square(*modules: nn.Module) -> Tensor:
    weights = [p.flatten() for module in modules for p in module.parameters()]
    return torch.cat(weights).square().mean()


class DelaneyFingerprint(NeuralFingerprint):
    allow_overflow = False

    def __init__(
        self,
        num_targets: int,
        *,
        depth: int = 4,
        hidden_dim: int = 20,
        fingerprint_dim: int = 50,
        predictor_hidden_dim: int = 100,
        normalization: str = "legacy",
        init_scale: float = math.exp(-4),
        l2_reg: float = math.exp(-2),
    ) -> None:
        if num_targets != 1 or predictor_hidden_dim is None:
            raise ValueError(
                "The neural-fingerprint example has one target and a hidden predictor layer"
            )
        if not 0 < init_scale < math.inf or not 0 <= l2_reg < math.inf:
            raise ValueError(
                "Expected finite positive initialization scale and nonnegative regularization"
            )
        super().__init__(
            depth=depth,
            hidden_dim=hidden_dim,
            fingerprint_dim=fingerprint_dim,
            predictor_hidden_dim=predictor_hidden_dim,
            normalization=normalization,
            init_scale=init_scale,
        )
        self.l2_reg = l2_reg

    def forward_training(self, batch: Batch) -> ModelTrainingOutput:
        return ModelTrainingOutput(
            self(batch),
            components={
                "encoder_l2": self.l2_reg * _mean_square(self.convs, self.out_linears),
                "predictor_l2": self.l2_reg
                * _mean_square(self.predictor_fc1, self.predictor_fc2),
            },
        )


class RegularizedRMSE:
    name = "neural_fingerprint_rmse_separate_l2_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "fit_scope": "none",
            "reduction": "batch_rmse_plus_separate_mean_squared_encoder_and_predictor_weights_including_biases",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        if not isinstance(adapter, RegressionTaskAdapter):
            raise ValueError("Neural Fingerprint Delaney requires regression")
        valid = validate_task_batch(output.prediction, targets, mask)
        count = int(valid.sum())
        if count == 0:
            return None
        if adapter.scaler is not None:
            targets = transform_targets(targets, adapter.scaler, valid)
        residual = output.prediction[valid] - targets[valid]
        return ObjectiveResult(
            {
                "rmse": LossTerm(residual.norm() * math.sqrt(count), count),
                "encoder_l2": LossTerm(output.components["encoder_l2"], 1),
                "predictor_l2": LossTerm(output.components["predictor_l2"], 1),
            }
        )


_FILES = {
    "examples/regression.py": "3124bf152aac2ce9e485012e2693eb7f97718f836c12f133457685261425dced",
    "neuralfingerprint/build_vanilla_net.py": "2f191dbe853aeec0c35ca877ce1403e6b7edfd79703032bbf1322e4c938147fc",
    "neuralfingerprint/features.py": "584414b7a618cc18a286a55d642d68b1ce4d9474e98d0348eec3acda4e2ae702",
    "neuralfingerprint/build_convnet.py": "47a7b455e191a0209dd215c9e76a9f41f153a62c10aee74e89ea4e13580dc0c2",
    "neuralfingerprint/util.py": "b658bf0ee93feb24e638ce2e6f968ae2a4d3c722d4ae84323c2616f6ed42a9a3",
    "neuralfingerprint/optimizers.py": "586933768277a828bf95ab351824054533d2de7b50500ab29b1e0b2766ec8175",
    "neuralfingerprint/mol_graph.py": "7108c17669ca2c54b5cfe8f85ca2d07a33137618ebfe2b691cdfc1339937f647",
    "neuralfingerprint/rdkit_utils.py": "8dd836f2fb7b4ba79904f31405bc3a8a70033ffe51eb1d73c11d53fe2dad971d",
}

NEURAL_FP_PROFILE = MethodProfile(
    name="neural_fp_delaney_v1",
    factory=DelaneyFingerprint,
    source_files=_FILES,
    source="neural-fingerprint/examples/regression.py run_conv_experiment",
    parameters={
        "depth": 4,
        "hidden_dim": 20,
        "fingerprint_dim": 50,
        "predictor_hidden_dim": 100,
        "normalization": "legacy",
        "init_scale": math.exp(-4),
        "l2_reg": math.exp(-2),
    },
    fixed_parameters=("normalization",),
    training={
        "optimizer": "adam",
        "learning_rate": math.exp(-6),
        "epochs": 100,
        "max_steps": 100,
        "batch_size": 100,
        "weight_decay": 0.0,
        "scheduler": "none",
        "scheduler_parameters": {},
        "patience": None,
        "shuffle": False,
    },
    tasks={"regression": {"loss": "mse", "target_scaling": True}},
    objective=ObjectiveDefinition(RegularizedRMSE.name, lambda _: RegularizedRMSE()),
    target_execution="independent",
    observed_training_only=True,
    batch_dependent=True,
    required_fields=NeuralFingerprint.required_batch_fields,
    representation="neural_fp_62_6_degree_0_to_5",
    graph_transform="neural_fingerprint_inputs",
    protocol_adaptations=(
        "torch_rng_instead_of_numpy_flat_vector",
        "allow_bondless_batches",
        "shared_selection_within_100_updates",
    ),
)
