"""Selected conv_qsar_fast configuration files and their active builder branches."""

from torch import Tensor

from ...method_profiles import MethodProfile
from ...objectives import LossTerm, ObjectiveDefinition, ObjectiveResult
from ...tasks import TaskAdapter, validate_binary_targets
from ..base import ModelTrainingOutput
from .model import MolecularGraphEmbedding

_FILES = {
    "main/main_cv.py": "e2db066a2a3722fa9b171e7e55069effe9de433c4727b6f19773809576795785",
    "main/core.py": "1b453b558efc9375940753da2a5ea5de4d022ea25b479a89a01aa3c6885afca6",
    "main/data.py": "9e363d06418ef6d8f026e998f482cf85349711c8bd13314f94debf079d41005b",
    "utils/neural_fp.py": "5788fd175351335e36ae058439529eb07a6de232a4e67963b6d0ea7c1c83bb0f",
    "utils/parse_cfg.py": "1a5d333954f74be80c09d529d7010e29e3f879c06d2a5709e365404d6979e353",
    "inputs/De-aq.cfg": "177255e9a14f67e017bb026e66b376db7075baa9de8d3f40207d9cccd40229b9",
    "inputs/Ab-oct.cfg": "8eaec38cea64d2bdbce7556de69e1b9c7382567b3d151ecde998c4a3b42e2b8d",
    "inputs/Br-tm.cfg": "f4186d10239c591200b88c2f44a5c80fe096ab67132c0f413be621697eca4889",
    "inputs/tox21_all_traintest_MSE_fullsize.cfg": "b5758f5ce6b63fc3be928028ab73a4dd0f737fc23fd3d903db9a50424b637f4b",
    "keras/optimizers.py": "779537c464446fe5f5dea8cb8099a36db37204cf86fdff99b6abef6e2fea2a80",
}

_COMMON = {
    "depth": 5,
    "message_dim": 32,
    "fingerprint_dim": 512,
    "input_atom_dim": 32,
    "input_bond_dim": 8,
}
_RECIPE = {
    "weight_decay": 0.0,
    "optimizer_eps": 1e-8,
    "batch_size": 1,
    "patience": 10,
    "scheduler": "none",
    "scheduler_parameters": {},
}
_SOURCE = "connorcoley/conv_qsar_fast 879c69203b8e820feb86fe8e712c2b5f710e91e9 main/core.py + inputs/"
_FEATURES = "coley_2017_features"
_CHANGES = (
    "shared_heldout_selection",
    "support_bondless_inputs",
    "keras_2.0.2_optimizer_defaults_original_revision_UNKNOWN",
)


class Tox21Embedding(MolecularGraphEmbedding):
    def __init__(
        self,
        num_targets: int,
        *,
        depth: int = 5,
        message_dim: int = 32,
        fingerprint_dim: int = 512,
        predictor_hidden_dim: int = 1200,
        predictor_second_dim: int = 600,
        dropout: float = 0.0,
        input_atom_dim: int = 32,
        input_bond_dim: int = 8,
    ) -> None:
        if num_targets != 12:
            raise ValueError(
                "Coley tox21_all_traintest_MSE_fullsize requires 12 binary targets"
            )
        super().__init__(
            depth,
            message_dim,
            fingerprint_dim,
            predictor_hidden_dim,
            dropout,
            num_targets,
            input_atom_dim,
            input_bond_dim,
            predictor_second_dim,
        )


class MaskedProbabilityMSE:
    name = "coley_tox21_sigmoid_sum_mse_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "fit_scope": "none",
            "reduction": "sum_squared_probability_error_per_molecule",
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        valid = validate_binary_targets(output.prediction, targets, mask)
        if not valid.any():
            return None
        error = output.prediction[valid].sigmoid() - targets[valid]
        return ObjectiveResult(
            {"property": LossTerm(error.square().sum(), len(targets))}
        )


MGE_PROFILES = (
    MethodProfile(
        name="coley_solubility_v1",
        source=_SOURCE + "De-aq.cfg, Ab-oct.cfg and Br-tm.cfg",
        source_files=_FILES,
        factory=MolecularGraphEmbedding,
        parameters={
            **_COMMON,
            "predictor_hidden_dim": 50,
            "predictor_second_dim": None,
            "dropout": 0.5,
        },
        fixed_parameters=("input_atom_dim", "input_bond_dim", "predictor_second_dim"),
        training={
            **_RECIPE,
            "epochs": 100,
            "optimizer": "adamw_raw_eps",
            "learning_rate": 0.01,
        },
        tasks={"regression": {"loss": "mse", "target_scaling": False}},
        target_execution="independent",
        observed_training_only=True,
        graph_transform=_FEATURES,
        required_fields=MolecularGraphEmbedding.required_batch_fields,
        representation="coley_32_8_descriptors",
        protocol_adaptations=_CHANGES,
    ),
    MethodProfile(
        name="coley_tox21_v1",
        source=_SOURCE + "tox21_all_traintest_MSE_fullsize.cfg",
        source_files=_FILES,
        factory=Tox21Embedding,
        target_width=12,
        parameters={
            **_COMMON,
            "predictor_hidden_dim": 1200,
            "predictor_second_dim": 600,
            "dropout": 0.0,
        },
        fixed_parameters=("input_atom_dim", "input_bond_dim"),
        training={
            **_RECIPE,
            "epochs": 300,
            "optimizer": "adadelta",
            "learning_rate": 1.0,
            "adadelta_rho": 0.95,
        },
        tasks={
            "binary_classification": {
                "loss": "bce_with_logits",
                "target_scaling": False,
            }
        },
        graph_transform=_FEATURES,
        required_fields=Tox21Embedding.required_batch_fields,
        representation="coley_32_8_descriptors_tox21",
        objective=ObjectiveDefinition(
            MaskedProbabilityMSE.name, lambda _: MaskedProbabilityMSE()
        ),
        protocol_adaptations=(
            *_CHANGES,
            "replace_all_train_with_shared_partitions",
            "return_pre_sigmoid_logits",
        ),
    ),
)
