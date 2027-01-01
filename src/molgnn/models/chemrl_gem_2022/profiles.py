"""First candidate of each release sweep, with independently tunable encoder and head rates."""

from dataclasses import dataclass

from torch import Tensor
from torch.nn import functional as F

from ...method_profiles import MethodProfile
from ...objectives import LossTerm, ObjectiveDefinition, ObjectiveResult
from ...tasks import (
    RegressionTaskAdapter,
    TaskAdapter,
    validate_binary_targets,
    validate_task_batch,
)
from ..base import ModelTrainingOutput
from .model import ChemRLGEM

_FILES = {
    "apps/pretrained_compound/ChemRL/GEM/README.md": "805c22206ccd7b815648849f87257250e2ea9af9abe4dd50708f453cbae95b07",
    "apps/pretrained_compound/ChemRL/GEM/scripts/finetune_class.sh": "9b37a946e0523aaa144e2aeda58efc3b31a4787025331d49e97383d5e8a7e2ad",
    "apps/pretrained_compound/ChemRL/GEM/scripts/finetune_regr.sh": "d104956a409f38c7493fd21b811789ef8f4c186003f8d119e2926693ed47bf53",
    "apps/pretrained_compound/ChemRL/GEM/finetune_class.py": "3525ed68a30f7e98b3d131dc7b13b8b2d56afc1ecbf0b227381da350f9d1391c",
    "apps/pretrained_compound/ChemRL/GEM/finetune_regr.py": "6d069061b47f92409f7d1db126b5833fe7695816e2a1b22dc9b211aaf91e7254",
    "apps/pretrained_compound/ChemRL/GEM/pretrain.py": "c46f816a74171d07245688a774b73f54ac5bf39d5fc253720f061c79c616b19f",
    "apps/pretrained_compound/ChemRL/GEM/src/model.py": "17469efcd947047dd304abb63be4250f3afd28961d5f82f76e8c2d76c9fc5012",
    "apps/pretrained_compound/ChemRL/GEM/src/featurizer.py": "ab0c0abb531ff710babc0ccda8a0959033eb53003b52ed684ca6355422545e24",
    "apps/pretrained_compound/ChemRL/GEM/src/utils.py": "ba2ff7fed13f90910da8604caf46864bbba7bc0cf1f2ef9ac8bd24633fa80e08",
    "apps/pretrained_compound/ChemRL/GEM/model_configs/geognn_l8.json": "2f1537df3fbc98cc5b85f04ce89afc7c4da10e2433c0a1c84ce290f7267fef82",
    "apps/pretrained_compound/ChemRL/GEM/model_configs/down_mlp2.json": "2bf10c6bc64a4d9d739948f4557d42bc040b57d655f46373f4f8e4cdfb20e9a3",
    "apps/pretrained_compound/ChemRL/GEM/model_configs/down_mlp3.json": "539aa13abdc03044120baf1399d84bf29dfb6b852cac6178228a34d3b8802a4b",
    "apps/pretrained_compound/ChemRL/GEM/model_configs/pretrain_gem.json": "958ca13b98486e769e3d7902f32e1465bf0656e08022ae07236a64e3aa4ce426",
    "pahelix/utils/compound_tools.py": "7dffb18b8f23a62cac2ab746f396c517a040a35b3e74ceae3f40ea2c53f74487",
    "pahelix/utils/compound_constants.py": "5b5f076944fb4c6a453f2fa6917c4a98e7e95aff2b52b28d156c6665f174fda1",
    "pahelix/featurizers/gem_featurizer.py": "eb8b53d3aebfe5f0498f322546ae926b1706f31832eb5bd7fb091348e40208ce",
    "pahelix/networks/basic_block.py": "04962b043b234690ad2dd05a90e776752d0ef5d8b6b43cba04ede182132f7da1",
    "pahelix/networks/gnn_block.py": "b78163c6033e9b15044756f13b400109cadc6c90c44e6d214e3679ed11e1b0ce",
    "pahelix/networks/compound_encoder.py": "3847bd4707fd927dfcf35e0114f4300649597b1f11c7087d1d58942db4da318c",
    "pahelix/model_zoo/gem_model.py": "e413f25128d5382af98fe6ad7ce0016dfb5c07d04c92454391c141b52727c154",
}

_WEIGHTS = {
    "classification": "2c315b6eca37843f45a6431fd6e32ad1b610d25d79a42c197e55ce7fe1c226fa",
    "regression": "c99f34c8145ba9f0030193e844a4d39801dcfd33d54ae3fc828d034a58e5b67f",
}


@dataclass(frozen=True)
class GEMObjective:
    classification: bool

    @property
    def name(self) -> str:
        return "gem_sigmoid_bce_v1" if self.classification else "gem_standardized_l1_v1"

    def metadata(self) -> dict[str, object]:
        return {
            "id": self.name,
            "fit_scope": "none"
            if self.classification
            else "training_targets_if_scaled",
            "reduction": "mean_observed_label",
            "training_scale_epsilon": 0.0 if self.classification else 1.0e-5,
        }

    def __call__(
        self,
        output: ModelTrainingOutput,
        targets: Tensor,
        mask: Tensor,
        adapter: TaskAdapter,
    ) -> ObjectiveResult | None:
        predictions = output.prediction
        validate = (
            validate_binary_targets if self.classification else validate_task_batch
        )
        observed = validate(predictions, targets, mask)
        count = int(observed.sum())
        if not count:
            return None
        if self.classification:
            loss = F.binary_cross_entropy(
                predictions[observed].sigmoid(), targets[observed], reduction="sum"
            )
        else:
            if not isinstance(adapter, RegressionTaskAdapter):
                raise ValueError("GEM regression requires a regression task")
            if adapter.scaler is not None:
                mean = adapter.scaler.mean.to(targets)
                std = adapter.scaler.scale.to(targets)
                targets = (targets - mean) / (std + 1.0e-5)
            loss = F.l1_loss(predictions[observed], targets[observed], reduction="sum")
        return ObjectiveResult({"property": LossTerm(loss, count)})


def _profile(group: str, batch_size: int, classification: bool) -> MethodProfile:
    variant = "classification" if classification else "regression"
    task = "binary_classification" if classification else "regression"
    dropout = 0.2 if classification else 0.1
    objective = GEMObjective(classification)
    return MethodProfile(
        name=f"gem_{group}_v1",
        source="PaddlePaddle/PaddleHelix 8e3991ab1209134b148b05d44e784a43eaa4484d ChemRL/GEM scripts",
        source_files=_FILES,
        checkpoint_hashes={f"gem_{variant}": _WEIGHTS[variant]},
        parameters={
            "hidden_dim": 32,
            "num_layers": 8,
            "pooling": "mean",
            "dropout": dropout,
            "head_layers": 2,
            "head_hidden_dim": 128,
            "head_dropout": dropout,
            "paddle_head_init": True,
            "pretrained_variant": variant,
        },
        fixed_parameters=(
            "hidden_dim",
            "num_layers",
            "pooling",
            "pretrained_variant",
            "paddle_head_init",
        ),
        graph_transform="gem_compoundkit",
        required_fields=ChemRLGEM.required_batch_fields,
        representation="compoundkit_legacy_vocab_ht",
        training={
            "epochs": 100,
            "patience": None,
            "batch_size": batch_size,
            "min_batch_fraction": 0.5,
            "learning_rate": 0.001,
            "learning_rate_overrides": {"encoder.": 0.001},
            "optimizer": "adam",
            "weight_decay": 0.0,
            "scheduler": "none",
            "scheduler_parameters": {},
        },
        tasks={
            task: {
                "loss": "bce_with_logits" if classification else "mae",
                "target_scaling": not classification,
            }
        },
        objective=ObjectiveDefinition(objective.name, lambda _: objective),
        protocol_adaptations=(
            "first_shell_grid_candidate",
            "shared_geometry_in_place_of_mmff_conformer_search",
            "train_only_statistics_and_masked_missing_labels",
            "fixed_checkpoint_era_rdkit_categories",
            "validation_selection_then_locked_test",
        ),
    )


GEM_PROFILES = (
    _profile("class", 32, True),
    _profile("tox", 128, True),
    _profile("regr", 32, False),
    _profile("freesolv", 30, False),
    _profile("qm8_qm9", 256, False),
)
