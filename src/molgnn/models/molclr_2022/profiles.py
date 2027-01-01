"""Official config_finetune.yaml, with source per-target task objectives."""

from functools import partial

from ...method_profiles import MethodProfile
from ...objectives import ObjectiveDefinition
from .native import SourceMolCLRFinetune
from .objective import MOLCLR_CLASSIFICATION_OBJECTIVE, regression_objective
from .source import OFFICIAL_WEIGHTS, SOURCE_FILES


def molclr_profiles(variant: str) -> tuple[MethodProfile, ...]:
    return tuple(_profile(variant, loss) for loss in ("ce", "mse", "mae"))


def _profile(variant: str, loss: str) -> MethodProfile:
    classification = loss == "ce"
    return MethodProfile(
        name=f"molclr_3d3bc19_{variant}_{loss}",
        factory=SourceMolCLRFinetune,
        fixed_parameters=("classification", "variant"),
        target_execution="independent",
        observed_training_only=True,
        parameters={
            "variant": variant,
            "classification": classification,
            "num_layer": 5,
            "emb_dim": 300,
            "feat_dim": 512,
            "drop_ratio": 0.3,
            "pool": "mean",
            "pred_n_layer": 2 if variant == "gin" else 1,
            "pred_act": "softplus",
            "initialization": "pretrained",
        },
        training={
            "optimizer": "adam",
            "learning_rate": 1e-4,
            "learning_rate_overrides": {"pred_head.": 5e-4},
            "weight_decay": 1e-6,
            "batch_size": 32,
            "epochs": 100,
            "patience": None,
            "scheduler": "none",
            "scheduler_parameters": {},
        },
        representation="molclr_categorical_explicit_hydrogens",
        graph_transform="molclr_source_inputs",
        required_fields=SourceMolCLRFinetune.required_batch_fields,
        source="yuyangw/MolCLR 3d3bc1912be27b0c97435fd9134f4d4c73d4c5ab; config_finetune.yaml; single target",
        source_files=SOURCE_FILES,
        checkpoint_hashes={f"pretrained_{variant}": OFFICIAL_WEIGHTS[variant]},
        protocol_adaptations=(
            "shared_dataset_records_instead_of_source_first_row_skip",
            "filter_unlabeled_training_rows_within_shared_partitions",
            "shared_dataset_units_without_qm9_conversion",
            "shared_partitions_training_seeds_and_validation_selection",
            "empty_edge_features_have_shape_0_by_2",
            "qm7_qm9_source_normalizer_branch_not_ported_due_to_source_runtime_error",
        ),
        tasks={
            "binary_classification" if classification else "regression": {
                "loss": "bce_with_logits" if classification else loss,
                "target_scaling": False,
            }
        },
        objective=MOLCLR_CLASSIFICATION_OBJECTIVE
        if classification
        else ObjectiveDefinition(
            f"molclr_single_target_{loss}_v1",
            partial(regression_objective, loss_name=loss),
        ),
    )
