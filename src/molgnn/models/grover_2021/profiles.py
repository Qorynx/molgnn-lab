"""Official base checkpoint plus the executable README fine-tuning example."""

from collections.abc import Mapping

from ...method_profiles import MethodProfile
from ...objectives import ObjectiveDefinition
from ..two_view import TwoViewObjective
from .native import SourceGROVER
from .source import BASE_CHECKPOINT_SHA256, SOURCE_FILES, SOURCE_REVISION


def _fit(_support: Mapping[str, object]) -> TwoViewObjective:
    return TwoViewObjective("grover_two_heads_disagreement_v1")


GROVER_OBJECTIVE = ObjectiveDefinition("grover_two_heads_disagreement_v1", _fit)


def grover_profiles() -> tuple[MethodProfile, ...]:
    return tuple(_profile(classification) for classification in (True, False))


def _profile(classification: bool) -> MethodProfile:
    task = "binary_classification" if classification else "regression"
    suffix = "bbbp" if classification else "regression_adaptation"
    return MethodProfile(
        name=f"grover_40b6d97_base_readme_{suffix}",
        factory=SourceGROVER,
        batch_dependent=True,
        fixed_parameters=("classification", "descriptor_dim"),
        parameters={
            "hidden_size": 800,
            "depth": 6,
            "num_attn_head": 4,
            "num_mt_block": 1,
            "dropout": 0.0,
            "activation": "PReLU",
            "bias": False,
            "dense": False,
            "undirected": False,
            "ffn_hidden_size": 200,
            "ffn_num_layers": 2,
            "self_attention": False,
            "attn_hidden": 4,
            "attn_out": 128,
            "descriptor_dim": 200,
            "classification": classification,
            "initialization": "pretrained",
        },
        training={
            "optimizer": "adam",
            "learning_rate": 1.5e-4,
            "weight_decay": 1e-7,
            "batch_size": 32,
            "epochs": 10,
            "patience": 1000,
            "scheduler": "noam",
            "scheduler_parameters": {
                "warmup_epochs": 2,
                "max_lr": 1e-3,
                "final_lr": 1e-4,
                "steps_per_epoch": "floor",
                "initial_step": 1,
            },
        },
        representation="grover_native_151_165_rdkit200",
        graph_transform="grover_descriptor_inputs",
        required_fields=(*SourceGROVER.required_batch_fields, "grover_descriptors"),
        source=f"Tencent GROVER {SOURCE_REVISION}; official base checkpoint args + README BBBP example; "
        "dataset-specific selected HPO values UNKNOWN",
        source_files=SOURCE_FILES,
        checkpoint_hashes={"grover_base": BASE_CHECKPOINT_SHA256},
        tasks={
            task: {
                "loss": "bce_with_logits" if classification else "mse",
                "target_scaling": not classification,
            }
        },
        objective=GROVER_OBJECTIVE,
        protocol_adaptations=(
            "shared_dataset_records_partitions_seeds_and_validation_selection",
            "shared_evaluation_loss_on_mean_probability_or_regression_prediction",
            "source_empty_optimizer_head_group_omitted_at_fine_tune_coff_1",
            "scalar_extraction_for_numpy2_truncated_normal_depth",
            "readme_bbbp_recipe_is_not_dataset_specific_hpo",
            *(
                ("readme_bbbp_recipe_applied_to_source_regression_branch",)
                if not classification
                else ()
            ),
        ),
    )
