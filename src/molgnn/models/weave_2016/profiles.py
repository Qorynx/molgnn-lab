"""Reference and gradient-repaired variants of the supplied PyTorch Weave wrapper."""

from ...method_profiles import MethodProfile
from ...objectives import masked_batch_mean
from .reference import DeepChemWeave

_FILES = {
    "deepchem/models/torch_models/layers.py": "b0615fac95776460485006f2207ed3f705b23c86e4ebc9f2b8faff165bf1bdfd",
    "deepchem/models/torch_models/weavemodel_pytorch.py": "32a517c8cabb02aee1c4ea0320a4be238f3c0aa7fa3333371f2e1222acfc6e3c",
    "deepchem/feat/graph_features.py": "0c7cf8e151c0d79cc4fdf9ee1b73246c623e3d421ebe2d750ea5375d79753946",
    "deepchem/feat/mol_graphs.py": "cf933277671d5ea789502f306aa724f9e92fce9a744a8a2f2c49ad431a1e590c",
    "deepchem/models/torch_models/torch_model.py": "9a0dc80635f10b69126eff2ef5973dac9cf9ed4f3527c1dba1c7f8835f1b9d5d",
    "deepchem/models/optimizers.py": "5a0abae6931e938fc09172ac769298c4f6a0a526a84a01383b0f3e3928eb1ffb",
    "deepchem/models/losses.py": "2c529ea6aad7251fbb3a3af334ab64d07a67ea43822a2601d5112fa2fa782fb3",
}


def _profile(kind: str, repair: bool) -> MethodProfile:
    classification = kind == "binary_classification"
    version = "repaired" if repair else "reference"
    adaptations = [
        "original_2016_author_implementation_UNKNOWN",
        "use_shared_seed_instead_of_forced_22",
        "shared_atom_order",
        "unpadded_final_batch",
        "inference_statistics_and_disabled_dropout",
    ]
    if classification:
        adaptations.append("two_class_logit_difference")
    if repair:
        adaptations.extend(
            (
                "register_trainable_projections",
                "remove_reference_detaches",
                "freeze_unused_final_pair",
            )
        )
    return MethodProfile(
        name=f"weave_deepchem_{version}_{kind}_v1",
        source="weavemodel_pytorch.py identical to deepchem/deepchem 455d07f3e17e880a4d980b5b0365e4a02b417e14",
        source_files=_FILES,
        factory=DeepChemWeave,
        evidence="PINNED_COMPONENTS",
        required_fields=DeepChemWeave.required_batch_fields,
        graph_transform="weave_deepchem",
        representation="deepchem_75_14_all_reachable_pairs",
        parameters={
            "classification": classification,
            "repair_gradients": repair,
            "num_weave_modules": 2,
            "hidden_dim": 50,
            "graph_feature_dim": 128,
            "predictor_hidden_dims": (2000, 100),
        },
        fixed_parameters=("classification", "repair_gradients"),
        training={
            "learning_rate": 0.001,
            "optimizer": "adam",
            "weight_decay": 0.0,
            "optimizer_eps": 1e-8,
            "batch_size": 100,
            "epochs": 10,
            "patience": None,
            "scheduler": "none",
            "scheduler_parameters": {},
        },
        tasks={
            kind: {
                "loss": "bce_with_logits" if classification else "mse",
                "target_scaling": False,
            }
        },
        objective=masked_batch_mean("deepchem_zero_weight_missing_mean_v1"),
        protocol_adaptations=tuple(adaptations),
        comparison_exclusions=()
        if repair
        else ("reference_stops_gradients_before_readout",),
    )


WEAVE_PROFILES = tuple(
    _profile(kind, repair)
    for kind in ("regression", "binary_classification")
    for repair in (False, True)
)
