"""Dataset-specific presets from the author's supplied executable notebooks."""

from ..method_profiles import MethodProfile
from .attentivefp_objective import ATTENTIVEFP_CLASSIFICATION_OBJECTIVE

_NOTEBOOKS = (
    (
        "esol",
        "ESOL",
        2,
        "35148d8026a1b337e6d047b71eb2bd3a893550bbdc3cbb9a78d840505b0dd838",
    ),
    (
        "freesolv",
        "FreeSolv",
        2,
        "bcb5343ac5114ff620b4a831763f384f2dfaf9d070c86a7f8af22b4283376ccd",
    ),
    (
        "lipo",
        "Lipop",
        4,
        "fec963455d0f5ff10e12dee594e7ea603df027e756c795cb7334c8a1fd0529db",
    ),
)

ATTENTIVEFP_REGRESSION_PROFILES = tuple(
    MethodProfile(
        name=f"attentivefp_legacy_{dataset}",
        fixed_parameters=("feature_profile", "head_type"),
        parameters={
            "feature_profile": "native39",
            "head_type": "single",
            "hidden_dim": 200,
            "num_atom_layers": 2,
            "num_molecule_layers": steps,
            "dropout": 0.2,
        },
        training={
            "optimizer": "adam",
            "learning_rate": 10**-2.5,
            "weight_decay": 1e-5,
            "batch_size": 200,
            "epochs": 800,
            "scheduler": "none",
            "scheduler_parameters": {},
        },
        representation="attentivefp_native39_10_v1",
        graph_transform="attentivefp_native_inputs",
        required_fields=(
            "attentivefp_x",
            "attentivefp_edge_attr",
            "edge_index",
            "batch",
        ),
        source=f"AttentiveFP-master/code/2_Physical_Chemistry_{notebook}.ipynb",
        source_files={
            f"code/2_Physical_Chemistry_{notebook}.ipynb": digest,
            "code/AttentiveFP/Featurizer.py": "8a1472aa3e954e1177b2ebcd9e56dd21345eac0fe53d01f8f112488cbdad04b4",
            "code/AttentiveFP/AttentiveLayers.py": "e11327ed370d066b66a34b0cd4c3ae568f0b6d201efc81dd6734bbd87de56c78",
        },
        tasks={"regression": {"loss": "mse", "target_scaling": False}},
        protocol_adaptations=(
            "shared_validation_monitor_and_patience_instead_of_joint_train_validation_stopping",
        ),
    )
    for dataset, notebook, steps, digest in _NOTEBOOKS
)


_CLASSIFICATION_NOTEBOOKS = (
    (
        "bace",
        "Bioactivity_BACE",
        100,
        150,
        3,
        2,
        0.1,
        3.5,
        2.9,
        "d79f0a1b56ca39a7ff355226eb3453fd17bb8196821dbfd90ac9a37d9f0f9c1d",
    ),
    (
        "hiv",
        "Bioactivity_HIV",
        200,
        150,
        4,
        2,
        0.1,
        3.0,
        3.9,
        "f91e0c7a009eefea23fd05e0ac6140920bc1cf13d0800b5704b248b47fe4fbb9",
    ),
    (
        "muv",
        "Bioactivity_MUV",
        100,
        250,
        3,
        2,
        0.2,
        3.7,
        3.5,
        "e8ed02dd90a4b6c4564d911401a026831aff049f6365b4ad5aafcd8afc0b9c84",
    ),
    (
        "bbbp",
        "Physiology_or_Toxicity_BBBP",
        100,
        150,
        3,
        2,
        0.1,
        3.5,
        2.9,
        "c6a86a74323bf95a5d21151f5eb46fa17b306d17d662eb1f147812b09137f896",
    ),
    (
        "clintox",
        "Physiology_or_Toxicity_ClinTox",
        100,
        200,
        3,
        3,
        0.5,
        3.5,
        3.0,
        "0722ef481df8e51ce3622e41db6ecb0dd8a0e52f70a6bb9ab58bde44a7736b66",
    ),
    (
        "sider",
        "Physiology_or_Toxicity_SIDER",
        100,
        200,
        3,
        3,
        0.5,
        3.5,
        3.0,
        "c37ae0ad0c78ee8479361bfd2eb0b464032649ca56ef234196b20db327148323",
    ),
    (
        "tox21",
        "Physiology_or_Toxicity_Tox21",
        100,
        200,
        3,
        3,
        0.5,
        3.5,
        3.0,
        "2686cafb905dfee4c7aba690fcb543b4eb0d104543364789edb3d6584856ca7e",
    ),
    (
        "toxcast",
        "Physiology_or_Toxicity_ToxCast",
        100,
        200,
        3,
        3,
        0.5,
        3.5,
        3.0,
        "c4ad2c1925d8fe8e41c5deb9766a46bdb6fa710ac7163ab0e1f81d4ef3d731ec",
    ),
)

ATTENTIVEFP_CLASSIFICATION_PROFILES = tuple(
    MethodProfile(
        name=f"attentivefp_legacy_{dataset}",
        fixed_parameters=("feature_profile", "head_type"),
        parameters={
            "feature_profile": "native39",
            "head_type": "binary_two_logit",
            "hidden_dim": width,
            "num_atom_layers": radius,
            "num_molecule_layers": steps,
            "dropout": dropout,
        },
        training={
            "optimizer": "adam",
            "learning_rate": 10**-lr_exponent,
            "weight_decay": 10**-wd_exponent,
            "batch_size": batch,
            "epochs": 800,
            "scheduler": "none",
            "scheduler_parameters": {},
        },
        representation="attentivefp_native39_10_v1",
        graph_transform="attentivefp_native_inputs",
        required_fields=(
            "attentivefp_x",
            "attentivefp_edge_attr",
            "edge_index",
            "batch",
        ),
        source=f"AttentiveFP-master/code/2_{notebook}.ipynb",
        source_files={
            f"code/2_{notebook}.ipynb": digest,
            "code/AttentiveFP/Featurizer.py": "8a1472aa3e954e1177b2ebcd9e56dd21345eac0fe53d01f8f112488cbdad04b4",
            "code/AttentiveFP/AttentiveLayers.py": "e11327ed370d066b66a34b0cd4c3ae568f0b6d201efc81dd6734bbd87de56c78",
        },
        tasks={
            "binary_classification": {
                "loss": "bce_with_logits",
                "target_scaling": False,
            }
        },
        objective=ATTENTIVEFP_CLASSIFICATION_OBJECTIVE,
        protocol_adaptations=(
            "shared_validation_monitor_and_patience_instead_of_joint_auc_loss_stopping",
            "train_only_class_weights",
        ),
    )
    for dataset, notebook, batch, width, radius, steps, dropout, lr_exponent, wd_exponent, digest in _CLASSIFICATION_NOTEBOOKS
)

ATTENTIVEFP_PROFILES = (
    ATTENTIVEFP_REGRESSION_PROFILES + ATTENTIVEFP_CLASSIFICATION_PROFILES
)
