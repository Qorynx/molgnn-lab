"""GraphMVP Eq. 7 finetuning contracts for simple and OGB-feature GINs."""

from ...data import MolecularData
from ...method_profiles import MethodProfile
from ...objectives import LEGACY_OBJECTIVE
from ...transforms.source_categories import ogb_131_categories, simple_gin_categories
from ..gin_finetuning import BINARY_TASK, OBSERVED_BCE, adam_finetuning
from .model import GraphMVP, SourceGraphMVPEncoder

_FILES = {
    "src_classification/util.py": "b8ba25a12c12dfa313d26227fcb2b41e2f5bd0053ba5254afecd1af797bec898",
    "src_classification/config.py": "4acd5f393dd72d1220c89cefb373572121e74ebf8b33632fbc0aff4f906f1418",
    "src_classification/models/auto_encoder.py": "82d68fc1354b7b1a1c4648b2eb46a432dcce3051690aec1dbd3e9d3c26c6dd69",
    "src_classification/models/schnet.py": "0cb5335c50f481da5832167b7754a47cfedd6b66fd430de773dc36e5c4a5c904",
    "src_classification/models/molecule_gnn_model.py": "9d2169db129586b6c4123088a8cf55ff38caa72dfb8cd9defbeb7f6a49adad7a",
    "src_classification/molecule_finetune.py": "bc8a423b6847bf59bbdc8191f4ef6daf37dcffa354dd68304f4ac4db3f2afce0",
    "src_classification/datasets/molecule_datasets.py": "9f7e99eb63bed9e90f23a28cbfbb9d3f01fd94486af219e0dc2bab1c696dbcbb",
    "src_classification/pretrain_GraphMVP.py": "4f02583d3209a7652a765d5b084e3149e10c4c32b21d2b3ccaeff16bcd24d7c4",
    "src_regression/molecule_finetune_regression.py": "111710ef7b0cfda907d3127d3d55f4e946c6d137f75dbff25b9e0b3d667e047a",
    "src_regression/models_complete_feature/molecule_gnn_model.py": "f2b5dabdbb19e13d374e1b934b5f7a28336bf67955a174f39ed71841ed37a1aa",
    "src_regression/datasets_complete_feature/molecule_datasets.py": "1c0adc6a7f1935956a00adf5ffe3b5a50afd1bc9ead55e0bff7211ad1ca988ad",
    "scripts_classification/run_fine_tuning_model.sh": "9791d1114a4eb4e9bd71f8dadeb6ee4814165ded16bd8a4c239d569b23f2c4d8",
    "scripts_regression/run_fine_tuning_model.sh": "70330bedb996ec7f5df2ad1a817260cee498916554561cbf5e6b9093f86807c4",
    "scripts_classification/submit_pre_training_GraphMVP.sh": "4e312625a4efa75bc624129c6b33d0459eaae0ac097f34dff98430851b1bc67d",
    "src_classification/datasets/molecule_3D_masking_dataset.py": "92bcca3de45ccb4f05b3fe328f7192e3b22518e8fd4ccbdd46cd5cd610570489",
}


def add_graphmvp_simple(data: MolecularData) -> MolecularData:
    result = data.clone()
    result.graphmvp_simple_atom_attr, result.graphmvp_simple_bond_attr = (
        simple_gin_categories(data)
    )
    return result


def add_graphmvp_ogb(data: MolecularData) -> MolecularData:
    result = data.clone()
    result.graphmvp_ogb_atom_attr, result.graphmvp_ogb_bond_attr = ogb_131_categories(
        data
    )
    return result


class ClassificationGIN(GraphMVP):
    encoder_class = SourceGraphMVPEncoder
    required_batch_fields = (
        "edge_index",
        "graphmvp_simple_atom_attr",
        "graphmvp_simple_bond_attr",
        "batch",
    )


class RegressionGIN(GraphMVP):
    required_batch_fields = (
        "edge_index",
        "graphmvp_ogb_atom_attr",
        "graphmvp_ogb_bond_attr",
        "batch",
    )


def _profile(classification: bool) -> MethodProfile:
    factory = ClassificationGIN if classification else RegressionGIN
    task = "classification" if classification else "regression"
    checkpoints = (
        {
            "graphmvp_eq7_simple": "8cf4b3ac27997eedee5780450c8a72b2870b4a29c5497ce0fca409675417d689"
        }
        if classification
        else {
            "graphmvp_eq7_ogb": "628c285047ecab79d43dca7f2e9a530e402451950463830c17c081642c3cd9c3"
        }
    )
    return MethodProfile(
        name=f"graphmvp_{task}_v1",
        factory=factory,
        parameters={
            "feature_profile": "simple" if classification else "ogb_full",
            "hidden_dim": 300,
            "num_layers": 5,
            "jk": "last",
            "dropout": 0.5 if classification else 0.2,
            "pooling": "mean",
        },
        fixed_parameters=("feature_profile", "jk", "pooling"),
        training=adam_finetuning(256),
        graph_transform="graphmvp_simple" if classification else "graphmvp_ogb",
        representation="simple_gin_3_tag" if classification else "ogb_1_3_1",
        required_fields=factory.required_batch_fields,
        source=f"GraphMVP/scripts_{task}/run_fine_tuning_model.sh and src_classification/config.py",
        source_files=_FILES,
        checkpoint_hashes=checkpoints,
        tasks=BINARY_TASK
        if classification
        else {"regression": {"loss": "mse", "target_scaling": False}},
        objective=OBSERVED_BCE if classification else LEGACY_OBJECTIVE,
        protocol_adaptations=()
        if classification
        else (
            "ogb_1_3_1_matches_release_shapes_original_ogb_version_UNKNOWN",
            "mask_missing_targets",
        ),
    )


GRAPHMVP_PROFILES = (_profile(True), _profile(False))
