"""Executable train.py defaults, including output-only AlphaDropout."""

from ...method_profiles import MethodProfile
from .ampnn import AMPNN
from .emnn import EMNN

_FILES = {
    "train.py": "7da5be9278d0787f712e17dda73acbb6bb58efffb1be85f7ea26a2c22c7bbc24",
    "gnn/graph_features.py": "32e322671906f4f12fbdff88300254ee398cb5e1682598a14a593b608b309e1a",
    "gnn/molgraph_data.py": "6f75bc9792ab59063cea257475a1d181a031029f1175ab85b3ea7c7a2162af6b",
    "gnn/modules.py": "dde31fa9ff4c653fa7d87e72a3c07bd015578e811e62a00b22692852e9fc6036",
    "gnn/aggregation_mpnn.py": "9a6067b2134d259922191b626577bf8d6b6ce20d120bb06f5cd9119a933f76f6",
    "gnn/aggregation_mpnn_implementations.py": "aef0062b2e5f2c361ac8c4f51a910753836422d7b85fad3f8bd37b812e0bf287",
    "gnn/emn.py": "f1f2f3489db6ef45de2d0727aa4a6e28cf2b497ce5b10d389c705b5bcdd0a369",
    "gnn/emn_implementations.py": "65d8ee82c651784995f661a17e16dc0800e42dcfa83da0f15aa66c567fca582c",
    "losses.py": "c42ade7ab7f540d31f43562d6cb2ff2e57744a36594a9c8bdf3a23bb1ec05fca",
}


def _profile(name, fields, parameters):
    return MethodProfile(
        name=f"drug_discovery_{name}_cli_v1",
        parameters={
            "feature_profile": "drug_discovery",
            "num_message_passing_steps": 8,
            "gather_dim": 45,
            "gather_gate_hidden_dims": (45, 45),
            "dropout": 0.0,
            "output_dropout": 0.1,
            **parameters,
        },
        fixed_parameters=("feature_profile",),
        training={
            "optimizer": "adam",
            "learning_rate": 1e-5,
            "weight_decay": 0.0,
            "batch_size": 50,
            "epochs": 500,
            "patience": None,
            "scheduler": "none",
        },
        representation="drug_discovery_75_4_v1",
        graph_transform="drug_discovery_inputs",
        required_fields=fields,
        source=f"graph-neural-networks-for-drug-discovery/train.py {name} CLI defaults",
        source_files=_FILES,
        tasks={
            "regression": {"loss": "mse", "target_scaling": False},
            "binary_classification": {
                "loss": "bce_with_logits",
                "target_scaling": False,
            },
        },
        protocol_adaptations=(
            "observed_mask_and_stable_logit_bce_in_place_of_signed_labels",
            "zero_readout_for_all_edgeless_batches",
            "regression_mse_masked_on_missing_targets",
        ),
    )


AMPNN_PROFILE = _profile(
    "attention_ggnn",
    AMPNN.native_fields,
    {
        "num_edge_types": 4,
        "message_dim": 25,
        "message_hidden_dims": (50, 50),
        "attention_hidden_dims": (50, 50),
        "gather_value_hidden_dims": (26, 26),
        "predictor_hidden_dims": (560, 336),
    },
)
EMNN_PROFILE = _profile(
    "emn",
    EMNN.native_fields,
    {
        "edge_hidden_dim": 50,
        "edge_embedding_hidden_dims": (105, 105),
        "attention_hidden_dims": (85, 85),
        "message_hidden_dims": (150, 150),
        "gather_value_hidden_dims": (45, 45),
        "predictor_hidden_dims": (450, 270),
    },
)
